"""The AGDISTIS pipeline: candidates -> BFS subgraph -> HITS/PageRank -> argmax per mention.

Mirrors ``NEDAlgo_HITS.run`` and ``CandidateUtil.insertCandidatesIntoText``
with the default configuration (popularity, context and acronym search off,
commonEntities off, algorithm=hits, maxDepth=2, threshholdTrigram=0.87,
heuristicExpansionOn=true).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .graph import GraphVersion, bfs_subgraph, coherence, hits, pagerank
from .kb import ALT, LABEL, TYPE_OTHER, KnowledgeBase
from .nif import Document, Mention
from .text import clean_corporation_affix, heuristic_expansion, ngram_similarity, preprocess


@dataclass(frozen=True)
class Settings:
    max_depth: int = 2
    threshold_trigram: float = 0.87
    heuristic_expansion: bool = True
    algorithm: str = "hits"  # or "pagerank"
    hits_iterations: int = 20
    common_entities: bool = False  # True skips the type whitelist
    max_out_degree: int | None = None  # hub cap in BFS; None = Java behaviour
    search_limit: int = 100
    fuzzy_kind: int = ALT  # label kind read by the fuzzy pass (LABEL for alias-only KBs)
    # IMPROVEMENT (off = Java): also add the k most linked entities whose label contains every
    # mention token ("Steve" -> "Steve Jobs") and let graph coherence choose.
    partial_names_k: int = 0
    # IMPROVEMENT (off = Java): add the top-k entities by anchor prior p(e|m) to each mention's
    # candidates; algorithm "prior" ranks by p(e|m), "hybrid" by log p(e|m) + beta * coherence.
    prior_k: int = 0
    beta: float = 2.0
    model_path: str | None = None  # CatBoost model for algorithm "ranker"


@dataclass
class Result:
    mention: Mention
    uri: str | None
    score: float
    candidates: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class Trace:
    kb_version: int
    n_candidates: int
    subgraph_nodes: int
    subgraph_edges: int
    ms_candidates: float
    ms_graph: float
    ms_rank: float


class Disambiguator:
    def __init__(self, kb: KnowledgeBase, settings: Settings = Settings()):
        self.kb = kb
        self.s = settings

    # ----- candidate generation (CandidateUtil) -----------------------------------------------
    def _candidates(self, doc: Document) -> tuple[list[list[int]], list[int], dict[tuple[int, int], float]]:
        """Per mention, accepted candidate ids; all ids in insertion order; p(e|m) per (mention, id)."""
        s = self.s
        order = sorted(range(len(doc.mentions)),
                       key=lambda i: len(doc.mentions[i].surface), reverse=True)  # longest first
        seen: list[str] = []
        labels: dict[int, str] = {}
        for i in order:
            m = doc.mentions[i]
            label = doc.text[m.start:m.end]
            if s.heuristic_expansion:
                label = heuristic_expansion(seen, label)
            labels[i] = preprocess(clean_corporation_affix(label))

        per_mention: dict[int, list[int]] = {i: [] for i in range(len(doc.mentions))}
        self._meta: dict[tuple[int, int], dict] = {}  # per (mention, entity): source flags, string sim
        pending = dict(labels)
        # main label (exact) first; surface forms (fuzzy) only for mentions with nothing added
        for kind, exact in ((LABEL, True), (s.fuzzy_kind, False)):
            if not pending:
                break
            found = self._search_with_fallbacks(pending, kind, exact)
            facts = self.kb.entity_facts(e for cands in found.values() for e, _, _ in cands)
            redirect_facts = self.kb.entity_facts(f[0] for f in facts.values())
            for i, cands in found.items():
                added = False
                for e, cand_label, query_label in cands:
                    sim = ngram_similarity(preprocess(cand_label), query_label)
                    if exact and sim < 1.0:
                        continue  # rdfs:label must match exactly
                    if not exact and sim < s.threshold_trigram:
                        continue
                    target = facts[e][0]
                    _, is_disamb, tflag = redirect_facts.get(target, facts[e])
                    if is_disamb:
                        continue
                    if not s.common_entities and tflag == TYPE_OTHER:
                        continue
                    if target not in per_mention[i]:
                        per_mention[i].append(target)
                    m = self._meta.setdefault((i, target), {})
                    m["exact" if exact else "fuzzy"] = 1
                    m["sim"] = max(m.get("sim", -1.0), sim)
                    added = True
                if added:
                    pending.pop(i, None)

        if s.partial_names_k:
            self._add_partial_names(labels, per_mention)
        priors: dict[tuple[int, int], float] = {}
        if s.prior_k or s.algorithm in ("prior", "hybrid", "ranker"):
            priors = self._add_prior(doc, labels, per_mention)

        # Java visits mentions longest first, so candidate insertion follows that order
        all_ids: list[int] = []
        for i in order:
            for e in per_mention[i]:
                if e not in all_ids:
                    all_ids.append(e)
        return [per_mention[i] for i in range(len(doc.mentions))], all_ids, priors

    def _add_prior(self, doc: Document, labels: dict[int, str],
                   per_mention: dict[int, list[int]]) -> dict[tuple[int, int], float]:
        """Look up p(e|m) for the expanded label and the raw surface; add the top ``prior_k``."""
        idx = list(labels)
        fetch = max(self.s.prior_k, 100)
        exp = self.kb.prior([labels[i] for i in idx], fetch)
        raw = self.kb.prior([doc.mentions[i].surface for i in idx], fetch)
        facts = self.kb.entity_facts(e for lst in exp + raw for e, _ in lst)
        priors: dict[tuple[int, int], float] = {}
        for i, a, b in zip(idx, exp, raw):
            merged: dict[int, float] = {}
            for e, p in a + b:
                target, is_disamb, tflag = facts[e]
                if is_disamb or (not self.s.common_entities and tflag == TYPE_OTHER):
                    continue
                merged[target] = max(merged.get(target, 0.0), p)
            for e, p in merged.items():
                priors[(i, e)] = p
            if self.s.prior_k:
                for e, _ in sorted(merged.items(), key=lambda x: -x[1])[: self.s.prior_k]:
                    if e not in per_mention[i]:
                        per_mention[i].append(e)
                    self._meta.setdefault((i, e), {})["prior"] = 1
        return priors

    def _add_partial_names(self, labels: dict[int, str], per_mention: dict[int, list[int]]) -> None:
        idx = list(labels)
        deg = self.kb.in_degree()
        res = self.kb.search_tokens([labels[i] for i in idx], self.s.fuzzy_kind, limit=50_000)
        if self.s.fuzzy_kind != LABEL:
            res2 = self.kb.search_tokens([labels[i] for i in idx], LABEL, limit=50_000)
            res = [a + b for a, b in zip(res, res2)]
        picked: dict[int, list[int]] = {}
        for i, r in zip(idx, res):
            ents = sorted({e for e, _ in r}, key=lambda e: -deg[e])
            picked[i] = ents[: self.s.partial_names_k * 3]  # headroom for filtered ones
        facts = self.kb.entity_facts(e for v in picked.values() for e in v)
        for i, ents in picked.items():
            n = 0
            for e in ents:
                target, is_disamb, tflag = facts[e]
                if is_disamb or (not self.s.common_entities and tflag == TYPE_OTHER):
                    continue
                if target not in per_mention[i]:
                    per_mention[i].append(target)
                self._meta.setdefault((i, target), {})["partial"] = 1
                n += 1
                if n >= self.s.partial_names_k:
                    break

    def _search(self, labels: list[str], kind: int, exact: bool) -> list[list[tuple[int, str]]]:
        if exact:
            res = self.kb.search_exact(labels, kind)
        else:
            # sim >= threshold bounds the length ratio; 2x the slack keeps it a safe superset
            res = self.kb.search_tokens(labels, kind, length_window=2 * (1 - self.s.threshold_trigram))
        # Cap per mention like Lucene's top-100, but by popularity (in-degree) instead of
        # index order: with alias-rich KBs ("John" has thousands of exact matches) the
        # arbitrary cut decided recall.
        deg = self.kb.in_degree()
        lim = self.s.search_limit
        out = []
        for r in res:
            if len(r) > lim:
                r = sorted(r, key=lambda x: -deg[x[0]])[:lim]
            out.append(r)
        return out

    def _search_with_fallbacks(self, labels: dict[int, str], kind: int,
                               exact: bool) -> dict[int, list[tuple[int, str, str]]]:
        """Search; for empty results retry without "'s" / trailing "s" (Java order).

        DEPARTURE: the final Stanford-lemma + Lancaster-stem fallback is not ported.
        """
        idx = list(labels)
        res = self._search([labels[i] for i in idx], kind, exact)
        out = {i: [(e, lab, labels[i]) for e, lab in r] for i, r in zip(idx, res)}
        retry = {}
        for i in idx:
            if out[i]:
                continue
            lab = labels[i]
            if lab.endswith("'s"):
                retry[i] = lab[: lab.rfind("'s")]
            elif lab.endswith("s"):
                retry[i] = lab[: lab.rfind("s")]
        if retry:
            ridx = list(retry)
            res = self._search([retry[i] for i in ridx], kind, exact)
            for i, r in zip(ridx, res):
                out[i] = [(e, lab, retry[i]) for e, lab in r]
        return out

    # ----- learned ranker -------------------------------------------------------------------------
    FEATURES = (
        "prior", "log_prior", "prior_rank", "prior_rel", "src_exact", "src_fuzzy", "src_prior",
        "src_partial", "string_sim", "coherence", "hits_auth", "local_pagerank", "log_indegree",
        "n_candidates", "mention_chars", "mention_tokens", "n_mentions", "indegree_rank", "coherence_gap",
    )

    def _model(self):
        if getattr(self, "_cb", None) is None:
            from catboost import CatBoost
            if not self.s.model_path:
                raise ValueError("algorithm 'ranker' needs Settings.model_path")
            self._cb = CatBoost()
            self._cb.load_model(self.s.model_path)
        return self._cb

    def _features(self, doc: Document, per_mention: list[list[int]], priors: dict,
                  sub, local: dict[int, int]) -> tuple[list[tuple[int, int]], np.ndarray]:
        """One row per (mention, candidate); columns follow ``FEATURES``."""
        pairs = [(mi, e) for mi, cands in enumerate(per_mention) for e in cands]
        if not pairs:
            return [], np.empty((0, len(self.FEATURES)))
        n_nodes = max(1, len(sub.nodes))
        auth, _ = hits(sub.adj, self.s.hits_iterations)
        pr = pagerank(sub.adj)
        cl = np.array([local[e] for _, e in pairs])
        cm = np.array([mi for mi, _ in pairs])
        coh = coherence(sub.adj, cl, cm, len(per_mention)) / max(1, len(per_mention) - 1)
        deg = self.kb.in_degree()
        m = len(pairs)
        ent = np.array([e for _, e in pairs], dtype=np.int64)
        pv = np.array([priors.get(pr, 0.0) for pr in pairs])
        dv = deg[ent].astype(np.float64)
        meta_all = getattr(self, "_meta", {})
        flags = np.array([[meta_all.get(pr, {}).get(f, 0) for f in ("exact", "fuzzy", "prior", "partial")]
                          + [meta_all.get(pr, {}).get("sim", -1.0)] for pr in pairs], dtype=np.float64)
        prior_rank = np.empty(m)
        prior_rel = np.empty(m)
        deg_rank = np.empty(m)
        coh_gap = np.empty(m)
        n_cands = np.empty(m)
        bounds = np.flatnonzero(np.diff(cm)) + 1  # pairs are grouped by mention
        for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, m]):
            p_ = pv[lo:hi]
            d_ = dv[lo:hi]
            prior_rank[lo:hi] = np.where(p_ > 0, (p_[None, :] > p_[:, None]).sum(1), 999)
            top = p_.max()
            prior_rel[lo:hi] = p_ / top if top > 0 else 0.0
            deg_rank[lo:hi] = (d_[None, :] > d_[:, None]).sum(1)
            coh_gap[lo:hi] = coh[lo:hi].max() - coh[lo:hi]
            n_cands[lo:hi] = hi - lo
        surf = [doc.mentions[mi].surface for mi, _ in pairs]
        x = np.column_stack([
            pv, np.log(pv + 1e-4), prior_rank, prior_rel, flags[:, 0], flags[:, 1], flags[:, 2], flags[:, 3],
            flags[:, 4], coh, auth[cl] * n_nodes, pr[cl] * n_nodes, np.log1p(dv), n_cands,
            [len(t) for t in surf], [len(t.split()) for t in surf], np.full(m, len(per_mention)),
            deg_rank, coh_gap,
        ])
        return pairs, x.astype(np.float64)

    def features(self, doc: Document, graph: GraphVersion | None = None):
        """(pairs, X) for training a ranker: pairs are (mention index, entity id)."""
        g = graph or self.kb.graph
        per_mention, seeds, priors = self._candidates(doc)
        sub = bfs_subgraph(g, np.array(seeds, dtype=np.int64), self.s.max_depth, self.s.max_out_degree)
        local = {int(u): k for k, u in enumerate(sub.nodes.tolist())}
        return self._features(doc, per_mention, priors, sub, local)

    # ----- run ----------------------------------------------------------------------------------
    def run(self, doc: Document, graph: GraphVersion | None = None) -> tuple[list[Result], Trace]:
        g = graph or self.kb.graph  # pin one version for the whole document
        t0 = time.perf_counter()
        per_mention, seeds, priors = self._candidates(doc)
        t1 = time.perf_counter()
        sub = bfs_subgraph(g, np.array(seeds, dtype=np.int64), self.s.max_depth, self.s.max_out_degree)
        t2 = time.perf_counter()
        if self.s.algorithm == "hits":
            score, _ = hits(sub.adj, self.s.hits_iterations)
        elif self.s.algorithm == "pagerank":
            score = pagerank(sub.adj)
        elif self.s.algorithm == "coherence":
            local0 = {int(u): k for k, u in enumerate(sub.nodes.tolist())}
            pairs = [(local0[e], mi) for mi, cands in enumerate(per_mention) for e in cands]
            auth, _ = hits(sub.adj, self.s.hits_iterations)
            score = auth.copy()
            if pairs:
                cl = np.array([p[0] for p in pairs])
                cm = np.array([p[1] for p in pairs])
                coh = coherence(sub.adj, cl, cm, len(per_mention))
                # one candidate may serve several mentions; keep its best coherence
                best = np.zeros(len(sub.nodes))
                np.maximum.at(best, cl, coh)
                score = best + auth  # authority (sums to 1) only breaks ties
        elif self.s.algorithm in ("prior", "hybrid", "ranker"):
            score, _ = hits(sub.adj, self.s.hits_iterations)  # authority: tie-break only
        else:
            raise ValueError(f"unknown algorithm {self.s.algorithm!r}")

        local = {int(u): k for k, u in enumerate(sub.nodes.tolist())}
        pair_score: dict[tuple[int, int], float] = {}
        if self.s.algorithm == "ranker":
            pairs, x = self._features(doc, per_mention, priors, sub, local)
            if pairs:
                pred = self._model().predict(x, prediction_type="RawFormulaVal")
                pair_score = {pr: float(v) for pr, v in zip(pairs, pred)}
        elif self.s.algorithm in ("prior", "hybrid"):
            coh_pair: dict[tuple[int, int], float] = {}
            if self.s.algorithm == "hybrid":
                pairs = [(mi, e) for mi, cands in enumerate(per_mention) for e in cands]
                if pairs:
                    cl = np.array([local[e] for _, e in pairs])
                    cm = np.array([mi for mi, _ in pairs])
                    coh = coherence(sub.adj, cl, cm, len(per_mention))
                    norm = max(1, len(per_mention) - 1)
                    coh_pair = {pr: c / norm for pr, c in zip(pairs, coh.tolist())}
            for mi, cands in enumerate(per_mention):
                for e in cands:
                    p = priors.get((mi, e), 0.0)
                    if self.s.algorithm == "prior":
                        pair_score[(mi, e)] = p + 1e-6 * score[local[e]]
                    else:
                        pair_score[(mi, e)] = (np.log(p + 1e-3) + self.s.beta * coh_pair.get((mi, e), 0.0)
                                               + 1e-6 * score[local[e]])
        t3 = time.perf_counter()

        def sc(mi: int, e: int) -> float:
            return pair_score[(mi, e)] if pair_score else float(score[local[e]])

        uris = self.kb.uris(seeds)
        pos = {e: k for k, e in enumerate(seeds)}
        results = []
        for mi, (m, cands) in enumerate(zip(doc.mentions, per_mention)):
            ranked = sorted(cands, key=lambda e: (-sc(mi, e), pos[e]))
            best = ranked[0] if ranked else None
            results.append(Result(
                m, uris.get(best) if best is not None else None,
                sc(mi, best) if best is not None else 0.0,
                [(uris[e], sc(mi, e)) for e in ranked],
            ))
        trace = Trace(g.version, len(seeds), len(sub.nodes), int(sub.adj.nnz),
                      (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3)
        return results, trace
