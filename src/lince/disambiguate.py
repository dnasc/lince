"""The AGDISTIS pipeline: candidates -> BFS subgraph -> HITS/PageRank -> argmax per mention.

Mirrors ``NEDAlgo_HITS.run`` and ``CandidateUtil.insertCandidatesIntoText``
with the default configuration (popularity, context and acronym search off,
commonEntities off, algorithm=hits, maxDepth=2, threshholdTrigram=0.87,
heuristicExpansionOn=true).
"""

from __future__ import annotations

import dataclasses
import functools
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .artefacts import overlay_pagerank
from .dense import DenseIndex, encoder
from .etypes import TYPE_FEATURES, MentionTyper, TypeIndex, encode_mentions, type_columns
from .fastcoh import candidate_coherence, candidate_relation
from .features import (
    BASE_COLUMNS,
    CHEAP_COLUMNS,
    COREF_COLUMNS,
    DOC_COLUMNS,
    SECOND_COLUMNS,
    TEAM_COLUMNS,
    feature_columns,
)
from .gnn import GNN_FEATURES, GnnIndex, gnn_columns
from .graph import GraphVersion, Subgraph, bfs_subgraph, coherence, hits, pagerank
from .graphfeat import GraphAux, TypeProfile, mw_relatedness, ppr_mass, type_coherence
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
    # IMPROVEMENT: dense context (scripts/build_dense.py). With dense_path the ranker gets
    # context-similarity features; dense_k > 0 also adds the k entities whose labels contain
    # the mention tokens and whose description is most similar to the mention's context.
    dense_path: str | None = None
    dense_k: int = 0
    context_chars: int = 150
    dense_pool: int = 50_000  # max label matches scored per mention
    dense_pop: float = 0.05  # retrieval score = cosine + dense_pop * log(1 + in-degree)
    dense_gate: float = 0.9  # skip dense retrieval when the best prior is at least this
    # IMPROVEMENT: graph-embedding coherence (scripts/build_fastrp.py): similarity between a
    # candidate and the other mentions' candidates even when no short path links them.
    kge_path: str | None = None
    # IMPROVEMENT (off): multitask relational-SIGN entity embeddings (scripts/train_gnn.py): context-tower
    # similarity to the candidate's z (gnn_sim/rank/gap) and embedding coherence with the other mentions.
    gnn_path: str | None = None
    # IMPROVEMENT: two-stage ranking. A stage-1 model over CHEAP_FEATURES keeps the best
    # prune_k candidates per mention before the BFS and graph features.
    prune_model_path: str | None = None
    prune_k: int = 10
    # "bfs": local subgraph (coherence + HITS + PageRank features); "fast": coherence straight
    # from the global CSR between candidates (identical values, no subgraph, no HITS/PageRank)
    graph_mode: str = "bfs"
    # IMPROVEMENT: in-document coreference. A mention whose tokens are a proper subset of another
    # mention's tokens in the same document ("Jones" / "Dean Jones") borrows that mention's top
    # ``coref_k`` candidates (by its prior) and the ranker gets COREF_FEATURES.
    coref: bool = False
    coref_k: int = 5
    # IMPROVEMENT: second pass. After the first ranker scored everything, each candidate is
    # re-scored against the current top-1 of the other mentions (SECOND_FEATURES) by ``model2_path``.
    second_pass: bool = False
    model2_path: str | None = None
    # IMPROVEMENT: sports-team flag per entity (scripts/build_team_flags.py): TEAM_FEATURES tell
    # "Boston" the NHL club from Boston the city, using the doc's share of team-like mentions.
    team_path: str | None = None
    # IMPROVEMENT: general fine-grained entity typing (scripts/build_types.py, scripts/train_typer.py):
    # a mention typer trained on Wikipedia links predicts p(type | context) over ~1.5k Wikidata classes
    # and TYPE_FEATURES score each candidate's class set against it. Directory with the type index
    # (vocab.json, indptr.npy, indices.npy) and ``typer/`` (weights.npz, card.json).
    type_path: str | None = None
    # IMPROVEMENT: similarity of the candidate description to the WHOLE document (needs dense_path)
    doc_context: bool = False
    # IMPROVEMENT (off = parity with the Rust engine): extra graph signals, a subset of
    # ("pr", "mw", "ppr") = global PageRank, Milne-Witten relatedness, personalised PageRank
    # (src/lince/graphfeat.py; static artefacts from scripts/build_graph_aux.py in ``graph_dir``).
    graph_extra: tuple[str, ...] = ()
    graph_dir: str = "data/kb/graph"
    mw_k: int = 5  # other mentions' candidates considered by MW: top-k by prior
    mw_hub_cap: int = 20_000  # in-lists longer than this are intersected by binary search
    ppr_iters: int = 8
    ppr_alpha: float = 0.85
    tcoh_path: str = (
        "data/kb/types"  # class index for graph_extra "tc" (type coherence through class nodes)
    )
    # ablation: columns or feature groups ("graph", "-gnn"; see features.py) removed from the ranker input
    # (the model then has fewer columns)
    drop_features: tuple[str, ...] = ()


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


_PREDICT_THREADS = int(os.environ.get("LINCE_PREDICT_THREADS", "-1"))  # -1 = all cores

# settings that change the candidate set or the graph features a ranker was trained on
MODEL_BOUND_SETTINGS = (
    "max_depth",
    "max_out_degree",
    "prior_k",
    "partial_names_k",
    "search_limit",
    "threshold_trigram",
    "heuristic_expansion",
    "fuzzy_kind",
    "common_entities",
    "dense_k",
    "context_chars",
    "dense_pool",
    "dense_pop",
    "dense_gate",
    "prune_k",
    "graph_mode",
    "coref",
    "coref_k",
    "team_path",
    "type_path",
    "doc_context",
    "graph_extra",
    "mw_k",
    "mw_hub_cap",
    "ppr_iters",
    "ppr_alpha",
    "tcoh_path",
    "gnn_path",
)


def model_card_path(model_path: str) -> str:
    return model_path + ".json"


def check_model_card(
    model_path: str, features: tuple[str, ...], settings: Settings, ignore: tuple[str, ...] = ()
) -> dict:
    """Refuse a model whose sidecar card does not match the serving features and settings."""
    import json
    from pathlib import Path

    card_file = Path(model_card_path(model_path))
    if not card_file.exists():
        raise ValueError(
            f"{card_file} missing: retrain with bench/train_ranker.py (it writes the card)"
        )
    card = json.loads(card_file.read_text())
    if tuple(card["features"]) != tuple(features):
        raise ValueError(
            f"model {model_path} was trained on features {card['features']}, "
            f"this code computes {list(features)}"
        )
    fields, old = Settings.__dataclass_fields__, card["settings"]  # old cards lack newer flags
    was = {k: old.get(k, fields[k].default) for k in MODEL_BOUND_SETTINGS}
    was = {k: tuple(v) if isinstance(v, list) else v for k, v in was.items()}  # JSON lists
    diff = {
        k: (was[k], getattr(settings, k))
        for k in MODEL_BOUND_SETTINGS
        if k not in ignore and was[k] != getattr(settings, k)
    }
    if diff:
        raise ValueError(f"settings differ from training (card, now): {diff}")
    if card.get("prune_model_sha256") or settings.prune_model_path:
        import hashlib

        now = (
            hashlib.sha256(Path(settings.prune_model_path).read_bytes()).hexdigest()
            if settings.prune_model_path
            else None
        )
        if card.get("prune_model_sha256") != now:
            raise ValueError("stage-1 pruning model differs from the one used in training")
    if bool(card.get("kge")) != bool(settings.kge_path):
        raise ValueError(
            f"model trained {'with' if card.get('kge') else 'without'} graph embeddings (kge_path)"
        )
    if card.get("gnn") or settings.gnn_path:
        now = (
            GnnIndex.load(settings.gnn_path).card.get("tower_sha256") if settings.gnn_path else None
        )
        if (card.get("gnn") or {}).get("tower_sha256") != now:
            raise ValueError("gnn embedding / context tower differs from training")
    if card.get("dense_model") or settings.dense_path:
        now = (
            json.loads((Path(settings.dense_path) / "card.json").read_text())["model"]
            if settings.dense_path
            else None
        )
        if card.get("dense_model") != now:
            raise ValueError(
                f"dense encoder differs from training (card {card.get('dense_model')}, now {now})"
            )
    return card


class Disambiguator:
    def __init__(self, kb: KnowledgeBase, settings: Settings = Settings()):
        self.kb = kb
        self.s = settings
        # per-request scratch state lives in a thread-local, so one instance can serve
        # concurrent requests from a thread pool
        self._tl = threading.local()
        self._load_lock = threading.Lock()

    @property
    def _meta(self) -> dict[tuple[int, int], dict]:
        return self._tl.meta

    @_meta.setter
    def _meta(self, value: dict) -> None:
        self._tl.meta = value

    @property
    def _qvec(self) -> np.ndarray | None:
        return self._tl.qvec

    @_qvec.setter
    def _qvec(self, value: np.ndarray | None) -> None:
        self._tl.qvec = value

    def warm(self) -> None:
        """Load every lazy resource up front (before serving concurrent requests)."""
        g = self.kb.graph
        self.kb.in_degree()
        self.kb.coarse_types()
        if self.s.dense_path:
            DenseIndex.load(self.s.dense_path).encode_mentions(Document("w", "warm up", []))
        if self.s.kge_path:
            DenseIndex.load(self.s.kge_path)
        if self.s.gnn_path:
            GnnIndex.load(self.s.gnn_path)
        if self.s.algorithm == "ranker":
            self._model()
        del g

    # ----- candidate generation (CandidateUtil) -----------------------------------------------
    def _candidates(  # noqa: PLR0915
        self, doc: Document
    ) -> tuple[list[list[int]], list[int], dict[tuple[int, int], float]]:
        """Per mention, accepted candidate ids; all ids in insertion order; p(e|m) per (mention, id)."""
        s = self.s
        order = sorted(
            range(len(doc.mentions)), key=lambda i: len(doc.mentions[i].surface), reverse=True
        )  # longest first
        seen: list[str] = []
        labels: dict[int, str] = {}
        for i in order:
            m = doc.mentions[i]
            label = doc.text[m.start : m.end]
            if s.heuristic_expansion:
                label = heuristic_expansion(seen, label)
            labels[i] = preprocess(clean_corporation_affix(label))

        per_mention: dict[int, list[int]] = {i: [] for i in range(len(doc.mentions))}
        self._meta: dict[
            tuple[int, int], dict
        ] = {}  # per (mention, entity): source flags, string sim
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
        self._qvec = None
        self._tl.dvec = None
        if s.dense_path:
            dense = DenseIndex.load(s.dense_path)
            self._qvec = dense.encode_mentions(doc, s.context_chars)
            if s.doc_context:
                self._tl.dvec = dense.encode_text(doc.text)
            if s.dense_k:
                # the prior already settles confident mentions ("Paris"): retrieve only for the rest
                top = {
                    i: max((p for (mi, _), p in priors.items() if mi == i), default=0.0)
                    for i in labels
                }
                todo = {i: lab for i, lab in labels.items() if top[i] < s.dense_gate}
                if todo:
                    self._add_dense(dense, todo, per_mention)

        self._tl.coref = {}
        self._tl.coref_added = set()
        if s.coref:
            self._add_coref(doc, per_mention, priors)

        # Java visits mentions longest first, so candidate insertion follows that order
        all_ids: list[int] = []
        for i in order:
            for e in per_mention[i]:
                if e not in all_ids:
                    all_ids.append(e)
        return [per_mention[i] for i in range(len(doc.mentions))], all_ids, priors

    @staticmethod
    def _tokens(surface: str) -> frozenset[str]:
        return frozenset(re.findall(r"\w+", surface.lower()))

    @classmethod
    def coref_antecedents(cls, mentions: list[Mention]) -> dict[int, int]:
        """short mention index -> index of its antecedent: the mention with the most tokens of which
        its tokens are a proper subset (ties: the nearest one, earlier first). Uses surfaces only."""
        toks = [cls._tokens(m.surface) for m in mentions]
        out: dict[int, int] = {}
        for i, ti in enumerate(toks):
            if not ti:
                continue
            best = None
            for j, tj in enumerate(toks):
                if j != i and len(tj) > len(ti) and ti < tj:
                    key = (len(tj), -abs(j - i), -(j > i))
                    if best is None or key > best[0]:
                        best = (key, j)
            if best is not None:
                out[i] = best[1]
        return out

    def _add_coref(
        self, doc: Document, per_mention: dict[int, list[int]], priors: dict[tuple[int, int], float]
    ) -> None:
        deg = self.kb.in_degree()
        ante = self.coref_antecedents(doc.mentions)
        snap = {j: list(per_mention[j]) for j in set(ante.values())}  # before any borrowing
        for i, j in ante.items():
            ranked = sorted(snap[j], key=lambda e: (-priors.get((j, e), 0.0), -int(deg[e])))
            info = {e: r for r, e in enumerate(ranked)}
            self._tl.coref[i] = (j, set(snap[j]), info)
            for e in ranked[: self.s.coref_k]:
                if e not in per_mention[i]:
                    per_mention[i].append(e)
                    self._tl.coref_added.add((i, e))
                self._meta.setdefault((i, e), {})["coref"] = 1

    def _add_prior(
        self, doc: Document, labels: dict[int, str], per_mention: dict[int, list[int]]
    ) -> dict[tuple[int, int], float]:
        """Look up p(e|m) for the expanded label and the raw surface; add the top ``prior_k``."""
        idx = list(labels)
        fetch = max(self.s.prior_k, 100)
        prior = functools.partial(self.kb.prior, k=fetch)
        exp = self._cached(f"prior:{fetch}", [labels[i] for i in idx], prior)
        raw = self._cached(f"prior:{fetch}", [doc.mentions[i].surface for i in idx], prior)
        facts = self.kb.entity_facts(e for lst in exp + raw for e, _ in lst)
        priors: dict[tuple[int, int], float] = {}
        for i, a, b in zip(idx, exp, raw, strict=True):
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

    def _add_dense(
        self, dense: DenseIndex, labels: dict[int, str], per_mention: dict[int, list[int]]
    ) -> None:
        """Name-constrained dense retrieval: entities whose labels contain every mention token,
        ranked by description similarity to the mention's context."""
        deg = self.kb.in_degree()
        picked: dict[int, list[int]] = {}
        for i, label in labels.items():
            ents = self._dense_pool(label, deg)
            if not len(ents):
                continue
            sims = dense.similarity(self._qvec[i], ents) + self.s.dense_pop * np.log1p(deg[ents])
            k = min(self.s.dense_k * 3, len(sims))  # headroom for filtered ones
            top = np.argpartition(-sims, k - 1)[:k]
            top = top[np.argsort(-sims[top], kind="stable")]
            picked[i] = ents[top].tolist()
        facts = self.kb.entity_facts(e for v in picked.values() for e in v)
        for i, ents in picked.items():
            n = 0
            for e in ents:
                target, is_disamb, tflag = facts[e]
                if is_disamb or (not self.s.common_entities and tflag == TYPE_OTHER):
                    continue
                if target not in per_mention[i]:
                    per_mention[i].append(target)
                self._meta.setdefault((i, target), {})["dense"] = 1
                n += 1
                if n >= self.s.dense_k:
                    break

    def _dense_pool(self, label: str, deg: np.ndarray) -> np.ndarray:
        """Entities whose labels contain the label's tokens, capped to the most linked
        ``dense_pool``. Cached per (KB version, label): mentions repeat a lot across requests."""
        key = (self.kb.graph.version, id(self.kb.index), label)
        cache = self.__dict__.setdefault("_pool_cache", {})
        hit = cache.get(key)
        if hit is not None:
            return hit
        ents = self.kb.entities_with_tokens(label)
        if len(ents) > self.s.dense_pool:  # keep the most linked ones
            ents = np.sort(
                ents[np.argsort(-deg[ents], kind="stable")[: self.s.dense_pool]]
            )  # ties: lowest id
        if len(cache) >= 50_000:
            cache.clear()
        cache[key] = ents
        return ents

    def _add_partial_names(self, labels: dict[int, str], per_mention: dict[int, list[int]]) -> None:
        idx = list(labels)
        deg = self.kb.in_degree()
        res = self.kb.search_tokens([labels[i] for i in idx], self.s.fuzzy_kind, limit=50_000)
        if self.s.fuzzy_kind != LABEL:
            res2 = self.kb.search_tokens([labels[i] for i in idx], LABEL, limit=50_000)
            res = [a + b for a, b in zip(res, res2, strict=True)]
        picked: dict[int, list[int]] = {}
        for i, r in zip(idx, res, strict=True):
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

    def _cached(self, name: str, keys: list, compute) -> list:
        """Per-label memo keyed by the KB snapshot; mentions repeat a lot across requests."""
        cache = self.__dict__.setdefault("_memo", {})
        snap = (self.kb.graph.version, id(self.kb.index))
        out: list = [None] * len(keys)
        miss = []
        for j, k in enumerate(keys):
            hit = cache.get((snap, name, k))
            if hit is None:
                miss.append(j)
            else:
                out[j] = hit
        if miss:
            res = compute([keys[j] for j in miss])
            if len(cache) > 200_000:
                cache.clear()
            for j, r in zip(miss, res, strict=True):
                cache[(snap, name, keys[j])] = r
                out[j] = r
        return out

    def _search(self, labels: list[str], kind: int, exact: bool) -> list[list[tuple[int, str]]]:
        return self._cached(
            f"search:{kind}:{exact}", labels, lambda ls: self._search_uncached(ls, kind, exact)
        )

    def _search_uncached(
        self, labels: list[str], kind: int, exact: bool
    ) -> list[list[tuple[int, str]]]:
        if exact:
            res = self.kb.search_exact(labels, kind)
        else:
            # sim >= threshold bounds the length ratio; 2x the slack keeps it a safe superset
            res = self.kb.search_tokens(
                labels, kind, length_window=2 * (1 - self.s.threshold_trigram)
            )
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

    def _search_with_fallbacks(
        self, labels: dict[int, str], kind: int, exact: bool
    ) -> dict[int, list[tuple[int, str, str]]]:
        """Search; for empty results retry without "'s" / trailing "s" (Java order).

        DEPARTURE: the final Stanford-lemma + Lancaster-stem fallback is not ported.
        """
        idx = list(labels)
        res = self._search([labels[i] for i in idx], kind, exact)
        out = {i: [(e, lab, labels[i]) for e, lab in r] for i, r in zip(idx, res, strict=True)}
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
            for i, r in zip(ridx, res, strict=True):
                out[i] = [(e, lab, retry[i]) for e, lab in r]
        return out

    # ----- learned ranker -------------------------------------------------------------------------
    FEATURES = BASE_COLUMNS
    COREF_FEATURES = COREF_COLUMNS
    TEAM_FEATURES = TEAM_COLUMNS
    DOC_FEATURES = DOC_COLUMNS
    GNN_FEATURES = GNN_FEATURES
    TYPE_FEATURES = TYPE_FEATURES
    SECOND_FEATURES = SECOND_COLUMNS
    TAGS = ("NONE", "PER", "LOC", "ORG", "MISC")  # same codes as KnowledgeBase.COARSE

    def feature_names(self, stage: str = "full") -> tuple[str, ...]:
        """Columns of the first-pass ranker ("full") or of the second-pass ranker ("second"),
        from the group registry (features.py); ``Settings.drop_features`` takes columns or groups."""
        return feature_columns(self.s, stage)

    def _model(self):
        if getattr(self, "_cb", None) is not None:
            return self._cb
        with self._load_lock:
            if getattr(self, "_cb", None) is not None:
                return self._cb
            from catboost import CatBoost

            if not self.s.model_path:
                raise ValueError("algorithm 'ranker' needs Settings.model_path")
            check_model_card(self.s.model_path, self.feature_names(), self.s)
            cb = CatBoost()
            cb.load_model(self.s.model_path)
            self._cb = cb
        return self._cb

    def _model2(self):
        if getattr(self, "_cb2", None) is not None:
            return self._cb2
        with self._load_lock:
            if getattr(self, "_cb2", None) is None:
                import hashlib
                from pathlib import Path

                from catboost import CatBoost

                if not self.s.model2_path:
                    raise ValueError("second_pass needs Settings.model2_path")
                card = check_model_card(self.s.model2_path, self.feature_names("second"), self.s)
                sha = hashlib.sha256(Path(self.s.model_path).read_bytes()).hexdigest()
                if card.get("first_model_sha256") != sha:
                    raise ValueError("second-pass model was trained on another first-pass model")
                cb = CatBoost()
                cb.load_model(self.s.model2_path)
                self._cb2 = cb
        return self._cb2

    # features computable before the graph step (used by the stage-1 pruning model)
    CHEAP_FEATURES = CHEAP_COLUMNS

    @staticmethod
    def _groups(cm: np.ndarray):
        bounds = np.flatnonzero(np.diff(cm)) + 1  # pairs are grouped by mention
        return list(zip(np.r_[0, bounds], np.r_[bounds, len(cm)], strict=True))

    def _cheap_columns(  # noqa: PLR0915
        self, doc: Document, per_mention: list[list[int]], priors: dict
    ) -> tuple[list[tuple[int, int]], dict[str, np.ndarray]]:
        pairs = [(mi, e) for mi, cands in enumerate(per_mention) for e in cands]
        if not pairs:
            return [], {}
        deg = self.kb.in_degree()
        m = len(pairs)
        cm = np.array([mi for mi, _ in pairs])
        groups = self._groups(cm)
        ent = np.array([e for _, e in pairs], dtype=np.int64)
        pv = np.array([priors.get(pr, 0.0) for pr in pairs])
        dv = deg[ent].astype(np.float64)
        meta_all = getattr(self._tl, "meta", {})
        flags = np.array(
            [
                [
                    meta_all.get(pr, {}).get(f, 0)
                    for f in ("exact", "fuzzy", "prior", "partial", "dense")
                ]
                + [meta_all.get(pr, {}).get("sim", -1.0)]
                for pr in pairs
            ],
            dtype=np.float64,
        )
        prior_rank = np.empty(m)
        prior_rel = np.empty(m)
        deg_rank = np.empty(m)
        n_cands = np.empty(m)
        for lo, hi in groups:
            p_ = pv[lo:hi]
            d_ = dv[lo:hi]
            prior_rank[lo:hi] = np.where(p_ > 0, (p_[None, :] > p_[:, None]).sum(1), 999)
            top = p_.max()
            prior_rel[lo:hi] = p_ / top if top > 0 else 0.0
            deg_rank[lo:hi] = (d_[None, :] > d_[:, None]).sum(1)
            n_cands[lo:hi] = hi - lo
        surf = [doc.mentions[mi].surface for mi, _ in pairs]
        dsim = np.zeros(m)
        drank = np.zeros(m)
        dgap = np.zeros(m)
        has_desc = np.zeros(m)
        if getattr(self._tl, "qvec", None) is not None:
            dense = DenseIndex.load(self.s.dense_path)
            q = self._qvec[cm]
            dsim = np.einsum("ij,ij->i", dense.vectors[ent].astype(np.float32), q).astype(
                np.float64
            )
            has_desc = dense.has[ent].astype(np.float64)
            for lo, hi in groups:
                d_ = dsim[lo:hi]
                drank[lo:hi] = (d_[None, :] > d_[:, None]).sum(1)
                dgap[lo:hi] = d_.max() - d_
        coarse = self.kb.coarse_types()[ent].astype(np.float64)
        tag_code = {t: i for i, t in enumerate(self.TAGS)}
        tag = np.array(
            [tag_code.get(doc.mentions[mi].tag or "NONE", 0) for mi, _ in pairs], dtype=np.float64
        )
        # 1 match, 0 mismatch, -1 unknown (no NER tag or untyped entity)
        type_match = np.where((tag == 0) | (coarse == 0), -1.0, (tag == coarse).astype(np.float64))
        cols = {
            "prior": pv,
            "log_prior": np.log(pv + 1e-4),
            "prior_rank": prior_rank,
            "prior_rel": prior_rel,
            "src_exact": flags[:, 0],
            "src_fuzzy": flags[:, 1],
            "src_prior": flags[:, 2],
            "src_partial": flags[:, 3],
            "src_dense": flags[:, 4],
            "string_sim": flags[:, 5],
            "log_indegree": np.log1p(dv),
            "n_candidates": n_cands,
            "mention_chars": np.array([len(t) for t in surf], dtype=np.float64),
            "mention_tokens": np.array([len(t.split()) for t in surf], dtype=np.float64),
            "n_mentions": np.full(m, float(len(per_mention))),
            "indegree_rank": deg_rank,
            "entity_coarse": coarse,
            "mention_tag": tag,
            "type_match": type_match,
            "dense_sim": dsim,
            "dense_rank": drank,
            "dense_gap": dgap,
            "has_description": has_desc,
            # kept for the graph stage
            "_cm": cm,
            "_ent": ent,
            "_pv": pv,
        }
        if self.s.coref:
            cols.update(self._coref_columns(doc, pairs, priors))
        if self.s.team_path:
            cols.update(self._team_columns(doc, cm, ent, pv, groups))
        if self.s.doc_context:
            dsim_doc = np.zeros(m)
            dgap_doc = np.zeros(m)
            if getattr(self._tl, "dvec", None) is not None:
                dsim_doc = (
                    DenseIndex.load(self.s.dense_path).vectors[ent].astype(np.float32)
                    @ self._tl.dvec
                ).astype(np.float64)
                for lo, hi in groups:
                    dgap_doc[lo:hi] = dsim_doc[lo:hi].max() - dsim_doc[lo:hi]
            cols.update({"doc_sim": dsim_doc, "doc_sim_gap": dgap_doc})
        return pairs, cols

    def _types(self) -> tuple[TypeIndex, MentionTyper]:
        cache = self.__dict__.setdefault("_type_cache", {})
        if self.s.type_path not in cache:
            with self._load_lock:
                if self.s.type_path not in cache:
                    cache[self.s.type_path] = (
                        TypeIndex.shared(str(self.s.type_path)),
                        MentionTyper.load(Path(self.s.type_path) / "typer"),
                    )
        return cache[self.s.type_path]

    def _type_columns(
        self, doc: Document, cm: np.ndarray, ent: np.ndarray, groups
    ) -> dict[str, np.ndarray]:
        index, typer = self._types()
        enc = encoder(typer.card["encoder"])
        x = encode_mentions(
            enc, [(doc.text, m.start, m.end) for m in doc.mentions], typer.card.get("window", 150)
        )
        return type_columns(typer.predict(x), cm, ent, index, groups)

    def _team_flags(self) -> np.ndarray:
        cache = self.__dict__.setdefault("_team_cache", {})
        if self.s.team_path not in cache:
            cache[self.s.team_path] = np.load(Path(self.s.team_path) / "flags.npy")
        return cache[self.s.team_path]

    def _team_columns(
        self, doc: Document, cm: np.ndarray, ent: np.ndarray, pv: np.ndarray, groups
    ) -> dict[str, np.ndarray]:
        m = len(ent)
        team = self._team_flags()[ent].astype(np.float64)
        share = np.zeros(m)
        top_team = []  # per mention: is its best-prior candidate a team?
        for lo, hi in groups:
            share[lo:hi] = team[lo:hi].mean()
            top_team.append(team[lo + int(np.argmax(pv[lo:hi]))])
        text = doc.text
        digits = sum(c.isdigit() for c in text) / max(1, len(text))
        return {
            "cand_is_team": team,
            "mention_team_share": share,
            "doc_sportiness": np.full(m, float(np.mean(top_team))),
            "doc_digits": np.full(m, digits),
        }

    def _coref_columns(
        self, doc: Document, pairs: list[tuple[int, int]], priors: dict
    ) -> dict[str, np.ndarray]:
        m = len(pairs)
        c = {k: np.zeros(m) for k in self.COREF_FEATURES}
        c["coref_rank"][:] = 999
        info_all = getattr(self._tl, "coref", {})
        added = getattr(self._tl, "coref_added", set())
        for k, (mi, e) in enumerate(pairs):
            if mi not in info_all:
                continue
            j, cands_j, rank = info_all[mi]
            c["coref_has"][k] = 1
            c["coref_cand"][k] = e in cands_j
            c["coref_prior"][k] = priors.get((j, e), 0.0)
            c["coref_rank"][k] = rank.get(e, 999)
            c["coref_added"][k] = (mi, e) in added
            c["coref_tokens"][k] = len(self._tokens(doc.mentions[j].surface))
        return c

    def cheap_features(
        self, doc: Document, per_mention, priors
    ) -> tuple[list[tuple[int, int]], np.ndarray]:
        pairs, cols = self._cheap_columns(doc, per_mention, priors)
        if not pairs:
            return [], np.empty((0, len(self.CHEAP_FEATURES)))
        return pairs, np.column_stack([cols[f] for f in self.CHEAP_FEATURES]).astype(np.float64)

    def _prune_model(self):
        if getattr(self, "_cb1", None) is not None:
            return self._cb1
        with self._load_lock:
            if getattr(self, "_cb1", None) is None:
                from catboost import CatBoost

                # stage 1 runs before the graph step: graph settings don't bind it
                check_model_card(
                    self.s.prune_model_path,
                    self.CHEAP_FEATURES,
                    dataclasses.replace(self.s, prune_model_path=None, gnn_path=None),
                    ignore=(
                        "graph_mode",
                        "prune_k",
                        "max_depth",
                        "max_out_degree",
                        "coref",
                        "coref_k",
                        "team_path",
                        "type_path",
                        "doc_context",
                        "graph_extra",
                        "mw_k",
                        "mw_hub_cap",
                        "ppr_iters",
                        "ppr_alpha",
                        "tcoh_path",
                        "gnn_path",
                    ),
                )
                cb = CatBoost()
                cb.load_model(self.s.prune_model_path)
                self._cb1 = cb
        return self._cb1

    def _prune(
        self, doc: Document, per_mention: list[list[int]], seeds: list[int], priors: dict
    ) -> tuple[list[list[int]], list[int]]:
        """Keep the ``prune_k`` best candidates per mention by the stage-1 model."""
        if not self.s.prune_model_path or not any(len(c) > self.s.prune_k for c in per_mention):
            return per_mention, seeds
        pairs, x = self.cheap_features(doc, per_mention, priors)
        score = self._prune_model().predict(
            x, prediction_type="RawFormulaVal", thread_count=_PREDICT_THREADS
        )
        by_m: dict[int, list[tuple[float, int, int]]] = {}
        for k, ((mi, e), sc) in enumerate(zip(pairs, score, strict=True)):
            by_m.setdefault(mi, []).append((-sc, k, e))
        kept = [
            [e for _, _, e in sorted(by_m.get(mi, []))[: self.s.prune_k]]
            for mi in range(len(per_mention))
        ]
        if self.s.coref:  # stage 1 knows nothing about coreference: borrowed candidates survive it
            for mi, (_j, _, info) in self._tl.coref.items():
                kept[mi] += [
                    e
                    for e in per_mention[mi]
                    if info.get(e, 999) < self.s.coref_k and e not in kept[mi]
                ]
        keep = {e for c in kept for e in c}
        # keep the original insertion order of candidates and seeds
        kept = [[e for e in c if e in set(k_)] for c, k_ in zip(per_mention, kept, strict=True)]
        return kept, [e for e in seeds if e in keep]

    def _features(
        self, doc: Document, per_mention: list[list[int]], priors: dict, sub, local: dict[int, int]
    ) -> tuple[list[tuple[int, int]], np.ndarray]:
        """One row per (mention, candidate); columns follow ``FEATURES``."""
        pairs, cols = self._cheap_columns(doc, per_mention, priors)
        if not pairs:
            return [], np.empty((0, len(self.FEATURES)))
        cm, ent, pv = cols["_cm"], cols["_ent"], cols["_pv"]
        groups = self._groups(cm)
        m = len(pairs)
        if sub is None:  # graph_mode == "fast"
            coh = candidate_coherence(
                getattr(self._tl, "graph", None) or self.kb.graph,
                ent,
                cm,
                len(per_mention),
                self.s.max_out_degree,
            ) / max(1, len(per_mention) - 1)
            hits_col = pr_col = np.zeros(m)
        else:
            n_nodes = max(1, len(sub.nodes))
            auth, _ = hits(sub.adj, self.s.hits_iterations)
            pr = pagerank(sub.adj)
            cl = np.array([local[e] for _, e in pairs])
            coh = coherence(sub.adj, cl, cm, len(per_mention)) / max(1, len(per_mention) - 1)
            hits_col, pr_col = auth[cl] * n_nodes, pr[cl] * n_nodes
        coh_gap = np.empty(m)
        for lo, hi in groups:
            coh_gap[lo:hi] = coh[lo:hi].max() - coh[lo:hi]
        kge_coh = np.zeros(m)
        kge_w = np.zeros(m)
        kge_gap = np.zeros(m)
        if self.s.kge_path and len(per_mention) > 1:
            emb = DenseIndex.load(self.s.kge_path).vectors[ent].astype(np.float32)
            cos = emb @ emb.T  # (pairs, pairs)
            w = np.maximum(pv, 1e-3)  # prior-weighted variant: trust likely candidates more
            n_m = len(per_mention)
            best = np.full((m, n_m), -1.0)
            best_w = np.zeros((m, n_m))
            for lo, hi in groups:
                j = cm[lo]
                best[:, j] = cos[:, lo:hi].max(axis=1)
                best_w[:, j] = (cos[:, lo:hi] * w[lo:hi]).max(axis=1)
            own = np.zeros((m, n_m), dtype=bool)
            own[np.arange(m), cm] = True
            present = np.zeros(n_m, dtype=bool)
            present[np.unique(cm)] = True
            mask = present[None, :] & ~own
            cnt = np.maximum(mask.sum(1), 1)
            kge_coh = np.where(mask, best, 0).sum(1) / cnt
            kge_w = np.where(mask, best_w, 0).sum(1) / cnt
            for lo, hi in groups:
                kge_gap[lo:hi] = kge_coh[lo:hi].max() - kge_coh[lo:hi]
        if self.s.type_path:
            cols.update(self._type_columns(doc, cm, ent, groups))
        if self.s.gnn_path:
            gi = GnnIndex.load(self.s.gnn_path)
            x = encode_mentions(
                encoder(gi.card.get("encoder", "minishlab/potion-base-8M")),
                [(doc.text, m.start, m.end) for m in doc.mentions],
                gi.card.get("window", 150),
            )
            cols.update(
                gnn_columns(gi, gi.context_vectors(x), cm, ent, pv, groups, len(per_mention))
            )
        if self.s.graph_extra:
            cols.update(self._extra_graph_columns(cm, ent, pv, groups, len(per_mention)))
        cols.update(
            {
                "coherence": coh,
                "hits_auth": hits_col,
                "local_pagerank": pr_col,
                "coherence_gap": coh_gap,
                "kge_coh": kge_coh,
                "kge_coh_w": kge_w,
                "kge_gap": kge_gap,
            }
        )
        return pairs, np.column_stack([cols[f] for f in self.feature_names()]).astype(np.float64)

    def _aux(self) -> GraphAux:
        if getattr(self, "_graph_aux", None) is None:
            with self._load_lock:
                if getattr(self, "_graph_aux", None) is None:
                    self._graph_aux = GraphAux.load(self.s.graph_dir, self.kb.fingerprint())
        return self._graph_aux

    def _extra_graph_columns(  # noqa: PLR0915
        self, cm: np.ndarray, ent: np.ndarray, pv: np.ndarray, groups, n_m: int
    ) -> dict[str, np.ndarray]:
        """Columns of ``graph_extra`` (see graphfeat.py); computed only for the groups asked for."""
        aux = self._aux()
        m = len(ent)
        wanted = self.s.graph_extra
        cols: dict[str, np.ndarray] = {}
        w = np.maximum(pv, 1e-3)
        present = np.zeros(n_m, dtype=bool)
        present[np.unique(cm)] = True
        mask = present[None, :] & ~(
            np.arange(n_m)[None, :] == cm[:, None]
        )  # (pairs, mentions): other mentions
        cnt = np.maximum(mask.sum(1), 1)
        if "pr" in wanted:
            pr = overlay_pagerank(aux.pagerank, self.s.graph_dir)[ent].astype(np.float64)
            rank = np.empty(m)
            for lo, hi in groups:
                rank[lo:hi] = (pr[lo:hi][None, :] > pr[lo:hi][:, None]).sum(1)
            cols.update({"log_pagerank": np.log(pr * aux.n + 1e-9), "pagerank_rank": rank})
        if "mw" in wanted and n_m > 1:
            sel = np.concatenate(
                [lo + np.argsort(-pv[lo:hi], kind="stable")[: self.s.mw_k] for lo, hi in groups]
            )
            rel = mw_relatedness(aux, ent, ent[sel], self.s.mw_hub_cap)  # (pairs, selected)
            best = np.zeros((m, n_m))
            best_w = np.zeros((m, n_m))
            sel_m = cm[sel]
            for j in np.unique(sel_m):
                c = np.flatnonzero(sel_m == j)
                best[:, j] = rel[:, c].max(axis=1)
                best_w[:, j] = (rel[:, c] * w[sel[c]]).max(axis=1)
            mw = np.where(mask, best, 0).sum(1) / cnt
            mww = np.where(mask, best_w, 0).sum(1) / cnt
            gap = np.empty(m)
            for lo, hi in groups:
                gap[lo:hi] = mw[lo:hi].max() - mw[lo:hi]
            cols.update({"mw_coh": mw, "mw_coh_w": mww, "mw_gap": gap})
        elif "mw" in wanted:
            cols.update({"mw_coh": np.zeros(m), "mw_coh_w": np.zeros(m), "mw_gap": np.zeros(m)})
        if "ppr" in wanted:
            score = np.zeros(m)
            if n_m > 1:
                g = getattr(self._tl, "graph", None) or self.kb.graph
                u, inv = np.unique(ent, return_inverse=True)
                restart = np.zeros((len(u), n_m))
                for lo, hi in groups:  # restart of mention j: its candidates by prior, summing to 1
                    np.add.at(restart[:, cm[lo]], inv[lo:hi], w[lo:hi] / w[lo:hi].sum())
                x = ppr_mass(
                    g, aux, u, restart, self.s.max_out_degree, self.s.ppr_iters, self.s.ppr_alpha
                )
                score = np.log(np.where(mask, x[inv], 0).sum(1) + 1e-6)
            gap = np.empty(m)
            for lo, hi in groups:
                gap[lo:hi] = score[lo:hi].max() - score[lo:hi]
            cols.update({"ppr": score, "ppr_gap": gap})
        if "tc" in wanted:
            tc = np.zeros(m)
            top = np.zeros(m)
            if n_m > 1:
                if getattr(self, "_tprof", None) is None:
                    self._tprof = TypeProfile.load(self.s.tcoh_path)
                tc, top = type_coherence(self._tprof, ent, cm, w, n_m, groups)
            gap = np.empty(m)
            for lo, hi in groups:
                gap[lo:hi] = tc[lo:hi].max() - tc[lo:hi]
            cols.update({"type_coh": tc, "type_coh_gap": gap, "type_coh_top": top})
        return cols

    def second_columns(
        self,
        pairs: list[tuple[int, int]],
        n_mentions: int,
        s1: np.ndarray,
        graph: GraphVersion | None = None,
    ) -> np.ndarray:
        """SECOND_FEATURES for every (mention, entity) pair given the first-pass scores ``s1``.

        Only ids and scores go in (never the gold): each candidate is compared with the current
        top-1 entity of every OTHER mention, weighted by that mention's softmax confidence."""
        m = len(pairs)
        cm = np.array([mi for mi, _ in pairs])
        ent = np.array([e for _, e in pairs], dtype=np.int64)
        s1 = np.asarray(s1, dtype=np.float64)
        groups = self._groups(cm)
        p1 = np.empty(m)
        gap = np.empty(m)
        top = np.empty(len(groups), dtype=np.int64)
        for g, (lo, hi) in enumerate(groups):
            v = s1[lo:hi]
            ex = np.exp(v - v.max())
            p1[lo:hi] = ex / ex.sum()
            gap[lo:hi] = v.max() - v
            top[g] = lo + int(np.argmax(v))
        tm = cm[top]  # mention of each group, aligned with top
        w = p1[top]
        other = (tm[None, :] != cm[:, None]) * w[None, :]  # (pairs, groups) weights, own mention 0
        den = np.maximum(other.sum(1), 1e-9)
        out = np.zeros((m, 6))
        if len(groups) > 1:
            g = graph or getattr(self._tl, "graph", None) or self.kb.graph
            _, inv, r = candidate_relation(g, ent, self.s.max_out_degree)
            rel = r.toarray()[np.ix_(inv, inv[top])].astype(np.float64)
            out[:, 0] = (rel * other).sum(1) / den
            if self.s.kge_path:
                v = DenseIndex.load(self.s.kge_path).vectors
                cos = v[ent].astype(np.float32) @ v[ent[top]].astype(np.float32).T
                out[:, 2] = (cos * other).sum(1) / den
        coarse = self.kb.coarse_types()[ent].astype(np.int64)
        same = (coarse[:, None] == coarse[top][None, :]) & (coarse[:, None] > 0)
        out[:, 4] = (same * other).sum(
            1
        ) / den  # share of the others' predictions of my coarse type
        if self.s.team_path:
            team = self._team_flags()[ent]
            out[:, 5] = ((team[:, None] == team[top][None, :]) * other).sum(1) / den
        for lo, hi in groups:
            out[lo:hi, 1] = out[lo:hi, 0].max() - out[lo:hi, 0]
            out[lo:hi, 3] = out[lo:hi, 2].max() - out[lo:hi, 2]
        return np.column_stack(
            [s1, gap, p1, out[:, 0], out[:, 1], out[:, 2], out[:, 3], out[:, 4], out[:, 5]]
        )

    def features(self, doc: Document, graph: GraphVersion | None = None):
        """(pairs, X) for training a ranker: pairs are (mention index, entity id)."""
        g = graph or self.kb.graph
        per_mention, seeds, priors = self._candidates(doc)
        per_mention, seeds = self._prune(doc, per_mention, seeds, priors)
        self._tl.graph = g
        if self.s.graph_mode == "fast":
            return self._features(doc, per_mention, priors, None, {})
        sub = bfs_subgraph(
            g, np.array(seeds, dtype=np.int64), self.s.max_depth, self.s.max_out_degree
        )
        local = {int(u): k for k, u in enumerate(sub.nodes.tolist())}
        return self._features(doc, per_mention, priors, sub, local)

    def candidates_only(self, doc: Document):
        """(per_mention, seeds, priors) without the graph step (stage-1 training)."""
        return self._candidates(doc)

    # ----- run ----------------------------------------------------------------------------------
    def run(self, doc: Document, graph: GraphVersion | None = None) -> tuple[list[Result], Trace]:  # noqa: PLR0915
        g = graph or self.kb.graph  # pin one version for the whole document
        t0 = time.perf_counter()
        per_mention, seeds, priors = self._candidates(doc)
        per_mention, seeds = self._prune(doc, per_mention, seeds, priors)
        self._tl.graph = g
        t1 = time.perf_counter()
        fast = self.s.graph_mode == "fast" and self.s.algorithm == "ranker"
        if fast:
            sub = Subgraph(
                np.array(seeds, dtype=np.int64),
                np.zeros(len(seeds), dtype=np.int8),
                sp.csr_matrix((len(seeds), len(seeds))),
            )
        else:
            sub = bfs_subgraph(
                g, np.array(seeds, dtype=np.int64), self.s.max_depth, self.s.max_out_degree
            )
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
        elif self.s.algorithm == "ranker":
            score = np.zeros(len(sub.nodes))  # the model scores every pair; HITS runs in _features
        elif self.s.algorithm in ("prior", "hybrid"):
            score, _ = hits(sub.adj, self.s.hits_iterations)  # authority: tie-break only
        else:
            raise ValueError(f"unknown algorithm {self.s.algorithm!r}")

        local = {int(u): k for k, u in enumerate(sub.nodes.tolist())}
        pair_score: dict[tuple[int, int], float] = {}
        if self.s.algorithm == "ranker":
            pairs, x = self._features(doc, per_mention, priors, None if fast else sub, local)
            if pairs:
                pred = self._model().predict(
                    x, prediction_type="RawFormulaVal", thread_count=_PREDICT_THREADS
                )
                if self.s.second_pass:
                    x2 = np.column_stack([x, self.second_columns(pairs, len(per_mention), pred, g)])
                    pred = self._model2().predict(
                        x2, prediction_type="RawFormulaVal", thread_count=_PREDICT_THREADS
                    )
                pair_score = {pr: float(v) for pr, v in zip(pairs, pred, strict=True)}
        elif self.s.algorithm in ("prior", "hybrid"):
            coh_pair: dict[tuple[int, int], float] = {}
            if self.s.algorithm == "hybrid":
                pairs = [(mi, e) for mi, cands in enumerate(per_mention) for e in cands]
                if pairs:
                    cl = np.array([local[e] for _, e in pairs])
                    cm = np.array([mi for mi, _ in pairs])
                    coh = coherence(sub.adj, cl, cm, len(per_mention))
                    norm = max(1, len(per_mention) - 1)
                    coh_pair = {pr: c / norm for pr, c in zip(pairs, coh.tolist(), strict=True)}
            for mi, cands in enumerate(per_mention):
                for e in cands:
                    p = priors.get((mi, e), 0.0)
                    if self.s.algorithm == "prior":
                        pair_score[(mi, e)] = p + 1e-6 * score[local[e]]
                    else:
                        pair_score[(mi, e)] = (
                            np.log(p + 1e-3)
                            + self.s.beta * coh_pair.get((mi, e), 0.0)
                            + 1e-6 * score[local[e]]
                        )
        t3 = time.perf_counter()

        def sc(mi: int, e: int) -> float:
            return pair_score[(mi, e)] if pair_score else float(score[local[e]])

        uris = self.kb.uris(seeds)
        pos = {e: k for k, e in enumerate(seeds)}
        results = []
        for mi, (m, cands) in enumerate(zip(doc.mentions, per_mention, strict=True)):
            ranked = sorted(cands, key=lambda e: (-sc(mi, e), pos[e]))
            best = ranked[0] if ranked else None
            results.append(
                Result(
                    m,
                    uris.get(best) if best is not None else None,
                    sc(mi, best) if best is not None else 0.0,
                    [(uris[e], sc(mi, e)) for e in ranked],
                )
            )
        trace = Trace(
            g.version,
            len(seeds),
            len(sub.nodes),
            int(sub.adj.nnz),
            (t1 - t0) * 1e3,
            (t2 - t1) * 1e3,
            (t3 - t2) * 1e3,
        )
        return results, trace
