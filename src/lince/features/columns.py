"""Ranker feature columns, computed per (mention, candidate) pair.

The order of the columns handed to a model comes from the registry in ``features/registry.py``; this module
only computes them by name.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lince.artefacts.cbd import CbdIndex, cbd_columns
from lince.artefacts.gnn import GnnIndex, gnn_columns
from lince.artefacts.patches import overlay_pagerank, team_flags
from lince.artefacts.types import MentionTyper, TypeIndex, encode_mentions, type_columns
from lince.core.document import Document
from lince.core.settings import Settings
from lince.features.registry import BASE_COLUMNS, CHEAP_COLUMNS, COREF_COLUMNS, feature_columns
from lince.graph.csr import GraphVersion, coherence, hits, pagerank
from lince.graph.fastcoh import candidate_coherence, candidate_relation
from lince.graph.signals import GraphAux, TypeProfile, mw_relatedness, ppr_mass, type_coherence
from lince.index.candidates import mention_tokens
from lince.index.dense import DenseIndex, encoder
from lince.kb.store import KnowledgeBase

TAGS = ("NONE", "PER", "LOC", "ORG", "MISC")  # same codes as KnowledgeBase.COARSE


def mention_groups(cm: np.ndarray):
    bounds = np.flatnonzero(np.diff(cm)) + 1  # pairs are grouped by mention
    return list(zip(np.r_[0, bounds], np.r_[bounds, len(cm)], strict=True))


class ColumnResources:
    """Artefacts the columns read, loaded once per owner and shared by its threads."""

    def __init__(self, lock: threading.Lock):
        self._lock = lock
        self._types: dict = {}
        self._graph_aux: GraphAux | None = None
        self._tprof: TypeProfile | None = None

    def types(self, type_path) -> tuple[TypeIndex, MentionTyper]:
        cache = self._types
        if type_path not in cache:
            with self._lock:
                if type_path not in cache:
                    cache[type_path] = (
                        TypeIndex.shared(str(type_path)),
                        MentionTyper.load(Path(type_path) / "typer"),
                    )
        return cache[type_path]

    def team_at(self, team_path, ent: np.ndarray) -> np.ndarray:
        """Legacy flag tables can be shorter than the current KB."""
        flags = team_flags(team_path)
        out = np.zeros(len(ent), dtype=flags.dtype)
        inb = ent < len(flags)
        out[inb] = flags[ent[inb]]
        return out

    def graph_aux(self, graph_dir: str, kb: KnowledgeBase) -> GraphAux:
        if self._graph_aux is None:
            with self._lock:
                if self._graph_aux is None:
                    self._graph_aux = GraphAux.load(graph_dir, kb.fingerprint())
        return self._graph_aux

    def type_profile(self, tcoh_path: str) -> TypeProfile:
        if self._tprof is None:
            self._tprof = TypeProfile.load(tcoh_path)
        return self._tprof


@dataclass
class Columns:
    """Column computation for one document. ``tl`` is the owner's thread-local scratch written by
    candidate generation (``meta``, ``qvec``, ``dvec``, ``coref``, ``coref_added``, ``graph``)."""

    kb: KnowledgeBase
    s: Settings
    tl: threading.local
    res: ColumnResources

    def cheap_columns(  # noqa: PLR0915
        self, doc: Document, per_mention: list[list[int]], priors: dict
    ) -> tuple[list[tuple[int, int]], dict[str, np.ndarray]]:
        pairs = [(mi, e) for mi, cands in enumerate(per_mention) for e in cands]
        if not pairs:
            return [], {}
        deg = self.kb.in_degree()
        m = len(pairs)
        cm = np.array([mi for mi, _ in pairs])
        groups = mention_groups(cm)
        ent = np.array([e for _, e in pairs], dtype=np.int64)
        pv = np.array([priors.get(pr, 0.0) for pr in pairs])
        dv = deg[ent].astype(np.float64)
        meta_all = getattr(self.tl, "meta", {})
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
        if getattr(self.tl, "qvec", None) is not None:
            dense = DenseIndex.load(self.s.dense_path)
            q = self.tl.qvec[cm]
            dsim = np.einsum("ij,ij->i", dense.vectors[ent].astype(np.float32), q).astype(
                np.float64
            )
            has_desc = dense.has[ent].astype(np.float64)
            for lo, hi in groups:
                d_ = dsim[lo:hi]
                drank[lo:hi] = (d_[None, :] > d_[:, None]).sum(1)
                dgap[lo:hi] = d_.max() - d_
        coarse = self.kb.coarse_types()[ent].astype(np.float64)
        tag_code = {t: i for i, t in enumerate(TAGS)}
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
            if getattr(self.tl, "dvec", None) is not None:
                dsim_doc = (
                    DenseIndex.load(self.s.dense_path).vectors[ent].astype(np.float32)
                    @ self.tl.dvec
                ).astype(np.float64)
                for lo, hi in groups:
                    dgap_doc[lo:hi] = dsim_doc[lo:hi].max() - dsim_doc[lo:hi]
            cols.update({"doc_sim": dsim_doc, "doc_sim_gap": dgap_doc})
        return pairs, cols

    def _type_columns(
        self, doc: Document, cm: np.ndarray, ent: np.ndarray, groups
    ) -> dict[str, np.ndarray]:
        index, typer = self.res.types(self.s.type_path)
        enc = encoder(typer.card["encoder"])
        x = encode_mentions(
            enc, [(doc.text, m.start, m.end) for m in doc.mentions], typer.card.get("window", 150)
        )
        return type_columns(typer.predict(x), cm, ent, index, groups)

    def _team_columns(
        self, doc: Document, cm: np.ndarray, ent: np.ndarray, pv: np.ndarray, groups
    ) -> dict[str, np.ndarray]:
        m = len(ent)
        team = self.res.team_at(self.s.team_path, ent).astype(np.float64)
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
        c = {k: np.zeros(m) for k in COREF_COLUMNS}
        c["coref_rank"][:] = 999
        info_all = getattr(self.tl, "coref", {})
        added = getattr(self.tl, "coref_added", set())
        for k, (mi, e) in enumerate(pairs):
            if mi not in info_all:
                continue
            j, cands_j, rank = info_all[mi]
            c["coref_has"][k] = 1
            c["coref_cand"][k] = e in cands_j
            c["coref_prior"][k] = priors.get((j, e), 0.0)
            c["coref_rank"][k] = rank.get(e, 999)
            c["coref_added"][k] = (mi, e) in added
            c["coref_tokens"][k] = len(mention_tokens(doc.mentions[j].surface))
        if self.s.coref_model_path:
            link_p = getattr(self.tl, "coref_p", {})
            c["coref_p"] = np.array([link_p.get(mi, 0.0) for mi, _ in pairs], dtype=float)
        return c

    def cheap_features(
        self, doc: Document, per_mention, priors
    ) -> tuple[list[tuple[int, int]], np.ndarray]:
        pairs, cols = self.cheap_columns(doc, per_mention, priors)
        if not pairs:
            return [], np.empty((0, len(CHEAP_COLUMNS)))
        return pairs, np.column_stack([cols[f] for f in CHEAP_COLUMNS]).astype(np.float64)

    def features(
        self, doc: Document, per_mention: list[list[int]], priors: dict, sub, local: dict[int, int]
    ) -> tuple[list[tuple[int, int]], np.ndarray]:
        """One row per (mention, candidate); columns follow ``FEATURES``."""
        pairs, cols = self.cheap_columns(doc, per_mention, priors)
        if not pairs:
            return [], np.empty((0, len(BASE_COLUMNS)))
        cm, ent, pv = cols["_cm"], cols["_ent"], cols["_pv"]
        groups = mention_groups(cm)
        m = len(pairs)
        if sub is None:  # graph_mode == "fast"
            coh = candidate_coherence(
                getattr(self.tl, "graph", None) or self.kb.graph,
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
        kge_coh, kge_w, kge_gap = self._kge_columns(cm, ent, pv, groups, len(per_mention))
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
        cols.update(self._appended_columns(doc, pairs, cm, ent, groups))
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
        return pairs, np.column_stack([cols[f] for f in feature_columns(self.s)]).astype(np.float64)

    def _appended_columns(self, doc: Document, pairs, cm, ent, groups) -> dict[str, np.ndarray]:
        """Columns of the groups after the graph ones: stage1 and cbd."""
        cols: dict[str, np.ndarray] = {}
        if self.s.stage1_score:
            cols.update(self._stage1_columns(pairs, groups))
        if self.s.cbd_path:
            surfaces = [m.surface for m in doc.mentions]
            cols.update(cbd_columns(CbdIndex.load(self.s.cbd_path), surfaces, cm, ent, groups))
        return cols

    def _stage1_columns(self, pairs, groups) -> dict[str, np.ndarray]:
        s1map = getattr(self.tl, "s1", None)
        if s1map is None:
            raise ValueError("stage1 columns need the stage-1 scores (Disambiguator._prune)")
        s1 = np.array([s1map[pr] for pr in pairs], dtype=np.float64)
        gap = np.empty(len(s1))
        for lo, hi in groups:
            gap[lo:hi] = s1[lo:hi].max() - s1[lo:hi]
        return {"stage1_score": s1, "stage1_gap": gap}

    def _kge_columns(
        self, cm: np.ndarray, ent: np.ndarray, pv: np.ndarray, groups, n_m: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = len(ent)
        kge_coh = np.zeros(m)
        kge_w = np.zeros(m)
        kge_gap = np.zeros(m)
        if self.s.kge_path and n_m > 1:
            emb = DenseIndex.load(self.s.kge_path).vectors[ent].astype(np.float32)
            cos = emb @ emb.T  # (pairs, pairs)
            w = np.maximum(pv, 1e-3)  # prior-weighted variant: trust likely candidates more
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
        return kge_coh, kge_w, kge_gap

    def _extra_graph_columns(  # noqa: PLR0915
        self, cm: np.ndarray, ent: np.ndarray, pv: np.ndarray, groups, n_m: int
    ) -> dict[str, np.ndarray]:
        """Columns of ``graph_extra`` (see graph/signals.py); computed only for the groups asked for."""
        aux = self.res.graph_aux(self.s.graph_dir, self.kb)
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
                g = getattr(self.tl, "graph", None) or self.kb.graph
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
                tprof = self.res.type_profile(self.s.tcoh_path)
                tc, top = type_coherence(tprof, ent, cm, w, n_m, groups)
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
        groups = mention_groups(cm)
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
            g = graph or getattr(self.tl, "graph", None) or self.kb.graph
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
            team = self.res.team_at(self.s.team_path, ent)
            out[:, 5] = ((team[:, None] == team[top][None, :]) * other).sum(1) / den
        for lo, hi in groups:
            out[lo:hi, 1] = out[lo:hi, 0].max() - out[lo:hi, 0]
            out[lo:hi, 3] = out[lo:hi, 2].max() - out[lo:hi, 2]
        return np.column_stack(
            [s1, gap, p1, out[:, 0], out[:, 1], out[:, 2], out[:, 3], out[:, 4], out[:, 5]]
        )
