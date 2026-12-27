"""Extra graph signals for the ranker (off by default, ``Settings.graph_extra``).

* ``pr``  : global PageRank of the candidate (offline, ``scripts/build_graph_aux.py``).
* ``mw``  : Milne-Witten relatedness (in-link overlap) with the other mentions' candidates.
* ``ppr`` : personalised PageRank / random walk with restart from the other mentions' candidates
            on the local neighbourhood graph (candidates + their non-hub neighbours).

Static artefacts (PageRank, reverse CSR) live in ``data/kb/graph``; they describe the CSR base,
so graph deltas are not reflected in them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from lince.graph.csr import GraphVersion
from lince.graph.fastcoh import _degrees, _edges

PR_FEATURES = ("log_pagerank", "pagerank_rank")
MW_FEATURES = ("mw_coh", "mw_coh_w", "mw_gap")
PPR_FEATURES = ("ppr", "ppr_gap")
TC_FEATURES = ("type_coh", "type_coh_gap", "type_coh_top")
GROUPS = {"pr": PR_FEATURES, "mw": MW_FEATURES, "ppr": PPR_FEATURES, "tc": TC_FEATURES}


def graph_fingerprint(kb_fingerprint: dict) -> dict:
    # PageRank and reverse CSR depend on the graph, independently of the mention prior.
    return {key: value for key, value in kb_fingerprint.items() if key != "pem"}


@dataclass
class GraphAux:
    pagerank: np.ndarray
    rev_indptr: np.ndarray
    rev_indices: np.ndarray
    hub_cache: dict

    @property
    def n(self) -> int:
        return len(self.rev_indptr) - 1

    @classmethod
    def load(cls, path: str, kb_fingerprint: dict | None = None) -> GraphAux:
        p = Path(path)
        if kb_fingerprint is not None:
            card = json.loads((p / "card.json").read_text())
            stored = card.get("kb_fingerprint")
            if not isinstance(stored, dict) or graph_fingerprint(stored) != graph_fingerprint(
                kb_fingerprint
            ):
                raise ValueError(f"{p} was built for another KB; rerun scripts/build_graph_aux.py")
        return cls(
            np.load(p / "pagerank.npy"),
            np.load(p / "rev_indptr.npy", mmap_mode="r"),
            np.load(p / "rev_indices.npy", mmap_mode="r"),
            {},
        )

    def in_deg(self, nodes: np.ndarray) -> np.ndarray:
        return (self.rev_indptr[nodes + 1] - self.rev_indptr[nodes]).astype(np.int64)

    def in_list(self, v: int) -> np.ndarray:
        return self.rev_indices[self.rev_indptr[v] : self.rev_indptr[v + 1]]

    def in_edges(self, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(node repeated, in-neighbour) pairs for every node in ``nodes``."""
        st, cnt = self.rev_indptr[nodes], self.rev_indptr[nodes + 1] - self.rev_indptr[nodes]
        tot = int(cnt.sum())
        if not tot:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        offs = np.repeat(st - np.cumsum(np.r_[0, cnt[:-1]]), cnt)
        return np.repeat(nodes, cnt), np.asarray(
            self.rev_indices[np.arange(tot) + offs], dtype=np.int64
        )


def pagerank_global(
    a: sp.csr_matrix, damping: float = 0.85, tol: float = 1e-9, max_iter: int = 200
):
    """PageRank of the directed graph ``a`` (a[u, v] = edge u -> v); returns (scores, iterations)."""
    n = a.shape[0]
    out = np.asarray(a.sum(axis=1)).ravel().astype(np.float64)
    inv = np.divide(1.0, out, out=np.zeros(n), where=out > 0)
    at = a.T.tocsr().astype(np.float64)  # rows: targets
    dangling = out == 0
    x = np.full(n, 1.0 / n)
    for it in range(1, max_iter + 1):  # noqa: B007 (returned as the iteration count)
        y = damping * (at @ (x * inv))
        y += (damping * x[dangling].sum() + (1.0 - damping)) / n
        err = np.abs(y - x).sum()
        x = y
        if err < tol:
            break
    return (x / x.sum()).astype(np.float32), it


def mw_from_counts(inter: np.ndarray, da: np.ndarray, db: np.ndarray, n: int) -> np.ndarray:
    """Milne-Witten: 1 - (log max(|A|,|B|) - log|A n B|) / (log N - log min(|A|,|B|)), clipped to [0, 1]."""
    big, small = np.maximum(da, db).astype(np.float64), np.minimum(da, db).astype(np.float64)
    ok = (inter > 0) & (small > 0)
    num = np.log(np.where(ok, big, 1.0)) - np.log(np.where(ok, inter, 1.0))
    den = np.log(max(n, 2)) - np.log(np.where(ok, small, 1.0))
    rel = 1.0 - num / np.maximum(den, 1e-9)
    return np.where(ok, np.clip(rel, 0.0, 1.0), 0.0)


def mw_relatedness(
    aux: GraphAux, rows: np.ndarray, cols: np.ndarray, hub_cap: int = 20_000
) -> np.ndarray:
    """Dense (len(rows), len(cols)) Milne-Witten relatedness through in-links; identical entities get 1.

    In-lists up to ``hub_cap`` go through one sparse product; pairs involving a larger list are
    intersected exactly with a binary search of the shorter list in the longer one (cached)."""
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    ents, inv = np.unique(np.concatenate([rows, cols]), return_inverse=True)
    ri, ci = inv[: len(rows)], inv[len(rows) :]
    deg = aux.in_deg(ents)
    k = len(ents)
    inter = np.zeros((k, k))
    small = np.flatnonzero((deg > 0) & (deg <= hub_cap))
    if len(small):
        owner, src = aux.in_edges(ents[small])
        uniq, col = np.unique(src, return_inverse=True)
        row = np.searchsorted(ents[small], owner)
        m = sp.csr_matrix(
            (np.ones(len(row), np.float32), (row, col)), shape=(len(small), len(uniq))
        )
        inter[np.ix_(small, small)] = (m @ m.T).toarray()
    for h in np.flatnonzero(deg > hub_cap):
        hl = aux.in_list(int(ents[h]))
        for o in np.flatnonzero(deg > 0):
            a, b = (
                (int(ents[h]), int(ents[o])) if ents[h] <= ents[o] else (int(ents[o]), int(ents[h]))
            )
            if o == h:
                v = deg[h]
            else:
                v = aux.hub_cache.get((a, b))
                if v is None:
                    ol = aux.in_list(int(ents[o]))
                    s, big = (ol, hl) if len(ol) <= len(hl) else (hl, ol)
                    pos = np.searchsorted(big, s)
                    pos[pos == len(big)] = 0
                    v = int((big[pos] == s).sum())
                    aux.hub_cache[(a, b)] = v
            inter[h, o] = inter[o, h] = v
    rel = mw_from_counts(inter, deg[:, None], deg[None, :], aux.n)
    same = ents[:, None] == ents[None, :]
    rel[same & (deg[:, None] > 0)] = 1.0
    return rel[np.ix_(ri, ci)]


def ppr_mass(
    g: GraphVersion,
    aux: GraphAux,
    cands: np.ndarray,
    restart: np.ndarray,
    max_out_degree: int | None = 200,
    iters: int = 8,
    alpha: float = 0.85,
) -> np.ndarray:
    """Personalised PageRank mass on every candidate for each restart column.

    ``cands`` are unique sorted entity ids, ``restart`` is (len(cands), n_columns) with columns summing
    to 1. The walk runs on the undirected graph induced by the candidates and their neighbours
    (neighbours of nodes whose out- or in-degree exceeds ``max_out_degree`` are not expanded):
    x <- (1 - alpha) * restart + alpha * P^T x. Returns (len(cands), n_columns)."""
    cands = np.asarray(cands, dtype=np.int64)
    cap = max_out_degree
    out_ok = cands if cap is None else cands[_degrees(g, cands) <= cap]
    in_ok = cands if cap is None else cands[aux.in_deg(cands) <= cap]
    _, d1 = _edges(g, out_ok)
    _, d2 = aux.in_edges(in_ok)
    nodes = np.unique(np.concatenate([cands, d1, d2]))
    # edges among the neighbourhood: out-edges of its non-hub nodes
    ok = nodes if cap is None else nodes[_degrees(g, nodes) <= cap]
    s, d = _edges(g, ok)
    pos = np.searchsorted(nodes, d)
    pos[pos == len(nodes)] = 0
    keep = nodes[pos] == d
    u, v = np.searchsorted(nodes, s[keep]), pos[keep]
    n = len(nodes)
    a = sp.csr_matrix((np.ones(len(u), np.float32), (u, v)), shape=(n, n))
    a = ((a + a.T) > 0).astype(np.float64).tocsr()
    deg = np.asarray(a.sum(axis=1)).ravel()
    pt = (sp.diags(1.0 / np.maximum(deg, 1)) @ a).T.tocsr()
    r = np.zeros((n, restart.shape[1]))
    ci = np.searchsorted(nodes, cands)
    r[ci] = restart
    x = r.copy()
    for _ in range(iters):
        x = (1.0 - alpha) * r + alpha * (pt @ x)
    return x[ci]


class TypeProfile:
    """Class-node coherence: entity -> idf-weighted class vector (``data/kb/types``) and document profiles."""

    def __init__(self, indptr: np.ndarray, indices: np.ndarray, k: int):
        self.indptr, self.indices, self.k = indptr, indices, k
        n_t = np.bincount(indices, minlength=k).astype(np.float64)
        n_typed = max(int((np.diff(indptr) > 0).sum()), 2)
        self.idf = np.log(n_typed / np.maximum(n_t, 1.0))

    @classmethod
    def load(cls, path: str) -> TypeProfile:
        from lince.artefacts.types import TypeIndex

        t = TypeIndex.load(path)
        return cls(t.indptr, t.indices, t.k)

    def vectors(self, ents: np.ndarray) -> np.ndarray:
        """(len(ents), K) idf-weighted multi-hot."""
        ents = np.asarray(ents, dtype=np.int64)
        st, cnt = self.indptr[ents], self.indptr[ents + 1] - self.indptr[ents]
        out = np.zeros((len(ents), self.k))
        tot = int(cnt.sum())
        if tot:
            offs = np.repeat(st - np.cumsum(np.r_[0, cnt[:-1]]), cnt)
            cls_ = self.indices[np.arange(tot) + offs]
            out[np.repeat(np.arange(len(ents)), cnt), cls_] = self.idf[cls_]
        return out


def type_coherence(
    tp: TypeProfile, ent: np.ndarray, cm: np.ndarray, w: np.ndarray, n_m: int, groups
) -> tuple[np.ndarray, np.ndarray]:
    """(type_coh, type_coh_top) per pair: cosine between the candidate's idf-weighted class vector and the
    profile of the OTHER mentions. Profile of mention j = its candidates' vectors weighted by their share of
    the mention's weight ``w``, then scaled by the mention's confidence (largest share); ``_top`` uses only
    each other mention's highest-weight candidate. Own mention is always excluded."""
    u, inv = np.unique(ent, return_inverse=True)
    sv = tp.vectors(u)[inv]  # (pairs, K)
    prof = np.zeros((n_m, tp.k))
    top = np.zeros((n_m, tp.k))
    for lo, hi in groups:
        p = w[lo:hi] / w[lo:hi].sum()
        prof[cm[lo]] = p.max() * (p @ sv[lo:hi])
        top[cm[lo]] = sv[lo + int(np.argmax(w[lo:hi]))]

    def cos(profile: np.ndarray) -> np.ndarray:
        others = profile.sum(0)[None, :] - profile[cm]  # (pairs, K), own mention removed
        num = (sv * others).sum(1)
        return num / np.maximum(np.linalg.norm(sv, axis=1) * np.linalg.norm(others, axis=1), 1e-12)

    return cos(prof), cos(top)
