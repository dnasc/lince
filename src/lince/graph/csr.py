"""Versioned knowledge-graph adjacency: immutable CSR base + small delta.

``A_effective = A_base - A_del + A_add`` with two invariants kept on write:

* ``A_del`` is a subset of ``A_base`` (tombstones only for edges that exist there);
* ``A_add`` is disjoint from ``A_base``.

So the effective adjacency stays binary, row slices are ``base row - tombstones
+ added``, and the matrix identity holds term by term. A ``GraphVersion`` is
never mutated after it is published: writers derive a new version and swap one
reference, so readers always see a consistent snapshot.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

_EMPTY = np.empty(0, dtype=np.int64)


def _keys(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    return (src.astype(np.int64) << 32) | dst.astype(np.int64)


def build_csr(src: np.ndarray, dst: np.ndarray, n: int) -> sp.csr_matrix:
    """Binary CSR with sorted, de-duplicated column indices per row."""
    if len(src):
        k = np.unique(_keys(src, dst))
        src, dst = (k >> 32).astype(np.int32), (k & 0xFFFFFFFF).astype(np.int32)
    data = np.ones(len(src), dtype=np.float32)
    a = sp.csr_matrix((data, (src, dst)), shape=(n, n))
    a.sum_duplicates()
    a.sort_indices()
    return a


@dataclass(frozen=True)
class GraphVersion:
    base: sp.csr_matrix
    n: int
    version: int = 0
    add: Mapping[int, np.ndarray] = field(default_factory=lambda: MappingProxyType({}))
    deleted: frozenset[int] = frozenset()  # keys (src << 32 | dst) of tombstoned base edges
    n_add: int = 0

    # ----- construction ---------------------------------------------------------------------
    @classmethod
    def from_edges(cls, src: np.ndarray, dst: np.ndarray, n: int, version: int = 0) -> GraphVersion:
        return cls(build_csr(np.asarray(src), np.asarray(dst), n), n, version)

    # ----- reads ----------------------------------------------------------------------------
    def in_base(self, u: int, v: int) -> bool:
        if u >= self.base.shape[0] or v >= self.base.shape[1]:
            return False
        lo, hi = self.base.indptr[u], self.base.indptr[u + 1]
        row = self.base.indices[lo:hi]
        i = np.searchsorted(row, v)
        return bool(i < len(row) and row[i] == v)

    def has_edge(self, u: int, v: int) -> bool:
        if self.in_base(u, v):
            return ((u << 32) | v) not in self.deleted
        arr = self.add.get(u)
        return arr is not None and bool(np.isin(v, arr))

    def out_edges(self, frontier: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """All effective edges leaving ``frontier`` as (src, dst) arrays."""
        frontier = np.asarray(frontier, dtype=np.int64)
        nb = self.base.shape[0]
        in_b = frontier[frontier < nb]
        indptr, indices = self.base.indptr, self.base.indices
        starts, ends = indptr[in_b], indptr[in_b + 1]
        counts = ends - starts
        total = int(counts.sum())
        if total:
            src = np.repeat(in_b, counts)
            # gather row slices without a Python loop
            offs = np.repeat(starts - np.cumsum(np.r_[0, counts[:-1]]), counts)
            dst = indices[np.arange(total) + offs].astype(np.int64)
        else:
            src, dst = _EMPTY, _EMPTY
        if self.deleted and total:
            dead = self._dead_sorted()
            k = _keys(src, dst)
            i = np.searchsorted(dead, k)
            i[i == len(dead)] = 0
            keep = dead[i] != k
            src, dst = src[keep], dst[keep]
        if self.add:
            extra_s, extra_d = [], []
            for u in frontier.tolist():
                arr = self.add.get(u)
                if arr is not None and len(arr):
                    extra_s.append(np.full(len(arr), u, dtype=np.int64))
                    extra_d.append(arr.astype(np.int64))
            if extra_s:
                src = np.concatenate([src, *extra_s])
                dst = np.concatenate([dst, *extra_d])
        # canonical (src, dst) order, so a version and its compaction agree exactly
        o = np.lexsort((dst, src))
        return src[o], dst[o]

    def n_edges(self) -> int:
        return int(self.base.nnz) - len(self.deleted) + self.n_add

    def matvec_operator(self) -> LinearOperator:
        """``x -> A_eff @ x`` as base - del + add, never materialising A_eff."""
        n = self.n
        a_del = self._delta_matrix(self._del_pairs())
        a_add = self._delta_matrix(self._add_pairs())
        base = self._padded_base()

        def mv(x: np.ndarray) -> np.ndarray:
            return base @ x - a_del @ x + a_add @ x

        def rmv(x: np.ndarray) -> np.ndarray:
            return base.T @ x - a_del.T @ x + a_add.T @ x

        return LinearOperator((n, n), matvec=mv, rmatvec=rmv, dtype=np.float64)

    def to_csr(self) -> sp.csr_matrix:
        """Materialise A_eff (used by compaction and by tests)."""
        bs, bd = self._padded_base().nonzero()
        k = _keys(bs, bd)
        if self.deleted:
            k = k[~np.isin(k, np.fromiter(self.deleted, dtype=np.int64))]
        s2, d2 = self._add_pairs()
        k = np.concatenate([k, _keys(s2, d2)])
        return build_csr((k >> 32).astype(np.int32), (k & 0xFFFFFFFF).astype(np.int32), self.n)

    # ----- writes (return a new version) ----------------------------------------------------
    def apply(
        self,
        add: Iterable[tuple[int, int]] = (),
        remove: Iterable[tuple[int, int]] = (),
        n: int | None = None,
    ) -> GraphVersion:
        """New version with edges added/removed. ``n`` grows the id space (append-only ids)."""
        new_add = {u: set(arr.tolist()) for u, arr in self.add.items()}
        deleted = set(self.deleted)
        for u, v in remove:
            key = (u << 32) | v
            if u in new_add and v in new_add[u]:
                new_add[u].discard(v)  # undo an addition
            elif self.in_base(u, v):
                deleted.add(key)  # tombstone a base edge
        for u, v in add:
            key = (u << 32) | v
            if key in deleted:
                deleted.discard(key)  # resurrect a base edge
            elif not self.in_base(u, v):
                new_add.setdefault(u, set()).add(v)
        frozen = {u: np.array(sorted(s), dtype=np.int64) for u, s in new_add.items() if s}
        return GraphVersion(
            base=self.base,
            n=max(n or self.n, self.n),
            version=self.version + 1,
            add=MappingProxyType(frozen),
            deleted=frozenset(deleted),
            n_add=sum(len(a) for a in frozen.values()),
        )

    def csr_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """``(indptr, indices)`` int32 of A_eff, patching only the rows the delta touches."""
        base = self.base
        nb = len(base.indptr) - 1
        if not self.add and not self.deleted and nb == self.n:
            return base.indptr.astype(np.int32, copy=False), base.indices.astype(
                np.int32, copy=False
            )
        dead: dict[int, set[int]] = {}
        for k in self.deleted:
            dead.setdefault(k >> 32, set()).add(k & 0xFFFFFFFF)
        rows = sorted(set(dead) | set(self.add))
        indptr = np.empty(self.n + 1, dtype=np.int64)
        indptr[: nb + 1] = base.indptr
        indptr[nb + 1 :] = base.indptr[-1]
        pieces, prev = [], 0  # base rows [prev, r) are copied whole
        sizes = np.diff(indptr)
        for r in (r for r in rows if r < nb):
            pieces.append(base.indices[base.indptr[prev] : base.indptr[r]])
            row = base.indices[base.indptr[r] : base.indptr[r + 1]]
            if r in dead:
                row = row[~np.isin(row, np.fromiter(dead[r], dtype=row.dtype))]
            if r in self.add:
                row = np.union1d(row, self.add[r].astype(row.dtype))
            pieces.append(row)
            sizes[r] = len(row)
            prev = r + 1
        pieces.append(base.indices[base.indptr[prev] : base.indptr[nb]])
        for r in (r for r in rows if r >= nb):  # new entities, ascending
            new_row = self.add[r].astype(base.indices.dtype)
            pieces.append(new_row)
            sizes[r] = len(new_row)
        np.cumsum(sizes, out=indptr[1:])
        return indptr.astype(np.int32), np.concatenate(pieces).astype(np.int32)

    def compact(self) -> GraphVersion:
        """Fold the delta into a fresh base. Same version number: same logical graph."""
        return GraphVersion(self.to_csr(), self.n, self.version)

    def delta_ratio(self) -> float:
        return (len(self.deleted) + self.n_add) / max(1, self.base.nnz)

    # ----- helpers --------------------------------------------------------------------------
    def _dead_sorted(self) -> np.ndarray:
        """Tombstone keys as a sorted array, built once per (immutable) version."""
        cached = self.__dict__.get("_dead_cache")
        if cached is None:
            cached = np.sort(np.fromiter(self.deleted, dtype=np.int64, count=len(self.deleted)))
            object.__setattr__(self, "_dead_cache", cached)
        return cached

    def _padded_base(self) -> sp.csr_matrix:
        if self.base.shape[0] == self.n:
            return self.base
        b = self.base.tocoo()
        return sp.csr_matrix((b.data, (b.row, b.col)), shape=(self.n, self.n))

    def _del_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.deleted:
            return _EMPTY, _EMPTY
        k = np.fromiter(self.deleted, dtype=np.int64)
        return k >> 32, k & 0xFFFFFFFF

    def _add_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.add:
            return _EMPTY, _EMPTY
        s = np.concatenate([np.full(len(a), u, dtype=np.int64) for u, a in self.add.items()])
        d = np.concatenate(list(self.add.values()))
        return s, d

    def _delta_matrix(self, pairs: tuple[np.ndarray, np.ndarray]) -> sp.csr_matrix:
        s, d = pairs
        return sp.csr_matrix((np.ones(len(s)), (s, d)), shape=(self.n, self.n))


# ----- per-document subgraph and ranking --------------------------------------------------------


@dataclass(frozen=True)
class Subgraph:
    nodes: np.ndarray  # global ids; candidates first, in insertion order
    level: np.ndarray  # BFS distance from the nearest candidate
    adj: sp.csr_matrix  # local binary adjacency


def bfs_subgraph(
    g: GraphVersion, seeds: np.ndarray, max_depth: int, max_out_degree: int | None = None
) -> Subgraph:
    """``graph/BreadthFirstSearch.run`` as level-synchronous frontier expansion.

    Java expands every node with ``level < maxDepth`` and adds each out-edge
    (de-duplicated by JUNG). Java re-queues already seen nodes; a visited set
    gives the same edge set with one lookup per node instead of one per visit.

    ``max_out_degree`` (off by default, i.e. Java behaviour) skips expanding hub
    nodes whose out-degree exceeds the cap.
    """
    seeds = np.asarray(seeds, dtype=np.int64)
    _, first = np.unique(seeds, return_index=True)
    frontier = seeds[np.sort(first)]  # de-duplicated, insertion order kept
    parts, levels = [frontier], [np.zeros(len(frontier), dtype=np.int8)]
    seen = np.sort(frontier)
    srcs, dsts = [], []
    for depth in range(max_depth):
        if not len(frontier):
            break
        s, d = g.out_edges(frontier)
        if max_out_degree is not None and len(s):
            u, c = np.unique(s, return_counts=True)
            hubs = u[c > max_out_degree]
            if len(hubs):
                keep = ~np.isin(s, hubs)
                s, d = s[keep], d[keep]
        srcs.append(s)
        dsts.append(d)
        # new nodes in order of first appearance in d (same order as the sequential scan)
        uniq, first = np.unique(d, return_index=True)
        new = ~np.isin(uniq, seen, assume_unique=True)
        frontier = uniq[new][np.argsort(first[new], kind="stable")]
        parts.append(frontier)
        levels.append(np.full(len(frontier), depth + 1, dtype=np.int8))
        seen = np.union1d(seen, frontier)
    nodes = np.concatenate(parts)
    lv = np.concatenate(levels)
    if srcs:
        s = np.concatenate(srcs)
        d = np.concatenate(dsts)
    else:
        s = d = _EMPTY
    by_id = np.argsort(nodes, kind="stable")
    sorted_nodes = nodes[by_id]
    ls = by_id[np.searchsorted(sorted_nodes, s)].astype(np.int32)
    ld = by_id[np.searchsorted(sorted_nodes, d)].astype(np.int32)
    adj = build_csr(ls, ld, len(nodes))
    return Subgraph(nodes, lv, adj)


def hits(
    adj: sp.csr_matrix,
    iterations: int = 20,
    w_auth: np.ndarray | None = None,
    w_hub: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``graph/HITS.runHits``: simultaneous update, L1 normalisation.

    a' = w_auth * (A^T h);  h' = w_hub * (A a);  a, h /= sum.
    ``w_*`` are Java's ``*WeightForCalculation`` (1 unless a prior is set).
    DEPARTURE: Java divides by a zero sum and fills the graph with NaN when it
    has no edges; here the scores stay 0 and the candidate order decides.
    """
    n = adj.shape[0]
    a = np.ones(n)
    h = np.ones(n)
    wa = np.ones(n) if w_auth is None else w_auth
    wh = np.ones(n) if w_hub is None else w_hub
    at = adj.T.tocsr()
    for _ in range(iterations):
        a_new = wa * (at @ h)
        h_new = wh * (adj @ a)
        sa, sh = a_new.sum(), h_new.sum()
        a = a_new / sa if sa else a_new
        h = h_new / sh if sh else h_new
    return a, h


def pagerank(
    adj: sp.csr_matrix, max_iterations: int = 50, threshold: float = 0.1, damping: float = 0.85
) -> np.ndarray:
    """``graph/PageRank.runPr`` (AGDISTIS calls it with 50 iterations, threshold 0.1)."""
    n = adj.shape[0]
    if n == 0:
        return np.empty(0)
    outdeg = np.asarray(adj.sum(axis=1)).ravel()
    dangling = outdeg == 0
    inv = np.divide(1.0, outdeg, out=np.zeros(n), where=~dangling)
    at = adj.T.tocsr()
    pr = np.full(n, 1.0 / n)
    for _ in range(max_iterations):
        walker = pr[dangling].sum() / n
        new = damping * (at @ (pr * inv) + walker) + (1 - damping) / n
        distance = np.abs(pr - new).sum()
        pr = new / new.sum()
        if distance <= threshold:
            break
    return pr


def global_pagerank(
    g: GraphVersion,
    damping: float = 0.85,
    tol: float = 1e-8,
    max_iterations: int = 100,
    start: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """PageRank over the whole effective graph via base - del + add mat-vecs.

    ``start`` warm-starts from a previous version's vector (pad new ids with the mean).
    Returns (scores, iterations).
    """
    n = g.n
    op = g.matvec_operator()
    outdeg = op.matvec(np.ones(n))
    dangling = outdeg == 0
    inv = np.divide(1.0, outdeg, out=np.zeros(n), where=~dangling)
    pr = np.full(n, 1.0 / n) if start is None else start / start.sum()
    for it in range(1, max_iterations + 1):
        new = damping * (op.rmatvec(pr * inv) + pr[dangling].sum() / n) + (1 - damping) / n
        new /= new.sum()
        if np.abs(new - pr).sum() < tol:
            return new, it
        pr = new
    return pr, max_iterations


def coherence(
    adj: sp.csr_matrix, cand_local: np.ndarray, cand_mention: np.ndarray, n_mentions: int
) -> np.ndarray:
    """For each candidate, how many *other* mentions have a candidate within 2 hops.

    ``R = U + U^2`` with ``U = A + A^T`` (undirected), restricted to candidate
    rows/columns, times the candidate x mention incidence matrix. Rewards the
    joint coherence AGDISTIS aims for, instead of HITS authority, which tracks
    in-degree inside the subgraph and so favours hubs.
    """
    if len(cand_local) == 0:
        return np.empty(0)
    u = ((adj + adj.T) > 0).astype(np.float32).tocsr()
    uc = u[cand_local]  # candidates x nodes
    r = (uc[:, cand_local] + uc @ u[:, cand_local]) > 0  # 1 or 2 hops between candidates
    inc = sp.csr_matrix(
        (np.ones(len(cand_mention)), (np.arange(len(cand_mention)), cand_mention)),
        shape=(len(cand_mention), n_mentions),
    )
    hit = (r.astype(np.float32) @ inc) > 0  # candidate reaches mention
    hit = hit.toarray()
    hit[np.arange(len(cand_mention)), cand_mention] = False  # not its own mention
    return hit.sum(axis=1).astype(np.float64)
