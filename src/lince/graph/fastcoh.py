"""Candidate coherence straight from the global CSR, without building the BFS subgraph.

Exactly equals ``coherence(sub.adj, ...)`` on ``bfs_subgraph(g, cands, 2, max_out_degree)``.

Edges of the depth-2 BFS subgraph with seeds C (candidates):
  * u -> v for every u in C that is not a hub (out-degree <= cap), any v;
  * w -> v for every w in L1 that is not a hub, where L1 = non-candidate out-neighbours of
    non-hub candidates (level 1; level-2 nodes are never expanded, candidates only once).
A path c - x - c' over the undirected local graph therefore needs x in C or x in L1 (an edge
at a level-2 node x would need x expanded). So with M[c, x] = undirected local edge for
x in C u L1:   R = (M[:, C] + M M^T) > 0, exactly what ``coherence`` computes (diagonal included).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from lince.graph.csr import GraphVersion


def _plain(g: GraphVersion) -> bool:
    return not g.add and not g.deleted and g.base.shape[0] >= g.n


def _degrees(g: GraphVersion, nodes: np.ndarray) -> np.ndarray:
    if _plain(g):
        return g.base.indptr[nodes + 1] - g.base.indptr[nodes]
    s, _ = g.out_edges(nodes)
    return np.bincount(np.searchsorted(nodes, s), minlength=len(nodes))  # nodes sorted


def _edges(g: GraphVersion, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not _plain(g):
        return g.out_edges(nodes)
    ip, ix = g.base.indptr, g.base.indices
    st, cnt = ip[nodes], ip[nodes + 1] - ip[nodes]
    tot = int(cnt.sum())
    if not tot:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    offs = np.repeat(st - np.cumsum(np.r_[0, cnt[:-1]]), cnt)
    return np.repeat(nodes, cnt), ix[np.arange(tot) + offs].astype(np.int64)


def candidate_relation(g: GraphVersion, cand_ids: np.ndarray, max_out_degree: int | None = None):
    """(unique sorted candidates, inverse index of ``cand_ids``, R) with R[c, c'] > 0 iff c and c'
    are linked by an edge or a shared neighbour in the depth-2 local graph (diagonal included)."""
    cand_ids = np.asarray(cand_ids, dtype=np.int64)
    cands, inv = np.unique(cand_ids, return_inverse=True)  # sorted unique seeds
    nc = len(cands)
    cap = max_out_degree

    def nonhub(nodes):
        return nodes if cap is None else nodes[_degrees(g, nodes) <= cap]

    # level 0: out-edges of non-hub candidates
    s0, d0 = _edges(g, nonhub(cands))
    pos = np.searchsorted(cands, d0)
    pos[pos == nc] = 0
    d_is_c = cands[pos] == d0
    l1 = np.unique(d0[~d_is_c])  # sorted level-1 nodes (non-candidates)
    # level 1: out-edges of non-hub L1 nodes, only those landing on a candidate matter
    s1, d1 = _edges(g, nonhub(l1)) if len(l1) else (np.empty(0, np.int64),) * 2
    if len(d1):
        p1 = np.searchsorted(cands, d1)
        p1[p1 == nc] = 0
        k1 = cands[p1] == d1
        s1, d1 = s1[k1], p1[k1]
    else:
        d1 = d1.astype(np.int64)
    # M: rows = candidates, cols = [candidates | L1]
    i0 = np.searchsorted(cands, s0)  # source candidate row
    rows = [i0[d_is_c], pos[d_is_c], i0[~d_is_c], d1]
    cols = [
        pos[d_is_c],
        i0[d_is_c],
        nc + np.searchsorted(l1, d0[~d_is_c]),
        nc + np.searchsorted(l1, s1),
    ]
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    m = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(nc, nc + len(l1)))
    m.data[:] = 1.0
    r = (m[:, :nc] + m @ m.T) > 0
    return cands, inv, r


def candidate_coherence(
    g: GraphVersion,
    cand_ids: np.ndarray,
    cand_mention: np.ndarray,
    n_mentions: int,
    max_out_degree: int | None = None,
) -> np.ndarray:
    cand_ids = np.asarray(cand_ids, dtype=np.int64)
    cand_mention = np.asarray(cand_mention)
    if len(cand_ids) == 0:
        return np.empty(0)
    _, inv, r = candidate_relation(g, cand_ids, max_out_degree)
    inc = sp.csr_matrix(
        (np.ones(len(cand_mention)), (np.arange(len(cand_mention)), cand_mention)),
        shape=(len(cand_mention), n_mentions),
    )
    ru = r.astype(np.float32).tocsr()[inv]  # expand to input rows
    hit = (ru[:, inv].astype(np.float32) @ inc) > 0
    hit = hit.toarray()
    hit[np.arange(len(cand_mention)), cand_mention] = False
    return hit.sum(axis=1).astype(np.float64)
