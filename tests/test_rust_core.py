"""Equivalence of the optional Rust kernels with the Python implementations (synthetic data)."""

import numpy as np
import pytest

rc = pytest.importorskip("lince_core")

from lince.graph.csr import GraphVersion, bfs_subgraph, build_csr


def _graph(n=300, m=2500, seed=0):
    r = np.random.default_rng(seed)
    src = r.integers(0, n, m)
    src[:200] = 7  # a hub
    return GraphVersion.from_edges(src, r.integers(0, n, m), n)


@pytest.mark.parametrize("cap", [None, 50])
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_bfs_matches_python(cap, depth):
    g = _graph()
    seeds = np.array([3, 7, 3, 11, 250, 299, 5], dtype=np.int64)
    p = bfs_subgraph(g, seeds, depth, cap)
    nodes, level, ls, ld = rc.bfs_subgraph(g.base.indptr, g.base.indices, seeds, depth, cap)
    assert np.array_equal(p.nodes, nodes) and np.array_equal(p.level, level)
    assert (build_csr(ls, ld, len(nodes)) != p.adj).nnz == 0


def test_postings_and():
    ptr = np.array([0, 4, 7, 9], dtype=np.int64)
    lid = np.array([0, 1, 2, 5, 1, 2, 5, 2, 9], dtype=np.int32)
    kind = np.array([0, 1, 0, 0, 0, 0, 1, 0, 0, 0], dtype=np.int8)
    ent = np.array([10, 11, 12, 0, 0, 12, 14, 0, 0, 15], dtype=np.int32)
    got = rc.postings_and(ptr, lid, [0, 1], kind, -1, ent)
    assert got.tolist() == [11, 12]
    assert rc.postings_and(ptr, lid, [0, 1], kind, 0, ent).tolist() == [
        12
    ]  # lids {1,2,5}, kind 0 -> lids 2,5 -> entity 12
    assert rc.postings_and(ptr, lid, [0, -1], kind, -1, ent).tolist() == []


def test_dense_topk():
    r = np.random.default_rng(1)
    v = r.normal(size=(50, 16)).astype(np.float16)
    ids = r.integers(0, 50, 20).astype(np.int64)
    q = r.normal(size=16).astype(np.float32)
    b = r.random(20).astype(np.float32)
    sc = v[ids].astype(np.float32) @ q + b
    o = np.argsort(-sc, kind="stable")[:5]
    gi, gs = rc.dense_topk(v, ids, q, b, 5)
    assert np.array_equal(gi, ids[o]) and np.allclose(gs, sc[o], atol=1e-5)
