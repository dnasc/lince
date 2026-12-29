"""Equivalence of the optional Rust kernels with the Python implementations (synthetic data)."""

import numpy as np
import pytest

from lince.index.dense import lane_dot

rc = pytest.importorskip("lince_core")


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


@pytest.mark.parametrize("d", [16, 13])
def test_lane_dot_sums_like_dense_topk(d):
    """Bit for bit, the 13 columns taking the remainder path (#301)."""
    r = np.random.default_rng(2)
    v = r.normal(size=(40, d)).astype(np.float16)
    q = r.normal(size=d).astype(np.float32)
    gi, gs = rc.dense_topk(v, np.arange(40, dtype=np.int64), q, None, 40)
    assert np.array_equal(lane_dot(v[gi], q), gs)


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
