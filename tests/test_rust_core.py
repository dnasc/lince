"""Equivalence of the optional Rust kernels with the Python implementations (synthetic data)."""

import numpy as np
import pytest

from lince.index import dense
from lince.index.dense import dense_dot, lane_dot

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


@pytest.mark.parametrize("d", [256, 13, 261, 5])
@pytest.mark.parametrize("per_row", [False, True])
def test_dense_dot_is_lane_dot_bit_for_bit(d, per_row):
    """The Rust kernel against the numpy reference, the remainder path included (#303)."""
    r = np.random.default_rng(d)
    v = r.normal(size=(300, d)).astype(np.float16)
    ids = r.integers(0, 300, 2003).astype(np.int32)
    q = r.normal(size=(len(ids), d) if per_row else d).astype(np.float32)
    got = dense_dot(v, ids, q)
    assert got.dtype == np.float32
    assert np.array_equal(got.view(np.int32), lane_dot(v[ids], q).view(np.int32))
    assert dense_dot(v, ids[:0], q[:0] if per_row else q).shape == (0,)


def test_dense_dot_falls_back_to_lane_dot(monkeypatch):
    r = np.random.default_rng(3)
    v = r.normal(size=(30, 13)).astype(np.float16)
    ids, q = np.arange(30), r.normal(size=13).astype(np.float32)
    monkeypatch.setattr(dense, "_RUST", None)
    assert np.array_equal(dense_dot(v, ids, q), lane_dot(v, q))
    monkeypatch.undo()
    assert np.array_equal(dense_dot(v.astype(np.float32), ids, q), lane_dot(v, q))


@pytest.mark.parametrize(("blocked", "no_rust"), [(True, None), (False, "1")])
def test_dense_runs_without_the_extension(monkeypatch, blocked, no_rust):
    """A fresh copy of the module, so the imported one and its caches stay as they are."""
    import importlib.util
    import sys

    if blocked:
        monkeypatch.setitem(sys.modules, "lince_core", None)
    if no_rust:
        monkeypatch.setenv("LINCE_NO_RUST", no_rust)
    spec = importlib.util.find_spec("lince.index.dense")
    assert spec is not None and spec.loader is not None
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    assert fresh._RUST is None


def test_dense_dot_checks_shapes():
    v = np.zeros((4, 8), dtype=np.float16)
    with pytest.raises(ValueError, match="shape"):
        rc.dense_dot(v, np.arange(3), np.zeros((2, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="range"):
        rc.dense_dot(v, np.array([4]), np.zeros((1, 8), dtype=np.float32))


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
