"""Mapped workers share the delta-folded engine arrays and the refreshed artefact files (#127)."""

import os
import subprocess
import sys

import numpy as np
import pytest

from lince.artefacts import patches
from lince.artefacts.patches import PatchedRows, mapped_file
from lince.engines import folded
from lince.index import dense
from lince.index.dense import DenseIndex
from tests.test_rust_engine import REFRESH_WRITER, _same_as_python

pytest.importorskip("lince_core")


def _worker(proj, mmap):
    from lince.engines.annotate import make_rust_engine
    from lince.engines.rust import VersionedEngine

    kb = proj.kb(read_only=True, mmap=mmap)
    dis = proj.disambiguator(kb, "fast")
    dis.warm()
    ve = VersionedEngine(kb, lambda: make_rust_engine(proj, kb, proj.settings("fast"), None))
    ve.get()
    kb.follow()
    return kb, dis, ve


@pytest.fixture
def toy(tmp_path, monkeypatch):
    from tests.test_annotate import toy_project
    from tests.test_incremental_refresh import DELTA

    monkeypatch.setattr(dense, "_MMAP_DEFAULT", True)
    proj = toy_project(tmp_path / "toy", no_dense=True)
    (tmp_path / "delta.nt").write_text(DELTA, encoding="utf-8")

    def write_delta():
        subprocess.run(  # noqa: S603
            [sys.executable, "-c", REFRESH_WRITER, str(proj.root), str(tmp_path / "delta.nt")],
            check=True,
            timeout=120,
        )

    return proj, write_delta


def test_mapped_workers_share_the_folded_arrays_and_match_python(toy):
    proj, write_delta = toy
    workers = [_worker(proj, mmap=True) for _ in range(2)]
    write_delta()
    engines = [ve.get() for _, _, ve in workers]
    for (kb, dis, _), eng in zip(workers, engines, strict=True):
        assert kb.version == 1
        _same_as_python(eng, dis)
    kge = DenseIndex.load(proj.path("kge"))
    assert mapped_file(kge.vectors) is not None and mapped_file(kge.has) is not None
    folded_root = workers[0][0].delta_dir / "folded"
    assert len(list(folded_root.glob("index-*"))) == 1
    assert len(list(folded_root.glob("csr-*"))) == 1
    a, b = (folded.merged_index(kb, kb.index) for kb, _, _ in workers)
    for name in ("key_hash", "tok_lid", "l_entity"):
        assert mapped_file(getattr(a, name)) == mapped_file(getattr(b, name))
        assert str(folded_root.resolve()) in os.path.realpath(mapped_file(getattr(a, name)) or "")
        assert np.array_equal(getattr(a, name), getattr(workers[0][0].index.merged(), name))
    kb = workers[0][0]
    indptr, indices = folded.csr_arrays(kb, kb.graph)
    want = kb.graph.csr_arrays()
    assert mapped_file(indices) is not None
    assert np.array_equal(indptr, want[0]) and np.array_equal(indices, want[1])
    for kb, _, _ in workers:
        kb.close()


def test_ram_workers_fold_in_process(toy):
    proj, write_delta = toy
    dense.set_mmap(False)
    kb, dis, ve = _worker(proj, mmap=False)
    write_delta()
    _same_as_python(ve.get(), dis)
    assert not (kb.delta_dir / "folded").exists()
    assert mapped_file(kb.graph.csr_arrays()[1]) is None
    kb.close()


def test_a_file_without_the_record_rows_keeps_the_overlay(tmp_path, monkeypatch):
    d = tmp_path / "kge"
    d.mkdir()
    np.save(d / "vectors.npy", np.zeros((3, 2), dtype=np.float16))
    np.save(d / "has.npy", np.zeros(3, dtype=bool))
    (d / "card.json").write_text('{"model": "hash:2"}')
    monkeypatch.setattr(dense, "_MMAP_DEFAULT", True)
    DenseIndex.load(d)
    rows = patches.pack_rows(np.array([1]), np.ones((1, 2)), np.array([True]))
    patches.apply_patch(None, {"n": 2, "rows": {str(d): rows}})
    assert isinstance(DenseIndex.load(d).vectors, PatchedRows)
    patches.write_array(d / "vectors.npy", np.array([1]), np.ones((1, 2), np.float16), 3)
    patches.write_array(d / "has.npy", np.array([1]), np.array([True]), 3)
    patches.apply_patch(None, {"n": 2, "rows": {str(d): rows}})
    got = DenseIndex.load(d)
    assert mapped_file(got.vectors) is not None
    assert got.vectors[1].tolist() == [1.0, 1.0] and bool(got.has[1])


def test_fingerprint_lets_a_follower_release_the_file(toy):
    proj, _ = toy
    kb = proj.kb(read_only=True)
    kb.follow()
    assert kb.fingerprint()["version"] == 0
    assert kb._con is None
    kb.close()
