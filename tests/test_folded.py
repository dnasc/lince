"""Mapped workers share the delta-folded engine arrays and the refreshed artefact files (#127)."""

import os
import subprocess
import sys
from typing import Any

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
    ve = VersionedEngine(
        kb, lambda pinned: make_rust_engine(proj, pinned, proj.settings("fast"), None)
    )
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


class _Kb:
    """What ``apply_patch`` and ``folded`` read from a KB: its delta directory."""

    def __init__(self, root, version=0):
        self.delta_dir = root / "kb.duckdb.deltas"
        self.delta_dir.mkdir(exist_ok=True)
        self.head(version)
        self._coarse = None

    def head(self, version):
        (self.delta_dir / "HEAD").write_text(str(version))


def _artefact(root):
    d = root / "kge"
    d.mkdir()
    np.save(d / "vectors.npy", np.zeros((3, 2), dtype=np.float16))
    np.save(d / "has.npy", np.zeros(3, dtype=bool))
    (d / "card.json").write_text('{"model": "hash:2"}')
    return d


def _persist_row_1(d):
    patches.write_array(d / "vectors.npy", np.array([1]), np.ones((1, 2), np.float16), 3)
    patches.write_array(d / "has.npy", np.array([1]), np.array([True]), 3)


def _record(d, version):
    rows = patches.pack_rows(np.array([1]), np.ones((1, 2)), np.array([True]))
    return {"n": 2, "kb_version": version, "rows": {str(d): rows}}


def test_a_file_without_the_record_rows_keeps_the_overlay(tmp_path, monkeypatch):
    d = _artefact(tmp_path)
    kb = _Kb(tmp_path, 1)
    monkeypatch.setattr(dense, "_MMAP_DEFAULT", True)
    DenseIndex.load(d)
    patches.apply_patch(kb, _record(d, 1))
    assert isinstance(DenseIndex.load(d).vectors, PatchedRows)
    _persist_row_1(d)
    patches.apply_patch(kb, _record(d, 1))
    got = DenseIndex.load(d)
    assert mapped_file(got.vectors) is not None
    assert got.vectors[1].tolist() == [1.0, 1.0] and bool(got.has[1])


def test_a_lagging_worker_keeps_the_overlay_until_the_head_record(tmp_path, monkeypatch):
    d = _artefact(tmp_path)
    kb = _Kb(tmp_path, 2)  # the files already hold version 2: in-place writes of a later delta
    _persist_row_1(d)
    monkeypatch.setattr(dense, "_MMAP_DEFAULT", True)
    DenseIndex.load(d)
    patches.apply_patch(kb, _record(d, 1))
    assert isinstance(DenseIndex.load(d).vectors, PatchedRows)
    patches.apply_patch(kb, _record(d, 2))
    assert mapped_file(DenseIndex.load(d).vectors) is not None


def test_gnn_remaps_mapped_vectors_and_overlays_otherwise(tmp_path):
    from lince.artefacts.gnn import GnnIndex

    d = _artefact(tmp_path)
    np.savez(d / "tower.npz", w1=np.zeros((1, 1)))
    kb = _Kb(tmp_path, 1)
    gi = GnnIndex.load(str(d))
    try:
        patches.apply_patch(kb, _record(d, 1))
        assert isinstance(gi.vectors, PatchedRows) and isinstance(gi.has, PatchedRows)
        _persist_row_1(d)
        patches.apply_patch(kb, _record(d, 1))
        assert mapped_file(gi.vectors) is not None and bool(gi.has[1])
    finally:
        GnnIndex._cache.pop(str(d), None)


def _save(value):
    def write(path):
        np.save(path / "a.npy", np.asarray(value))

    return write


def _read(path):
    return np.load(path / "a.npy", mmap_mode="r")


def test_a_crashed_writer_leaves_nothing_that_is_read(tmp_path):
    kb = _Kb(tmp_path)
    root = kb.delta_dir / "folded"
    first = folded._shared(kb.delta_dir, "t", {"s": 1}, _save([1, 2]), _read)
    assert first is not None
    target = next(root.glob("t-*"))
    np.save(target / "a.npy", np.asarray([9]))  # files cut short after an OS crash
    (root / ".t-dead.123").mkdir()
    (root / ".t-dead.123" / "a.npy").write_bytes(b"partial")
    got = folded._shared(kb.delta_dir, "t", {"s": 1}, _save([1, 2]), _read)
    assert got is not None and got.tolist() == [1, 2]
    assert not list(root.glob(".t-*"))
    (target / "done").unlink()
    again = folded._shared(kb.delta_dir, "t", {"s": 1}, _save([3]), _read)
    assert again is not None and again.tolist() == [3]


def test_a_failing_write_removes_its_temp_and_falls_back(tmp_path, caplog):
    kb = _Kb(tmp_path)

    def write(path):
        np.save(path / "a.npy", np.zeros(4))
        raise ValueError("bad fold")

    folded._warned.discard("t")
    with caplog.at_level("WARNING"):
        assert folded._shared(kb.delta_dir, "t", {"s": 2}, write, _read) is None
        assert folded._shared(kb.delta_dir, "t", {"s": 2}, write, _read) is None
    assert not list((kb.delta_dir / "folded").glob(".t-*"))
    assert sum("not shared" in r.message for r in caplog.records) == 1


def test_a_read_only_delta_directory_folds_in_process(tmp_path, caplog):
    kb = _Kb(tmp_path)
    kb.delta_dir.chmod(0o500)
    folded._warned.discard("t")
    try:
        with caplog.at_level("WARNING"):
            assert folded._shared(kb.delta_dir, "t", {"s": 3}, _save([1]), _read) is None
    finally:
        kb.delta_dir.chmod(0o700)
    assert any("not shared" in r.message for r in caplog.records)


def test_old_states_are_evicted_past_keep(tmp_path):
    kb = _Kb(tmp_path)
    for i in range(folded.KEEP + 2):
        assert folded._shared(kb.delta_dir, "t", {"s": i}, _save([i]), _read) is not None
    kept = list((kb.delta_dir / "folded").glob("t-*"))
    assert len(kept) == folded.KEEP


def test_numpy_values_name_the_same_state():
    from lince.graph.csr import GraphVersion

    g = GraphVersion.from_edges(np.array([0]), np.array([1]), 3)
    add: Any = [(np.int64(2), np.int64(1)), (2, 0)]
    g = g.apply(add=add)
    state = folded._csr_state(g, [])
    assert state["add"] == [[2, [0, 1]]]
    assert folded.json.dumps(state)


CONTEND = """
import sys, time
from pathlib import Path
import numpy as np
from lince.engines import folded

def write(path):
    with open(sys.argv[2], "a") as f:
        f.write("w")
    time.sleep(0.5)
    np.save(path / "a.npy", np.arange(3))

got = folded._shared(Path(sys.argv[1]), "c", {"s": 1}, write, lambda p: np.load(p / "a.npy").tolist())
assert got == [0, 1, 2], got
"""


def test_two_processes_fold_one_state_once(tmp_path):
    kb = _Kb(tmp_path)
    log = tmp_path / "writes.log"
    procs = [
        subprocess.Popen([sys.executable, "-c", CONTEND, str(kb.delta_dir), str(log)])  # noqa: S603
        for _ in range(2)
    ]
    assert [p.wait(timeout=60) for p in procs] == [0, 0]
    assert log.read_text().count("w") == 1


def test_fingerprint_lets_a_follower_release_the_file(toy):
    proj, _ = toy
    kb = proj.kb(read_only=True)
    kb.follow()
    assert kb.fingerprint()["version"] == 0
    assert kb._con is None
    kb.close()


@pytest.mark.parametrize("n", [3, 4])
def test_a_persisted_row_leaves_mapped_readers_on_their_generation(tmp_path, n):
    d = _artefact(tmp_path)
    held = np.load(d / "vectors.npy", mmap_mode="r")
    patches.write_array(d / "vectors.npy", np.array([1]), np.ones((1, 2), np.float16), n)
    assert held.tolist() == [[0.0, 0.0]] * 3
    assert np.load(d / "vectors.npy")[1].tolist() == [1.0, 1.0]
    assert sorted(p.name for p in d.iterdir()) == ["card.json", "has.npy", "vectors.npy"]
