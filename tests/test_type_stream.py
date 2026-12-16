"""``build_type_index`` in DuckDB writes the same bytes as a tuple-based reference build."""

import json
from pathlib import Path

import numpy as np
import pytest

from lince.artefacts.build import build_type_index
from lince.artefacts.types import ancestor_closure, build_vocab
from lince.kb.store import KnowledgeBase
from lince.project.builder import build_project

TOY = Path(__file__).parent.parent / "examples" / "toy_kg"
FILES = ("vocab.json", "indptr.npy", "indices.npy")


def reference_index(kb, out: Path, size=1500, min_count=2, max_frac=0.6, hops=4) -> None:
    """Reference: every types row fetched as a tuple, then ``build_vocab``."""
    rows_all = kb.con.execute(
        "SELECT t.entity, e.uri, t.type FROM types t JOIN entities e ON e.id = t.entity"
    ).fetchall()
    parents: dict[str, list[str]] = {}
    for _, uri, typ in rows_all:
        parents.setdefault(uri, []).append(typ)
    classes = {typ for _, _, typ in rows_all}
    rows = [(e, typ) for e, uri, typ in rows_all if uri not in classes]
    closure = ancestor_closure(parents, classes, hops)
    vocab, indptr, indices = build_vocab(
        rows, closure, kb.n_entities(), size, min_count, max_frac, generic=frozenset()
    )
    out.mkdir(parents=True)
    (out / "vocab.json").write_text(json.dumps(vocab))
    np.save(out / "indptr.npy", indptr)
    np.save(out / "indices.npy", indices)


def assert_same_bytes(a: Path, b: Path) -> None:
    for f in FILES:
        assert (a / f).read_bytes() == (b / f).read_bytes(), f


def synthetic_kb(path: Path, n: int = 400) -> KnowledgeBase:
    """Instances with several types, a class hierarchy with a cycle, a class that is also typed as
    an instance of another class, untyped entities and a type that is not an entity."""
    kb = KnowledgeBase(path, read_only=False)
    c = kb.con
    c.execute(
        "INSERT INTO entities SELECT i, 'http://x/e' || i FROM range(?) t(i)",
        [n],
    )
    c.execute("INSERT INTO entities SELECT ? + j, 'http://x/c' || j FROM range(12) t(j)", [n])
    c.execute(
        "INSERT INTO types SELECT ? + j, 'http://x/c' || ((j - 1) // 2) FROM range(1, 12) t(j)",
        [n],
    )
    c.execute(f"INSERT INTO types VALUES ({n}, 'http://x/c11'), ({n + 11}, 'http://x/c0')")
    c.execute(
        "INSERT INTO types SELECT i, 'http://x/c' || ((i * 7 + k * 5) % 12) "
        "FROM range(?) t(i), range(3) s(k) WHERE i % 9 <> 0",
        [n],
    )
    c.execute("INSERT INTO types SELECT i, 'http://x/orphan' FROM range(0, ?, 50) t(i)", [n])
    return kb


@pytest.mark.parametrize(
    ("size", "min_count", "max_frac", "hops"),
    [(1500, 2, 0.6, 4), (5, 1, 1.0, 1), (1500, 40, 0.3, 2), (3, 400, 0.6, 4)],
)
def test_synthetic_index_is_byte_identical(tmp_path, size, min_count, max_frac, hops):
    kb = synthetic_kb(tmp_path / "kb.duckdb")
    try:
        reference_index(kb, tmp_path / "old", size, min_count, max_frac, hops)
        card = build_type_index(kb, tmp_path / "new", size, min_count, max_frac, hops)
    finally:
        kb.close()
    assert_same_bytes(tmp_path / "old", tmp_path / "new")
    assert card["classes"] == 13 and card["entities"] == 413


def test_toy_index_is_byte_identical(tmp_path):
    proj, _ = build_project(TOY / "config.yaml", tmp_path / "p", only=["kb"], log=lambda _m: None)
    kb = proj.kb(read_only=True, load_index=False)
    try:
        reference_index(kb, tmp_path / "old")
        card = build_type_index(kb, tmp_path / "new")
    finally:
        kb.close()
    assert_same_bytes(tmp_path / "old", tmp_path / "new")
    assert card["vocab"] > 3 and card["entities_with_types"] > 100


def test_a_null_type_does_not_empty_the_vocabulary(tmp_path):
    kb = synthetic_kb(tmp_path / "kb.duckdb")
    try:
        clean = build_type_index(kb, tmp_path / "clean")
        kb.con.execute("INSERT INTO types VALUES (1, NULL)")
        with_null = build_type_index(kb, tmp_path / "null")
    finally:
        kb.close()
    assert clean["vocab"] > 0
    assert_same_bytes(tmp_path / "clean", tmp_path / "null")
    assert with_null["classes"] == clean["classes"]


def test_the_build_runs_on_its_own_bounded_instance(tmp_path, monkeypatch):
    from lince.artefacts import types

    settings = "SELECT current_setting('memory_limit'), current_setting('threads')"
    seen = []
    counts = types.InstanceTypes.counts

    def spy(self):
        seen.append(
            (self.cur.execute(settings).fetchall()[0], kb.con.execute(settings).fetchall()[0])
        )
        return counts(self)

    monkeypatch.setattr(types.InstanceTypes, "counts", spy)
    kb = synthetic_kb(tmp_path / "kb.duckdb")
    try:
        kb.con.execute("SET memory_limit = '6GB'")
        kb.con.execute("SET threads = 3")
        before = kb.con.execute(settings).fetchall()[0]
        build_type_index(kb, tmp_path / "out")
        after = kb.con.execute(settings).fetchall()[0]
    finally:
        kb.close()
    assert seen == [(("3.7 GiB", 2), ("5.5 GiB", 3))] and after == before == ("5.5 GiB", 3)
    assert not list((tmp_path / "out").glob(".bounded*"))
