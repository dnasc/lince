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


def reference_rows(kb, vocab, hops=4, ids=None) -> tuple[dict[int, list[int]], bool]:
    """Reference: ``fine_type_rows`` as it was, every row fetched as a tuple."""
    cur = kb.con.cursor()
    classes = {r[0] for r in cur.execute("SELECT DISTINCT type FROM types").fetchall()}
    parents: dict[str, list[str]] = {}
    for uri, typ in cur.execute(
        "SELECT e.uri, t.type FROM types t JOIN entities e ON e.id = t.entity "
        "WHERE e.uri IN (SELECT DISTINCT type FROM types)"
    ).fetchall():
        parents.setdefault(uri, []).append(typ)
    closure = ancestor_closure(parents, classes, hops)
    where, complete = "", True
    if ids is not None:
        got = cur.execute(
            "SELECT uri FROM entities WHERE id IN (SELECT unnest(?::INTEGER[]))",
            [[int(i) for i in ids]],
        ).fetchall()
        if not any(u in classes for (u,) in got):
            where = f"AND t.entity IN ({', '.join(str(int(i)) for i in ids) or 'NULL'})"
            complete = False
    ix = {c: i for i, c in enumerate(vocab)}
    out: dict[int, set[int]] = {}
    for e, typ in cur.execute(
        "SELECT t.entity, t.type FROM types t JOIN entities e ON e.id = t.entity "  # noqa: S608 (integer ids)
        f"WHERE e.uri NOT IN (SELECT DISTINCT type FROM types) {where}"
    ).fetchall():
        out.setdefault(e, set()).update(ix[c] for c in closure.get(typ, {typ}) if c in ix)
    return {e: sorted(s) for e, s in out.items() if s}, complete


def as_csr(rows: dict[int, list[int]], n: int, dtype) -> tuple[np.ndarray, np.ndarray]:
    sizes = np.zeros(n + 1, dtype=np.int64)
    for e, r in rows.items():
        sizes[e] = len(r)
    indptr = np.zeros(n + 2, dtype=np.int64)
    np.cumsum(sizes, out=indptr[1:])
    flat = [i for e in sorted(rows) for i in rows[e]]
    return indptr, np.array(flat, dtype=dtype)


def assert_same_rows(kb, vocab, hops, ids) -> bool:
    from lince.artefacts.types import fine_type_rows

    ref, complete = reference_rows(kb, vocab, hops, ids)
    got = fine_type_rows(kb, vocab, hops, ids)
    assert (got.csr is not None) is complete
    if got.csr is None:
        assert got.rows == ref
    else:
        want = as_csr(ref, kb.n_entities(), got.csr[1].dtype)
        assert [a.tobytes() for a in got.csr] == [a.tobytes() for a in want]
    return complete


@pytest.mark.parametrize(("size", "min_count", "hops"), [(1500, 1, 4), (5, 1, 1), (8, 40, 2)])
def test_fine_type_rows_equal_the_tuple_rows_on_a_synthetic_kb(tmp_path, size, min_count, hops):
    kb = synthetic_kb(tmp_path / "kb.duckdb")
    try:
        build_type_index(kb, tmp_path / "idx", size, min_count, 1.0, hops)
        vocab = json.loads((tmp_path / "idx" / "vocab.json").read_text())
        cls = kb.con.execute("SELECT id FROM entities WHERE uri = 'http://x/c3'").fetchall()[0][0]
        kinds = [
            assert_same_rows(kb, vocab, hops, ids)
            for ids in ([3, 10, 50, 399], [], [9, 18], [cls, 5], None)
        ]
    finally:
        kb.close()
    assert kinds == [False, False, False, True, True] and vocab


def test_fine_type_rows_equal_the_tuple_rows_on_the_toy_kb(tmp_path):
    proj, _ = build_project(TOY / "config.yaml", tmp_path / "p", only=["kb"], log=lambda _m: None)
    kb = proj.kb(read_only=True, load_index=False)
    try:
        build_type_index(kb, tmp_path / "idx")
        vocab = json.loads((tmp_path / "idx" / "vocab.json").read_text())
        typed = [
            r[0]
            for r in kb.con.execute(
                "SELECT DISTINCT t.entity FROM types t JOIN entities e ON e.id = t.entity "
                "WHERE e.uri NOT IN (SELECT type FROM types) ORDER BY 1"
            ).fetchall()
        ]
        cls = kb.con.execute(
            "SELECT id FROM entities WHERE uri IN (SELECT type FROM types) ORDER BY id LIMIT 1"
        ).fetchall()[0][0]
        kinds = [assert_same_rows(kb, vocab, 4, ids) for ids in (typed[:5], [cls], None)]
    finally:
        kb.close()
    assert kinds == [False, True, True]


def test_changed_rows_are_the_rows_that_differ():
    from lince.artefacts.refresh import _changed_rows

    rng = np.random.default_rng(3)
    old = {e: sorted(rng.choice(9, rng.integers(0, 4), replace=False).tolist()) for e in range(60)}
    new = {e: list(r) for e, r in old.items() if e < 55}
    new.update({e: [] for e in range(55, 70)})
    new[2], new[7], new[61] = [1], sorted({*new[7], 8} - {0}) or [8], [4]
    new[11] = [x + 1 for x in new[11]] if new[11] else [0]
    a, b = as_csr(old, 59, np.int16), as_csr(new, 69, np.int16)
    got = _changed_rows(*a, *b)
    want = {e: new[e] for e in range(70) if new[e] != old.get(e, [])}
    assert got == want and {2, 11, 61} <= set(got)


def test_a_null_type_does_not_empty_the_refreshed_rows(tmp_path):
    from lince.artefacts.types import fine_type_rows

    kb = synthetic_kb(tmp_path / "kb.duckdb")
    try:
        build_type_index(kb, tmp_path / "idx")
        vocab = json.loads((tmp_path / "idx" / "vocab.json").read_text())
        clean = fine_type_rows(kb, vocab)
        kb.con.execute("INSERT INTO types VALUES (1, NULL)")
        with_null = fine_type_rows(kb, vocab)
        rows = fine_type_rows(kb, vocab, ids=[1, 2])
    finally:
        kb.close()
    assert clean.csr is not None and with_null.csr is not None
    assert [a.tobytes() for a in clean.csr] == [a.tobytes() for a in with_null.csr]
    assert rows.csr is None and rows.rows[1] and rows.rows[2]
