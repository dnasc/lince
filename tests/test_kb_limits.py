"""``Bounded``: heavy steps get their own DuckDB instance, and the KB connection keeps its settings."""

import threading
from typing import cast

import duckdb
import pytest

from lince.kb.limits import Bounded, bounded
from lince.kb.store import KnowledgeBase

SETTINGS = "SELECT current_setting('memory_limit'), current_setting('threads')"


@pytest.fixture
def kb(tmp_path):
    k = KnowledgeBase(tmp_path / "kb.duckdb", read_only=False)
    k.con.execute("INSERT INTO entities SELECT i, 'http://x/e' || i FROM range(50) t(i)")
    k.con.execute("SET memory_limit = '6GB'")
    k.con.execute("SET threads = 3")
    yield k
    k.close()


def test_a_second_connection_keeps_its_settings_while_bounded(kb, tmp_path):
    other = kb.con.cursor()
    with bounded(kb, "1GB", tmp_path) as b:
        b.copy("entities", "SELECT id, uri FROM entities")
        b.stream("again", "SELECT id FROM entities WHERE id < 10")
        assert b.con.execute("SELECT count(*), sum(id) FROM entities").fetchall() == [(50, 1225)]
        assert b.con.execute("SELECT count(*) FROM again").fetchall() == [(10,)]
        assert b.con.execute(SETTINGS).fetchall() == [("953.6 MiB", 2)]
        assert other.execute(SETTINGS).fetchall() == kb.con.execute(SETTINGS).fetchall()
        assert other.execute(SETTINGS).fetchall() == [("5.5 GiB", 3)]
    other.close()
    assert not list(tmp_path.glob(".bounded*"))


def test_an_exception_leaves_the_kb_settings_and_no_files(kb, tmp_path):
    opened: list[Bounded] = []
    with pytest.raises(RuntimeError, match="boom"), bounded(kb, "1GB", tmp_path) as b:
        b.stream("e", "SELECT id FROM entities")
        opened.append(b)
        raise RuntimeError("boom")
    con = opened[0].con
    assert kb.con.execute(SETTINGS).fetchall() == [("5.5 GiB", 3)]
    assert not list(tmp_path.glob(".bounded*"))
    with pytest.raises(duckdb.ConnectionException):
        con.execute("SELECT 1")


def test_a_failed_connect_removes_its_directory(kb, tmp_path):
    with pytest.raises(duckdb.Error):
        Bounded(kb, "not a size", tmp_path)
    assert not list(tmp_path.glob(".bounded*"))


def test_overlapping_instances_keep_their_own_settings(kb, tmp_path):
    first = Bounded(kb, "1GB", tmp_path)
    second = Bounded(kb, "2GB", tmp_path)
    first.close()
    assert second.con.execute(SETTINGS).fetchall() == [("1.8 GiB", 2)]
    second.close()
    assert kb.con.execute(SETTINGS).fetchall() == [("5.5 GiB", 3)]


def test_concurrent_instances_read_the_kb_and_leave_its_settings(kb, tmp_path):
    seen: list = []
    errors: list = []
    start = threading.Barrier(2)

    def work(limit: str) -> None:
        try:
            with bounded(kb, limit, tmp_path) as b:
                start.wait(10)
                b.copy("entities", "SELECT id, uri FROM entities")
                total = b.con.execute("SELECT sum(id) FROM entities").fetchall()[0][0]
                start.wait(10)
                seen.append((limit, b.con.execute(SETTINGS).fetchall()[0], total))
        except Exception as exc:  # noqa: BLE001 (reported by the assert below)
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(m,)) for m in ("1GB", "2GB")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors
    assert sorted(seen) == [("1GB", ("953.6 MiB", 2), 1225), ("2GB", ("1.8 GiB", 2), 1225)]
    assert kb.con.execute(SETTINGS).fetchall() == [("5.5 GiB", 3)]


def test_close_removes_the_directory_when_a_cursor_fails(kb, tmp_path):
    class Broken:
        def close(self):
            raise RuntimeError("cursor")

    b = Bounded(kb, "1GB", tmp_path)
    b._cursors.append(cast(duckdb.DuckDBPyConnection, Broken()))  # noqa: SLF001 (a cursor that fails to close)
    with pytest.raises(RuntimeError, match="cursor"):
        b.close()
    assert not list(tmp_path.glob(".bounded*"))
    with pytest.raises(duckdb.ConnectionException):
        b.con.execute("SELECT 1")
