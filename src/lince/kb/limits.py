"""DuckDB memory and thread bounds for heavy steps next to a live KB connection."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb

if TYPE_CHECKING:
    from lince.kb.store import KnowledgeBase

# DuckDB defaults to 80% of RAM and every core, enough to push the 16 GB machine into swap next
# to a loaded KB; at 5M labels RSS ran up to 1.4 GiB over a 5GB limit (synthetic scale run,
# 2026-12-11).
MEMORY_LIMIT = "4GB"
THREADS = 2
BATCH = 1 << 20


class Bounded:
    """A DuckDB instance of its own, with ``memory_limit``, ``THREADS`` and a spill directory, for
    the joins, sorts and aggregates of a heavy step.

    DuckDB keeps these settings per instance, not per connection: set on the KB connection they
    throttled every serving connection during a refresh, and two overlapping steps restored each
    other's values (#231). The KB file cannot be attached twice in one process, so KB tables reach
    this instance as Arrow streams of plain scans, run on the KB connection.
    """

    def __init__(
        self, kb: KnowledgeBase, memory_limit: str = MEMORY_LIMIT, tmp_dir: str | Path | None = None
    ):
        self.kb = kb
        self._tmp = tempfile.TemporaryDirectory(dir=tmp_dir, prefix=".bounded")
        self.root = Path(self._tmp.name)
        self._cursors: list[duckdb.DuckDBPyConnection] = []
        try:
            self.con = duckdb.connect(
                str(self.root / "work.duckdb"),
                config={
                    "memory_limit": memory_limit,
                    "threads": THREADS,
                    "temp_directory": str(self.root / "spill"),
                },
            )
        except BaseException:
            self._tmp.cleanup()
            raise

    def stream(self, name: str, sql: str) -> None:
        """``name`` on this instance: one pass over ``sql`` run on the KB connection."""
        cur = self.kb.con.cursor()
        self._cursors.append(cur)
        self.con.register(name, cur.sql(sql).to_arrow_reader(BATCH))

    def copy(self, name: str, sql: str) -> None:
        """Table ``name`` on this instance, filled from ``sql`` on the KB, for steps that read it
        more than once."""
        self.stream("_bounded_source", sql)
        self.con.execute(f"CREATE TABLE {name} AS SELECT * FROM _bounded_source")  # noqa: S608 (constant names)
        self.con.unregister("_bounded_source")

    def close(self) -> None:
        try:
            for c in self._cursors:
                c.close()
        finally:
            try:
                self.con.close()
            finally:
                self._tmp.cleanup()


@contextmanager
def bounded(
    kb: KnowledgeBase, memory_limit: str = MEMORY_LIMIT, tmp_dir: str | Path | None = None
) -> Iterator[Bounded]:
    """A ``Bounded`` instance next to ``kb``, closed and removed on exit."""
    b = Bounded(kb, memory_limit, tmp_dir)
    try:
        yield b
    finally:
        b.close()
