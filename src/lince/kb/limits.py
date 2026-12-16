"""DuckDB memory and thread bounds for heavy steps on a shared KB connection."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lince.kb.store import KnowledgeBase

# DuckDB defaults to 80% of RAM and every core, enough to push the 16 GB machine into swap next
# to a loaded KB; at 5M labels RSS ran up to 1.4 GiB over a 5GB limit (synth_scale.md, Prior).
MEMORY_LIMIT = "4GB"
THREADS = 2


def _midpoint(shown: str) -> str:
    """DuckDB shows the limit truncated to one decimal ("2.7 GiB" for 3GB): restore the middle of
    that step, so repeated save and restore does not shrink it."""
    num, unit = shown.split()
    return f"{float(num) + 0.05:.2f}{unit}" if unit != "bytes" else num


@contextmanager
def bounded(kb: KnowledgeBase, memory_limit: str = MEMORY_LIMIT) -> Iterator[None]:
    """Run with ``memory_limit`` and ``THREADS`` set on the KB connection, then restore both."""
    con = kb.con
    old = con.execute(
        "SELECT current_setting('memory_limit'), current_setting('threads')"
    ).fetchall()[0]
    con.execute("SET memory_limit = ?", [memory_limit])
    con.execute(f"SET threads = {THREADS}")
    try:
        yield
    finally:
        con.execute("SET memory_limit = ?", [_midpoint(old[0])])
        con.execute(f"SET threads = {int(old[1])}")
