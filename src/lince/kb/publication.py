"""The delta log on disk: one JSON record per version under ``<db>.deltas/`` and HEAD.

The writer commits to DuckDB first and publishes second, so a failure or a crash between the two
leaves HEAD behind the committed version. ``repair_publication`` closes that gap; a follower
finds no record for the missing versions and reloads from DuckDB.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb

if TYPE_CHECKING:
    from lince.kb.store import KnowledgeBase

KEEP_RECORDS = 50  # delta records kept for followers; one further behind reloads from DuckDB


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


@contextlib.contextmanager
def file_lock(d: Path | None):
    """Serialises writers across processes (the DuckDB lock alone only fails the loser)."""
    if d is None:
        yield
        return
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "write.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def publish(d: Path | None, version, batch_id, n, add_pairs, gone, parts, artefacts=None) -> None:
    if d is None:
        return
    rec = {
        "version": version,
        "batch_id": batch_id,
        "n": n,
        "add": [list(p) for p in add_pairs],
        "remove": [list(p) for p in gone],
        "index": {
            "added": [list(r) for r in parts["added"]],
            "removed": [list(r) for r in parts["removed"]],
            "facts": {str(k): list(v) for k, v in parts["facts"].items()},
            "uris": {str(k): v for k, v in parts["uris"].items()},
        },
    }
    if artefacts:
        rec["artefacts"] = artefacts
    atomic_write(d / f"v{version:08d}.json", json.dumps(rec, default=int))
    atomic_write(d / "HEAD", str(version))
    for old in sorted(d.glob("v*.json"))[:-KEEP_RECORDS]:
        old.unlink(missing_ok=True)


def head(d: Path | None) -> int:
    try:
        return int((d / "HEAD").read_text()) if d is not None else -1
    except (OSError, ValueError):
        return -1


def committed_version(c: duckdb.DuckDBPyConnection) -> int:
    row = c.execute("SELECT coalesce(max(version), 0) FROM versions").fetchone()
    return row[0] if row else 0


def unpublished(kb: KnowledgeBase) -> bool:
    """Whether HEAD is behind the committed version (version 0 needs no record)."""
    d = kb.delta_dir
    return d is not None and head(d) < committed_version(kb.con) > 0


def repair_publication(kb: KnowledgeBase) -> bool:
    """Move HEAD up to the committed version; call it holding the writer's file lock."""
    d = kb.delta_dir
    if d is None or not unpublished(kb):
        return False
    d.mkdir(parents=True, exist_ok=True)
    atomic_write(d / "HEAD", str(committed_version(kb.con)))
    return True


def repair_on_open(kb: KnowledgeBase) -> None:
    """A writer opening the KB repairs a publication its predecessor left behind.

    Best effort: ``apply_delta`` repairs again and reports the error if the disk still refuses.
    The lock file is made only when needed, so a KB on a read-only mount still opens."""
    if not unpublished(kb):
        return
    with contextlib.suppress(OSError), file_lock(kb.delta_dir):
        repair_publication(kb)
