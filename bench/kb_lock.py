"""Where the KB lock lives (AGENTS.md, "One process holding the KB at a time"), and holding it.

The lock is the main checkout's ``.tmp/kb.lock`` from any worktree, found through git's common
dir; ``LINCE_KB_LOCK`` overrides it. Benches default ``--lock`` to it and ``tests/kb_lock.py``
takes it, so a bench, a test run and a wrapper around ``make check`` serialize on one file.

Here and not in ``src/lince``: it reads the checkout's layout, which an installed lince has none of.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main_checkout(start: Path = HERE) -> Path:
    """The main checkout of the repository holding ``start``, also when ``start`` is in a worktree."""
    try:
        common = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],  # noqa: S607 (PATH tool, no shell)
            capture_output=True,
            text=True,
            check=True,
            cwd=start,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise LookupError(
            f"no git checkout to find the main checkout ({exc}); set LINCE_KB_LOCK and LINCE_DATA_ROOT"
        ) from exc
    return Path(common).parent


def lock_path(start: Path = HERE) -> Path:
    if env := os.environ.get("LINCE_KB_LOCK"):
        return Path(env)
    return main_checkout(start) / ".tmp" / "kb.lock"


def ancestors(pid: int) -> list[int]:
    """Parent, grandparent, ... of ``pid`` (not ``pid`` itself)."""
    out: list[int] = []
    while True:
        ps = subprocess.run(  # noqa: S603 (fixed argv, no shell)
            ["ps", "-o", "ppid=", "-p", str(pid)],  # noqa: S607 (PATH tool, no shell)
            capture_output=True,
            text=True,
        )
        parent = int(ps.stdout.strip() or 0)
        if parent <= 1 or parent in out:
            return out
        out.append(parent)
        pid = parent


def openers(path: Path) -> list[int]:
    """Processes with ``path`` open; one of them holds the lock. Empty without ``lsof``."""
    lsof = shutil.which("lsof") or "/usr/sbin/lsof"
    if not Path(lsof).exists():
        return []
    done = subprocess.run([lsof, "-t", str(path)], capture_output=True, text=True)  # noqa: S603 (fixed argv)
    return [int(p) for p in done.stdout.split()]


@contextmanager
def hold(path: Path) -> Iterator[None]:
    """Hold the KB lock for the block, waiting while another job holds it.

    A holder that is an ancestor of this process (a wrapper around ``make check``, or a bench that runs this
    one as a child) holds it for us: waiting on it would never end. The check intersects the
    lock's openers from ``lsof`` with the parent chain from ``ps``; without ``lsof`` no ancestor
    is seen and a run under a wrapper waits forever. Every child of one holder passes, so the
    holder must not start two KB jobs in parallel: the lock no longer serializes them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not set(openers(path)) & set(ancestors(os.getpid())):
                print(
                    f"waiting for the KB lock {path} (no ancestor of pid {os.getpid()} among its"
                    " lsof openers; if a wrapper of this run holds it, check lsof and ps)",
                    file=sys.stderr,
                    flush=True,
                )
                fcntl.flock(f, fcntl.LOCK_EX)
        yield
