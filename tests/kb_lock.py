"""The KB lock for tests that load the real KB (AGENTS.md, "One process holding the KB at a time").

The lock file is the main checkout's ``.tmp/kb.lock`` (``LINCE_KB_LOCK`` overrides it), the one the
benches and the agents' wrapper take, so a worktree and the main checkout share it.

Never waits: when another process holds it, the caller skips. Waiting would deadlock a gate run
under the lock by a wrapper (agents and ci-local wrap ``make check`` in it), so a holder that is an
ancestor of this process counts as ours.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import IO

NORMAL_PRESSURE = 1  # kern.memorystatus_vm_pressure_level: 1 normal, 2 warning, 4 critical


def lock_path() -> Path:
    if env := os.environ.get("LINCE_KB_LOCK"):
        return Path(env)
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],  # noqa: S607 (PATH tool, no shell)
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(__file__).parent,
    ).stdout.strip()
    return Path(common).parent / ".tmp" / "kb.lock"


def ancestors(pid: int) -> list[int]:
    """Parent, grandparent, ... of ``pid`` (not ``pid`` itself)."""
    out: list[int] = []
    while True:
        ps = subprocess.run(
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
    """Processes with ``path`` open; one of them holds the lock."""
    lsof = shutil.which("lsof") or "/usr/sbin/lsof"
    if not Path(lsof).exists():
        return []
    done = subprocess.run([lsof, "-t", str(path)], capture_output=True, text=True)
    return [int(p) for p in done.stdout.split()]


def memory_refusal() -> str | None:
    """Why memory is too tight to load the KB (None: go), from the kernel's pressure level."""
    if sys.platform != "darwin":
        return None
    done = subprocess.run(
        ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],  # noqa: S607 (PATH tool, no shell)
        capture_output=True,
        text=True,
    )
    level = int(done.stdout.strip() or NORMAL_PRESSURE)
    return None if level == NORMAL_PRESSURE else f"memory pressure level {level} (1 is normal)"


def acquire(path: Path) -> tuple[IO[str] | None, str | None]:
    """``(file holding the lock, None)``, ``(None, None)`` when an ancestor holds it for us, or
    ``(None, why)`` when another process holds it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
    else:
        return f, None
    holders = openers(path)
    if set(holders) & set(ancestors(os.getpid())):
        return None, None
    return None, (
        f"the KB lock {path} is held by pid {holders or '?'}; run the KB tests when it is free, "
        "or under the lock (AGENTS.md)"
    )
