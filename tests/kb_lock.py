"""The KB lock and data for tests that load the real KB (AGENTS.md, "One process holding the KB at a time").

The lock file is ``bench.kb_lock.lock_path()``, the main checkout's ``.tmp/kb.lock`` that the benches
and the agents' wrapper take, and the data is the main checkout's ``data/`` (``LINCE_DATA_ROOT`` names
another directory holding ``data/``), so a worktree runs the parity tests on the same KB.

Never waits: when another process holds the lock, the caller is refused. Waiting would deadlock a
gate run under the lock by a wrapper (agents and ci-local wrap ``make check`` in it), so a holder
that is an ancestor of this process counts as ours. A refusal skips, or fails with
``LINCE_REQUIRE_KB=1`` (the merge gate), so parity cannot pass unrun.
"""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
from pathlib import Path
from typing import IO, NoReturn

import pytest
from bench.kb_lock import ancestors, main_checkout, openers

NORMAL_PRESSURE = 1  # kern.memorystatus_vm_pressure_level: 1 normal, 2 warning, 4 critical
STRICT = "LINCE_REQUIRE_KB"
REFUSALS: list[str] = []


def refuse(why: str) -> NoReturn:
    """Skip a test that needs the real KB or its artefacts, or fail it under ``LINCE_REQUIRE_KB=1``."""
    REFUSALS.append(why)
    if os.environ.get(STRICT) == "1":
        pytest.fail(f"{why} ({STRICT}=1)", pytrace=False)
    pytest.skip(why)


def data_root() -> Path:
    """The directory whose ``data/`` the real-KB tests read; they run with it as working directory."""
    if env := os.environ.get("LINCE_DATA_ROOT"):
        return Path(env)
    return main_checkout()


def memory_refusal() -> str | None:
    """Why memory is too tight to load the KB (None: go), from the kernel's pressure level.

    macOS only: elsewhere there is no check."""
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
    who = f"pid {holders}" if holders else "another process (lsof names none)"
    return None, (
        f"the KB lock {path} is held by {who}; run the KB tests when it is free, "
        "or under the lock (AGENTS.md)"
    )
