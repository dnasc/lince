"""Where the KB lock lives (AGENTS.md, "One process holding the KB at a time").

The lock is the main checkout's ``.tmp/kb.lock`` from any worktree, found through git's common
dir; ``LINCE_KB_LOCK`` overrides it. Benches default ``--lock`` to it and ``tests/kb_lock.py``
takes it, so a bench, a test run and the agents' wrapper serialize on one file.

Here and not in ``src/lince``: it reads the checkout's layout, which an installed lince has none of.
"""

from __future__ import annotations

import os
import subprocess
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
