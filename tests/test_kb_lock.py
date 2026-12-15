"""The KB lock fixture's rules, on a lock file in tmp_path (never the real one)."""

import fcntl
import subprocess
import sys
from pathlib import Path

import pytest

from tests import kb_lock

ROOT = Path(__file__).resolve().parents[1]
HOLD = """
import fcntl, sys
f = open(sys.argv[1], "a")
fcntl.flock(f, fcntl.LOCK_EX)
print("held", flush=True)
sys.stdin.read()
"""
WRAP = """
import fcntl, subprocess, sys
f = open(sys.argv[1], "a")
fcntl.flock(f, fcntl.LOCK_EX)
child = "from pathlib import Path; from tests import kb_lock; f, why = kb_lock.acquire(Path(%r)); print(f is None, why)"
sys.exit(subprocess.run([sys.executable, "-c", child % sys.argv[1]]).returncode)
"""


def test_a_free_lock_is_taken_exclusively(tmp_path):
    lock = tmp_path / "kb.lock"
    held, why = kb_lock.acquire(lock)
    assert held is not None and why is None
    with lock.open("a") as other, pytest.raises(BlockingIOError):
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    held.close()


def test_another_process_holding_the_lock_is_refused(tmp_path):
    lock = tmp_path / "kb.lock"
    with subprocess.Popen(
        [sys.executable, "-c", HOLD, str(lock)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as holder:
        assert holder.stdout is not None and holder.stdout.readline() == "held\n"
        held, why = kb_lock.acquire(lock)
        assert held is None
        assert why is not None and str(holder.pid) in why
        holder.communicate("")


def test_a_wrapper_holding_the_lock_counts_as_ours(tmp_path):
    """make check run under the lock by a wrapper must not skip or wait on its own lock."""
    lock = tmp_path / "kb.lock"
    out = subprocess.run(
        [sys.executable, "-c", WRAP, str(lock)], cwd=ROOT, capture_output=True, text=True
    )
    assert out.stdout.split() == ["True", "None"], out.stderr


def test_the_lock_is_the_main_checkouts(monkeypatch):
    monkeypatch.delenv("LINCE_KB_LOCK", raising=False)
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],  # noqa: S607 (PATH tool, no shell)
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert kb_lock.lock_path() == Path(common).parent / ".tmp" / "kb.lock"
    assert ".worktrees" not in kb_lock.lock_path().parts
    monkeypatch.setenv("LINCE_KB_LOCK", "/elsewhere/kb.lock")
    assert kb_lock.lock_path() == Path("/elsewhere/kb.lock")


@pytest.mark.parametrize(("level", "refused"), [("1\n", False), ("2\n", True), ("4\n", True)])
def test_memory_pressure_above_normal_refuses(monkeypatch, level, refused):
    monkeypatch.setattr(kb_lock.sys, "platform", "darwin")
    monkeypatch.setattr(
        kb_lock.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=level),
    )
    assert (kb_lock.memory_refusal() is not None) == refused
