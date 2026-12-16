"""The KB lock fixture's rules, on a lock file in tmp_path (never the real one)."""

import fcntl
import importlib.util
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from bench import kb_lock as bench_lock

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


def git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)  # noqa: S607 (PATH tool, no shell)


def test_a_worktree_resolves_the_main_checkouts_lock(tmp_path, monkeypatch):
    monkeypatch.delenv("LINCE_KB_LOCK", raising=False)
    main = tmp_path / "main"
    main.mkdir()
    git("init", "-q", cwd=main)
    git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "x",
        cwd=main,
    )
    git("worktree", "add", "-q", "-b", "w", ".worktrees/w", cwd=main)
    inside = main / ".worktrees" / "w" / "bench"
    inside.mkdir()
    assert bench_lock.lock_path(inside) == main.resolve() / ".tmp" / "kb.lock"
    monkeypatch.setenv("LINCE_KB_LOCK", "/elsewhere/kb.lock")
    assert bench_lock.lock_path(inside) == Path("/elsewhere/kb.lock")


def test_this_checkouts_lock_is_the_main_checkouts(monkeypatch):
    monkeypatch.delenv("LINCE_KB_LOCK", raising=False)
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],  # noqa: S607 (PATH tool, no shell)
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert bench_lock.lock_path() == Path(common).parent / ".tmp" / "kb.lock"
    assert ".worktrees" not in bench_lock.lock_path().parts


@pytest.mark.parametrize(("level", "refused"), [("1\n", False), ("2\n", True), ("4\n", True)])
def test_memory_pressure_above_normal_refuses(monkeypatch, level, refused):
    monkeypatch.setattr(kb_lock.sys, "platform", "darwin")
    monkeypatch.setattr(
        kb_lock.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=level),
    )
    assert (kb_lock.memory_refusal() is not None) == refused


def test_refusal_skips_by_default_and_fails_when_required(monkeypatch):
    monkeypatch.setattr(kb_lock, "REFUSALS", [])
    monkeypatch.delenv(kb_lock.STRICT, raising=False)
    with pytest.raises(pytest.skip.Exception):
        kb_lock.refuse("no KB")
    monkeypatch.setenv(kb_lock.STRICT, "1")
    with pytest.raises(pytest.fail.Exception, match=r"no KB \(LINCE_REQUIRE_KB=1\)"):
        kb_lock.refuse("no KB")
    assert kb_lock.REFUSALS == ["no KB", "no KB"]


def test_without_git_the_paths_ask_for_overrides(monkeypatch):
    def no_git(*a, **k):
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.delenv("LINCE_KB_LOCK", raising=False)
    monkeypatch.delenv("LINCE_DATA_ROOT", raising=False)
    monkeypatch.setattr(kb_lock.subprocess, "run", no_git)
    for resolve in (bench_lock.lock_path, kb_lock.data_root):
        with pytest.raises(LookupError, match="set LINCE_KB_LOCK and LINCE_DATA_ROOT"):
            resolve()
    monkeypatch.setenv("LINCE_DATA_ROOT", "/elsewhere")
    assert kb_lock.data_root() == Path("/elsewhere")


def test_a_holder_lsof_cannot_name_is_still_refused(tmp_path, monkeypatch):
    lock = tmp_path / "kb.lock"
    monkeypatch.setattr(kb_lock, "openers", lambda path: [])
    with subprocess.Popen(
        [sys.executable, "-c", HOLD, str(lock)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as holder:
        assert holder.stdout is not None and holder.stdout.readline() == "held\n"
        held, why = kb_lock.acquire(lock)
        holder.communicate("")
    assert held is None and why is not None and "another process (lsof names none)" in why


@pytest.mark.parametrize("strict", [False, True])
def test_the_gate_fails_on_a_missing_kb_only_when_required(tmp_path, strict):
    """End to end: test_rust_text's KB sample with a data root that has no data/kb."""
    env = {k: v for k, v in os.environ.items() if k != kb_lock.STRICT}
    env |= {"LINCE_DATA_ROOT": str(tmp_path), "LINCE_KB_LOCK": str(tmp_path / "kb.lock")}
    if strict:
        env[kb_lock.STRICT] = "1"
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_rust_text.py", "-k", "duck_matches"]
        + ["-p", "no:randomly", "-p", "no:cacheprovider", "--no-cov"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    missing = f"{tmp_path}/data/kb/wd5m.duckdb missing"
    if strict:
        assert out.returncode == 1, out.stdout
        assert f"{missing} (LINCE_REQUIRE_KB=1)" in out.stdout
    else:
        assert out.returncode == 0, out.stdout
        assert f"real-KB tests not run (1x): {missing}" in out.stdout


BENCH = ROOT / "bench"
KB_FREE = {
    "load_test": "an HTTP client; the server it drives loads the KB and holds the lock",
    "prior_parity": "compares two pairs of Parquet files written by synth_scale prior",
    "prune_width": "fits from the feature cache (.tmp/featcache) and reads model cards only",
    "serving_limits": "the toy project, in a temporary directory",
    "synth": "writes a synthetic graph and corpus",
    "token_df_drift": "a 2400-triple synthetic KB in a temporary directory",
}
BENCHES = sorted(p.stem for p in BENCH.glob("*.py") if '__name__ == "__main__"' in p.read_text())


def test_every_kb_free_bench_exists():
    assert set(KB_FREE) <= set(BENCHES)


def load_bench(name: str, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCH))
    spec = importlib.util.spec_from_file_location(f"bench_under_test_{name}", BENCH / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("bench", [b for b in BENCHES if b not in KB_FREE])
def test_every_kb_bench_holds_the_main_checkouts_lock(bench, monkeypatch, tmp_path):
    """Every bench with a ``__main__`` is a KB bench unless KB_FREE says why not."""
    source = (BENCH / f"{bench}.py").read_text()
    # A bare flock opens a new file description and waits forever under an outer holder.
    assert re.search(r"\bhold\(\w+\.lock\)", source)
    assert "flock(" not in source
    module = load_bench(bench, monkeypatch)
    monkeypatch.delenv("LINCE_KB_LOCK", raising=False)
    (lock,) = [a for a in module.build_parser()._actions if a.dest == "lock"]
    assert lock.default == bench_lock.lock_path()
    assert not lock.required
    monkeypatch.setenv("LINCE_KB_LOCK", str(tmp_path / "kb.lock"))
    (lock,) = [a for a in module.build_parser()._actions if a.dest == "lock"]
    assert lock.default == tmp_path / "kb.lock"


def test_hold_takes_a_free_lock(tmp_path):
    lock = tmp_path / "sub" / "kb.lock"
    with bench_lock.hold(lock), lock.open("a") as other, pytest.raises(BlockingIOError):
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_hold_waits_for_another_holder(tmp_path):
    lock = tmp_path / "kb.lock"
    entered = threading.Event()

    def bench() -> None:
        with bench_lock.hold(lock):
            entered.set()

    with subprocess.Popen(
        [sys.executable, "-c", HOLD, str(lock)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as holder:
        assert holder.stdout is not None and holder.stdout.readline() == "held\n"
        waiter = threading.Thread(target=bench)
        waiter.start()
        assert not entered.wait(1)
        holder.communicate("")
    waiter.join(10)
    assert entered.is_set()


HOLD_UNDER = """
import fcntl, subprocess, sys
f = open(sys.argv[1], "a")
fcntl.flock(f, fcntl.LOCK_EX)
child = "from pathlib import Path; from bench import kb_lock\\nwith kb_lock.hold(Path(%r)): print('in')"
sys.exit(subprocess.run([sys.executable, "-c", child % sys.argv[1]], timeout=20).returncode)
"""


def test_hold_under_a_wrapper_holding_the_lock_does_not_wait(tmp_path):
    out = subprocess.run(
        [sys.executable, "-c", HOLD_UNDER, str(tmp_path / "kb.lock")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert out.stdout == "in\n", out.stderr
