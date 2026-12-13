import asyncio
import importlib
import json
import signal
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_kb_delta import make_kb


@pytest.fixture
def worker_scale(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    return importlib.import_module("worker_scale")


@pytest.mark.parametrize(
    ("suffix", "existing", "expected"),
    [
        (".index", "missing", "shared index"),
        (".index", "stale", "shared index"),
        (".index", "incomplete", "shared index"),
        (".csr", "missing", "shared graph"),
        (".csr", "stale", "shared graph"),
        (".csr", "incomplete", "shared graph"),
    ],
)
def test_worker_sweep_rejects_invalid_snapshot_before_launch(
    worker_scale, monkeypatch, tmp_path, suffix, existing, expected
):
    kb = make_kb(tmp_path)
    kb.close()
    cache = Path(kb.path + suffix)
    if existing == "missing":
        (cache / "fingerprint.json").unlink()
    if existing == "stale":
        (cache / "fingerprint.json").write_text("{}")
    if existing == "incomplete":
        (cache / ("l_text.arrow" if suffix == ".index" else "indices.npy")).unlink()

    def unexpected_start(*_args):
        pytest.fail("started workers without a shared index")

    out = tmp_path / "runs.json"
    monkeypatch.setattr(
        sys, "argv", ["worker_scale", "--out", str(out), "--lock", str(tmp_path / "kb.lock")]
    )
    monkeypatch.setattr(worker_scale, "KB_PATH", Path(kb.path), raising=False)
    monkeypatch.setattr(worker_scale, "read_aida", lambda _: [])
    monkeypatch.setattr(worker_scale, "run_count", unexpected_start)
    with pytest.raises(RuntimeError, match=expected):
        worker_scale.main()

    [trial] = json.loads(out.read_text())
    assert expected in trial["stop"]


def test_worker_sweep_accepts_current_snapshot(worker_scale, tmp_path):
    kb = make_kb(tmp_path)
    kb.close()
    worker_scale.require_shared_index(Path(kb.path))


def test_worker_sweep_terminates_group_after_supervisor_exits(worker_scale, monkeypatch):
    signals = []
    waits = []
    ticks = iter([0.0, 15.0])
    leader = SimpleNamespace(pid=123, poll=lambda: 0, wait=lambda timeout: waits.append(timeout))
    monkeypatch.setattr(worker_scale.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    monkeypatch.setattr(worker_scale, "time", SimpleNamespace(monotonic=lambda: next(ticks)))

    worker_scale.stop(leader)

    assert signals == [(123, signal.SIGTERM), (123, 0), (123, signal.SIGKILL)]
    assert waits == [15]


@pytest.mark.parametrize("sample", [RuntimeError("memory probe broke"), 15])
def test_worker_sweep_rejects_failed_memory_monitor(worker_scale, monkeypatch, tmp_path, sample):
    sampled = threading.Event()
    stops = []
    samples = iter([80, sample])

    def memory_free():
        available = next(samples)
        if available == 80:
            return available
        sampled.set()
        if isinstance(available, RuntimeError):
            raise available
        return available

    def popen(_cmd, *, stdout, **_kwargs):
        stdout.write("Application startup complete.\n")
        stdout.flush()
        return SimpleNamespace(poll=lambda: None)

    async def level(*_args):
        assert await asyncio.to_thread(sampled.wait, 3)
        return {}, []

    monkeypatch.setattr(worker_scale, "memory_free", memory_free)
    monkeypatch.setattr(worker_scale, "listen_port", lambda: 8000)
    monkeypatch.setattr(worker_scale.subprocess, "Popen", popen)
    monkeypatch.setattr(worker_scale, "level", level)
    monkeypatch.setattr(worker_scale, "stop", stops.append)

    with pytest.raises(RuntimeError, match="memory"):
        worker_scale.run_count(1, [], tmp_path / "workers.log", minimum=20)
    assert len(stops) == 1
