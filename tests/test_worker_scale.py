import asyncio
import importlib
import json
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


@pytest.mark.parametrize("existing", ["missing", "stale", "incomplete"])
def test_worker_sweep_rejects_invalid_snapshot_before_launch(
    worker_scale, monkeypatch, tmp_path, existing
):
    kb = make_kb(tmp_path, index=existing != "missing")
    kb.close()
    cache = Path(kb.path + ".index")
    if existing == "stale":
        (cache / "fingerprint.json").write_text("{}")
    if existing == "incomplete":
        (cache / "l_text.arrow").unlink()

    def unexpected_start(*_args):
        pytest.fail("started workers without a shared index")

    out = tmp_path / "runs.json"
    monkeypatch.setattr(
        sys, "argv", ["worker_scale", "--out", str(out), "--lock", str(tmp_path / "kb.lock")]
    )
    monkeypatch.setattr(worker_scale, "KB_PATH", Path(kb.path), raising=False)
    monkeypatch.setattr(worker_scale, "read_aida", lambda _: [])
    monkeypatch.setattr(worker_scale, "run_count", unexpected_start)
    with pytest.raises(RuntimeError, match="shared index"):
        worker_scale.main()

    [trial] = json.loads(out.read_text())
    assert "shared index" in trial["stop"]


def test_worker_sweep_accepts_current_snapshot(worker_scale, tmp_path):
    kb = make_kb(tmp_path)
    kb.close()
    worker_scale.require_shared_index(Path(kb.path))


@pytest.mark.parametrize("sample", [RuntimeError("memory probe broke"), 15])
def test_worker_sweep_rejects_failed_memory_monitor(worker_scale, monkeypatch, tmp_path, sample):
    sampled = threading.Event()
    stopped = threading.Event()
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
    monkeypatch.setattr(worker_scale, "stop", lambda _: stopped.set())

    with pytest.raises(RuntimeError, match="memory"):
        worker_scale.run_count(1, [], tmp_path / "workers.log", minimum=20)
    assert stopped.is_set()
