import asyncio
import importlib
import json
import os
import shutil
import signal
import subprocess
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
    monkeypatch.setattr(worker_scale, "run_metadata", lambda _args: {})
    monkeypatch.setattr(worker_scale, "run_count", unexpected_start)
    with pytest.raises(RuntimeError, match=expected):
        worker_scale.main()

    [trial] = json.loads(out.read_text())["runs"]
    assert expected in trial["stop"]


def test_worker_sweep_accepts_current_snapshot(worker_scale, tmp_path):
    kb = make_kb(tmp_path)
    kb.close()
    worker_scale.require_shared_index(Path(kb.path))


def test_worker_sweep_terminates_group_after_supervisor_exits(worker_scale, monkeypatch):
    signals = []
    waits = []
    ticks = iter([0.0, 15.0])

    def killpg(pid, sig):
        signals.append((pid, sig))
        if len(signals) == 4:
            raise ProcessLookupError

    leader = SimpleNamespace(pid=123, poll=lambda: 0, wait=lambda timeout: waits.append(timeout))
    monkeypatch.setattr(worker_scale.os, "killpg", killpg)
    monkeypatch.setattr(
        worker_scale,
        "time",
        SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _s: None),
    )

    worker_scale.stop(leader)

    assert signals == [(123, signal.SIGTERM), (123, 0), (123, signal.SIGKILL), (123, 0)]
    assert waits == [15]


@pytest.mark.parametrize("survives_kill", [False, True])
def test_worker_sweep_waits_while_the_group_refuses_signals(
    worker_scale, monkeypatch, survives_kill
):
    eperm = PermissionError(1, "exiting")
    if survives_kill:
        answers = iter([None, eperm, None, eperm])
        ticks = iter([0.0, 15.0])
    else:
        answers = iter([None, eperm, ProcessLookupError()])
        ticks = iter([0.0, 1.0])
    signals = []

    def killpg(pid, sig):
        signals.append(sig)
        answer = next(answers)
        if answer is not None:
            raise answer

    leader = SimpleNamespace(pid=123, poll=lambda: 0, wait=lambda timeout: None)
    monkeypatch.setattr(worker_scale.os, "killpg", killpg)
    monkeypatch.setattr(
        worker_scale,
        "time",
        SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _s: None),
    )

    if survives_kill:
        with pytest.raises(ChildProcessError, match="survived SIGKILL"):
            worker_scale.stop(leader)
        assert signals == [signal.SIGTERM, 0, signal.SIGKILL, 0]
    else:
        worker_scale.stop(leader)
        assert signals == [signal.SIGTERM, 0, 0]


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
        return SimpleNamespace(pid=os.getpid(), poll=lambda: None)

    async def level(*_args):
        assert await asyncio.to_thread(sampled.wait, 3)
        return {}, []

    monkeypatch.setattr(worker_scale, "memory_free", memory_free)
    monkeypatch.setattr(worker_scale, "listen_port", lambda: 8000)
    monkeypatch.setattr(worker_scale.subprocess, "Popen", popen)
    monkeypatch.setattr(worker_scale, "level", level)
    monkeypatch.setattr(worker_scale, "shared_files", lambda _kb: set())
    monkeypatch.setattr(worker_scale, "stop", stops.append)

    with pytest.raises(RuntimeError, match="memory"):
        worker_scale.run_count(1, [], tmp_path / "workers.log", minimum=20)
    assert len(stops) == 1


HOLD_SNAPSHOTS = """
import sys
from contextlib import closing
from pathlib import Path

from lince.index.memindex import MemIndex
from lince.kb.ingest import load_graph_snapshot
from lince.kb.store import KnowledgeBase

kb, mmap = Path(sys.argv[1]), sys.argv[2] == "1"
with closing(KnowledgeBase(kb, read_only=True)) as store:
    fp = store.fingerprint()
held = MemIndex.load(Path(f"{kb}.index"), fp, mmap), load_graph_snapshot(Path(f"{kb}.csr"), fp, mmap)
print("ready", flush=True)
sys.stdin.read()
"""


@pytest.mark.skipif(shutil.which("lsof") is None, reason="needs lsof")
@pytest.mark.parametrize("mmap", [True, False])
def test_worker_sweep_proves_each_worker_maps_the_shared_snapshots(worker_scale, tmp_path, mmap):
    kb = make_kb(tmp_path)
    kb.close()
    expected = worker_scale.shared_files(Path(kb.path))
    assert any(f.endswith("l_text.arrow") for f in expected)
    assert any(f.endswith("indices.npy") for f in expected)
    child = subprocess.Popen(  # noqa: S603 (fixed interpreter and script)
        [sys.executable, "-c", HOLD_SNAPSHOTS, kb.path, "1" if mmap else "0"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "ready"
        if mmap:
            [row] = worker_scale.prove_shared([child.pid], expected)
            assert row["pid"] == child.pid
            assert row["mapped_shared_files"] == len(expected)
            assert row["cpu_s"] > 0
        else:
            with pytest.raises(RuntimeError, match="does not map"):
                worker_scale.prove_shared([child.pid], expected)
    finally:
        child.communicate("", timeout=30)


def test_worker_sweep_finds_the_spawned_workers(worker_scale, monkeypatch):
    table = "\n".join(
        [
            "   10     1 python -m lince.cli.main serve --workers 2",
            "   11    10 python -c from multiprocessing.spawn import spawn_main; spawn_main()",
            "   12    10 python -c from multiprocessing.resource_tracker import main;main(6)",
            "   13     9 python -c from multiprocessing.spawn import spawn_main; spawn_main()",
            "   14    10 python -c from multiprocessing.spawn import spawn_main; spawn_main()",
        ]
    )
    monkeypatch.setattr(
        worker_scale.subprocess, "run", lambda *_a, **_k: SimpleNamespace(stdout=table)
    )
    assert worker_scale.worker_pids(10, 1) == [10]
    assert worker_scale.worker_pids(10, 2) == [11, 14]
    with pytest.raises(RuntimeError, match="expected 4 workers"):
        worker_scale.worker_pids(10, 4)


def test_worker_sweep_records_commit_kb_and_host(worker_scale, monkeypatch, tmp_path):
    kb = make_kb(tmp_path)
    fingerprint = kb.fingerprint()
    kb.close()
    card = tmp_path / "card.json"
    card.write_text("{}")
    monkeypatch.setattr(worker_scale, "KB_PATH", Path(kb.path))
    monkeypatch.setattr(worker_scale, "CARD", card)

    meta = worker_scale.run_metadata(SimpleNamespace(orders="1;2", min_free_pct=20))

    assert len(meta["commit"]) == 40
    assert meta["kb_fingerprint"] == fingerprint
    assert meta["card_sha256"] == "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
    assert meta["host"]["memory_bytes"] > 0
    assert len(meta["loadavg_start"]) == 3
    assert meta["stop_when_free_pct_at_or_below"] == 20


def test_worker_sweep_writes_runs_with_metadata(worker_scale, monkeypatch, tmp_path):
    out = tmp_path / "runs.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["worker_scale", "--out", str(out), "--lock", str(tmp_path / "kb.lock"), "--orders", "1,2"],
    )
    monkeypatch.setattr(worker_scale, "read_aida", lambda _: [])
    monkeypatch.setattr(worker_scale, "require_shared_index", lambda _kb: None)
    monkeypatch.setattr(worker_scale, "run_metadata", lambda _args: {"commit": "c"})
    monkeypatch.setattr(
        worker_scale, "run_count", lambda workers, *_a: {"workers": workers, "answers_sha256": "h"}
    )
    monkeypatch.setattr(worker_scale.time, "sleep", lambda _s: None)

    worker_scale.main()

    report = json.loads(out.read_text())
    assert report["meta"]["commit"] == "c"
    assert len(report["meta"]["loadavg_end"]) == 3
    assert [(r["round"], r["workers"]) for r in report["runs"]] == [(1, 1), (1, 2)]
