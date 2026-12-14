"""Measure a single shared, mapped KB at one, two and four HTTP worker processes."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from load_test import annotate, level

from lince.corpus.aida import read_aida
from lince.index.memindex import MemIndex
from lince.kb.ingest import load_graph_snapshot
from lince.kb.store import KnowledgeBase

KB_PATH = Path("data/kb/wd5m.duckdb")


def memory_free() -> int:
    report = subprocess.run(
        ["memory_pressure", "-Q"], capture_output=True, text=True, check=True, timeout=5
    ).stdout
    m = re.search(r"System-wide memory free percentage: (\d+)%", report)
    if m is None:
        raise RuntimeError("memory_pressure did not report the available memory")
    return int(m[1])


def listen_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _signal_group(pid: int, sig: int) -> bool:
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        return False
    return True


def stop(process) -> None:
    # The workers can outlive the supervisor.
    _signal_group(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + 15
    while True:
        process.poll()
        if not _signal_group(process.pid, 0):
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _signal_group(process.pid, signal.SIGKILL)
            break
        time.sleep(min(0.1, remaining))
    process.wait(timeout=15)


def require_shared_index(kb_path: Path) -> None:
    snapshots = (
        ("shared index", Path(f"{kb_path}.index"), MemIndex.load),
        ("shared graph", Path(f"{kb_path}.csr"), load_graph_snapshot),
    )
    with closing(KnowledgeBase(kb_path, read_only=True)) as kb:
        fingerprint = kb.fingerprint()
        for name, path, load in snapshots:
            try:
                snapshot = load(path, fingerprint, mmap=True)
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"cannot open {name} at {path}: {exc}") from exc
            if snapshot is None:
                raise RuntimeError(f"{name} at {path} is missing or stale")


def measure_levels(url: str, texts: list[str], workers: int) -> tuple[list[dict], str]:
    asyncio.run(level(url, texts[:32], min(workers * 4, 16)))
    runs = []
    answers = None
    for concurrency in (1, 4, 16):
        row, found = asyncio.run(level(url, texts, concurrency))
        if answers is not None:
            assert answers == found, "worker responses changed with request concurrency"
        answers = found
        runs.append(row)
    digest = hashlib.sha256(json.dumps(answers, separators=(",", ":")).encode()).hexdigest()
    return runs, digest


def run_count(workers: int, texts, log: Path, minimum: int) -> dict:
    port = listen_port()
    cmd = [
        sys.executable,
        "-m",
        "lince.cli.main",
        "--kb",
        str(KB_PATH),
        "--wikidata",
        "serve",
        "--model-card",
        "data/kb/ranker_combo_D_s0.cbm.json",
        "--workers",
        str(workers),
        "--mmap",
        "--threads-per-worker",
        "1",
        "--port",
        str(port),
    ]
    env = dict(
        os.environ,
        LINCE_BATCH_ENGINE="python",
        LINCE_PREDICT_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        HF_HUB_OFFLINE="1",
    )

    def measure() -> dict:
        runs, digest = measure_levels(f"http://127.0.0.1:{port}", texts, workers)
        return {"answers_sha256": digest, "levels": runs}

    return run_server(workers, cmd, env, log, minimum, measure)


class WorkerMemoryError(RuntimeError):
    def __init__(self, detail: str, minimum: int, observed: int):
        super().__init__(detail)
        self.threshold_pct = minimum
        self.observed_pct = observed


def run_server(
    workers: int,
    cmd: list[str],
    env: dict[str, str],
    log: Path,
    minimum: int,
    measure: Callable[[], dict],
    *,
    preflight: int | None = None,
) -> dict:
    free = [memory_free()]
    if free[0] < (preflight if preflight is not None else 2 * minimum) or free[0] <= minimum:
        raise WorkerMemoryError(
            f"worker sweep preflight had only {free[0]}% free memory", minimum, free[0]
        )
    initial_load = os.getloadavg()
    t0 = time.perf_counter()
    with log.open("w") as logs:
        process = subprocess.Popen(  # noqa: S603 (fixed server command with numeric arguments)
            cmd, env=env, stdout=logs, stderr=logs, start_new_session=True
        )
    ended = threading.Event()
    memory_failure: Exception | None = None
    cleanup_failure: Exception | None = None

    def monitor() -> None:
        nonlocal cleanup_failure, memory_failure
        while not ended.wait(1):
            try:
                available = memory_free()
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                memory_failure = exc
            else:
                free.append(available)
                if available > minimum:
                    continue
                memory_failure = RuntimeError(f"only {available}% free memory, need {minimum}%")
            try:
                stop(process)
            except (OSError, subprocess.SubprocessError) as exc:
                cleanup_failure = exc
            return

    watch = threading.Thread(target=monitor, daemon=True)
    watch.start()
    try:
        while log.read_text().count("Application startup complete.") < workers:
            if process.poll() is not None or time.perf_counter() - t0 > 90:
                raise RuntimeError(f"{workers} workers failed startup; see {log}")
            time.sleep(0.1)
        startup = time.perf_counter() - t0
        measurements = measure()
    finally:
        ended.set()
        watch.join()
        if memory_failure is None:
            stop(process)
        else:
            cleanup = f". Could not stop workers: {cleanup_failure}" if cleanup_failure else ""
            raise WorkerMemoryError(
                f"worker sweep stopped by memory monitor: {memory_failure}{cleanup}",
                minimum,
                min(free),
            ) from memory_failure
    return {
        "workers": workers,
        "startup_s": startup,
        "preflight_loadavg": initial_load,
        "preflight_memory_free_pct": free[0],
        "min_memory_free_pct": min(free),
        "threshold_pct": minimum,
        **measurements,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--orders", default="1,2,4;4,2,1")
    parser.add_argument("--min-free-pct", default=20, type=int)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    docs = [annotate(d) for d in read_aida("testb")]
    measurements = []
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for trial, order in enumerate(args.orders.split(";"), start=1):
            for workers in map(int, order.split(",")):
                try:
                    require_shared_index(KB_PATH)
                    result = run_count(
                        workers,
                        docs,
                        args.out.parent / f"workers-{trial}-{workers}.log",
                        args.min_free_pct,
                    )
                except Exception as exc:
                    measurements.append({"round": trial, "workers": workers, "stop": str(exc)})
                    args.out.write_text(json.dumps(measurements, indent=2) + "\n")
                    raise
                measurements.append({"round": trial, **result})
                assert result["answers_sha256"] == measurements[0]["answers_sha256"]
                args.out.write_text(json.dumps(measurements, indent=2) + "\n")
                print(trial, workers, result, flush=True)
                time.sleep(2)


if __name__ == "__main__":
    main()
