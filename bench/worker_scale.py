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
from contextlib import closing
from pathlib import Path

from load_test import annotate, level

from lince.corpus.aida import read_aida
from lince.index.memindex import MemIndex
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


def stop(process) -> None:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def require_shared_index(kb_path: Path) -> None:
    path = Path(f"{kb_path}.index")
    try:
        with closing(KnowledgeBase(kb_path, read_only=True)) as kb:
            snapshot = MemIndex.load(path, kb.fingerprint(), mmap=True)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"cannot open shared index at {path}: {exc}") from exc
    if snapshot is None:
        raise RuntimeError(f"shared index at {path} is missing or stale")


def run_count(workers: int, texts, log: Path, minimum: int) -> dict:
    free = [memory_free()]
    if free[0] < 2 * minimum:
        raise RuntimeError(f"worker sweep preflight had only {free[0]}% free memory")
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
    initial_load = os.getloadavg()
    t0 = time.perf_counter()
    with log.open("w") as logs:
        process = subprocess.Popen(  # noqa: S603 (fixed server command with numeric arguments)
            cmd, env=env, stdout=logs, stderr=logs, start_new_session=True
        )
    ended = threading.Event()
    memory_failure: Exception | None = None

    def monitor() -> None:
        nonlocal memory_failure
        while not ended.wait(1):
            try:
                available = memory_free()
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                memory_failure = exc
            else:
                free.append(available)
                if available >= minimum:
                    continue
                memory_failure = RuntimeError(f"only {available}% free memory, need {minimum}%")
            stop(process)
            return

    watch = threading.Thread(target=monitor, daemon=True)
    watch.start()
    try:
        while log.read_text().count("Application startup complete.") < workers:
            if process.poll() is not None or time.perf_counter() - t0 > 90:
                raise RuntimeError(f"{workers} workers failed startup; see {log}")
            time.sleep(0.1)
        startup = time.perf_counter() - t0
        url = f"http://127.0.0.1:{port}"
        asyncio.run(level(url, texts[:32], min(workers * 4, 16)))
        runs = []
        answers = None
        for concurrency in (1, 4, 16):
            row, found = asyncio.run(level(url, texts, concurrency))
            if answers is not None:
                assert answers == found, "worker responses changed with request concurrency"
            answers = found
            runs.append(row)
    finally:
        ended.set()
        watch.join()
        stop(process)
        if memory_failure is not None:
            raise RuntimeError(
                f"worker sweep stopped by memory monitor: {memory_failure}"
            ) from memory_failure
    digest = hashlib.sha256(json.dumps(answers, separators=(",", ":")).encode()).hexdigest()
    return {
        "workers": workers,
        "startup_s": startup,
        "preflight_loadavg": initial_load,
        "preflight_memory_free_pct": free[0],
        "min_memory_free_pct": min(free),
        "threshold_pct": minimum,
        "answers_sha256": digest,
        "levels": runs,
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
