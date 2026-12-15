"""Measure a single shared, mapped KB at one, two and four HTTP worker processes."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import fcntl
import hashlib
import itertools
import json
import os
import platform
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

from kb_lock import lock_path
from lince.corpus.aida import read_aida
from lince.index.memindex import MemIndex
from lince.kb.ingest import load_graph_snapshot
from lince.kb.store import KnowledgeBase

KB_PATH = Path("data/kb/wd5m.duckdb")
CARD = Path("data/kb/ranker_combo_D_s0.cbm.json")
# #128: 32 shared requests left 4 workers at 19-26 docs/s with one client vs 45-48 with one worker.
WARMUP_PER_WORKER = 64


class MachTimebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


def _cpu_seconds(ticks: int) -> float:
    base = MachTimebase()
    ctypes.CDLL("/usr/lib/libSystem.dylib").mach_timebase_info(ctypes.byref(base))
    return ticks * base.numer / base.denom / 1e9


class RusageInfoV0(ctypes.Structure):
    # Darwin <sys/resource.h>, RUSAGE_INFO_V0. The kernel writes the entire struct.
    _fields_ = [
        ("uuid", ctypes.c_uint8 * 16),
        ("user_time", ctypes.c_uint64),
        ("system_time", ctypes.c_uint64),
        ("pkg_idle_wkups", ctypes.c_uint64),
        ("interrupt_wkups", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("wired_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("phys_footprint", ctypes.c_uint64),
        ("proc_start_abstime", ctypes.c_uint64),
        ("proc_exit_abstime", ctypes.c_uint64),
    ]


def worker_memory(pid: int) -> dict:
    usage = RusageInfoV0()
    proc_pid_rusage = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pid_rusage
    proc_pid_rusage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    proc_pid_rusage.restype = ctypes.c_int
    if proc_pid_rusage(pid, 0, ctypes.byref(usage)) != 0:
        error = ctypes.get_errno()
        raise OSError(error, f"worker {pid}: {os.strerror(error)}")
    return {
        "pid": pid,
        "rss_bytes": usage.resident_size,
        "physical_footprint_bytes": usage.phys_footprint,
        "start_abstime": usage.proc_start_abstime,
        "cpu_s": round(_cpu_seconds(usage.user_time + usage.system_time), 3),
    }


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
    except PermissionError:
        # macOS answers EPERM while the group's members are exiting.
        return True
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
            time.sleep(1)
            process.poll()
            if _signal_group(process.pid, 0):
                raise ChildProcessError(f"worker group {process.pid} survived SIGKILL")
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


def shared_files(kb_path: Path) -> set[str]:
    return {
        os.path.realpath(f)
        for suffix in (".index", ".csr")
        for f in Path(f"{kb_path}{suffix}").iterdir()
        if f.name != "fingerprint.json"
    }


def worker_pids(supervisor: int, workers: int) -> list[int]:
    if workers == 1:
        return [supervisor]
    table = subprocess.run(
        ["ps", "-A", "-o", "pid=,ppid=,command="], capture_output=True, text=True, check=True
    ).stdout
    pids = sorted(
        int(pid)
        for pid, ppid, command in (line.split(None, 2) for line in table.splitlines())
        if int(ppid) == supervisor and "spawn_main" in command
    )
    if len(pids) != workers:
        raise RuntimeError(f"expected {workers} workers under {supervisor}, found {pids}")
    return pids


def mapped_files(pid: int) -> set[str]:
    listing = subprocess.run(  # noqa: S603 (fixed command, numeric pid)
        ["lsof", "-n", "-P", "-a", "-p", str(pid), "-d", "txt", "-Fn"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return {os.path.realpath(line[1:]) for line in listing.splitlines() if line.startswith("n")}


def prove_shared(pids: list[int], expected: set[str]) -> list[dict]:
    """Each worker must map every file of the shared index and graph snapshots.

    #115: a worker that falls back to building its own index maps none of them."""
    rows = []
    for pid in pids:
        missing = expected - mapped_files(pid)
        if missing:
            raise RuntimeError(f"worker {pid} does not map {sorted(missing)}")
        rows.append({**worker_memory(pid), "mapped_shared_files": len(expected)})
    return rows


def measure_levels(url: str, texts: list[str], workers: int, pids: list[int]) -> dict:
    started = {pid: worker_memory(pid)["cpu_s"] for pid in pids}
    warmup = list(itertools.islice(itertools.cycle(texts), WARMUP_PER_WORKER * workers))
    asyncio.run(level(url, warmup, min(workers * 4, 16)))
    warmed = prove_shared(pids, shared_files(KB_PATH))
    for row in warmed:
        row["warmup_cpu_s"] = round(row["cpu_s"] - started[row["pid"]], 3)
    runs = []
    answers = None
    for concurrency in (1, 4, 16):
        before = os.getloadavg()
        row, found = asyncio.run(level(url, texts, concurrency))
        row.update(loadavg_before=before, loadavg_after=os.getloadavg())
        if answers is not None:
            assert answers == found, "worker responses changed with request concurrency"
        answers = found
        runs.append(row)
    digest = hashlib.sha256(json.dumps(answers, separators=(",", ":")).encode()).hexdigest()
    return {
        "warmup_requests": len(warmup),
        "workers_after_warmup": warmed,
        "workers_after_levels": [worker_memory(pid) for pid in pids],
        "answers_sha256": digest,
        "levels": runs,
    }


def run_count(
    workers: int, texts, log: Path, minimum: int, engine: str = "python", model_dir: str = ""
) -> dict:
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
        str(CARD),
        "--workers",
        str(workers),
        "--mmap",
        "--threads-per-worker",
        "1",
        "--port",
        str(port),
        *(["--model-dir", model_dir] if model_dir else []),
    ]
    env = dict(
        os.environ,
        LINCE_BATCH_ENGINE=engine,
        LINCE_PREDICT_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        HF_HUB_OFFLINE="1",
    )

    def measure(supervisor: int) -> dict:
        pids = worker_pids(supervisor, workers)
        return measure_levels(f"http://127.0.0.1:{port}", texts, workers, pids)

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
    measure: Callable[[int], dict],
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
        measurements = measure(process.pid)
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
        "loadavg_after": os.getloadavg(),
        "preflight_memory_free_pct": free[0],
        "min_memory_free_pct": min(free),
        "threshold_pct": minimum,
        **measurements,
    }


def run_metadata(args) -> dict:
    with closing(KnowledgeBase(KB_PATH, read_only=True)) as kb:
        fingerprint = kb.fingerprint()
    root = Path(__file__).resolve().parent

    def git(*cmd: str) -> str:
        return subprocess.run(  # noqa: S603 (fixed git queries)
            ["git", "-C", str(root), *cmd], capture_output=True, text=True, check=True
        ).stdout.strip()

    def sysctl(name: str) -> str:
        return subprocess.run(  # noqa: S603 (fixed sysctl names)
            ["sysctl", "-n", name], capture_output=True, text=True, check=True
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "worktree_dirty": bool(git("status", "--porcelain")),
        "kb": str(KB_PATH),
        "kb_fingerprint": fingerprint,
        "card": str(CARD),
        "card_sha256": hashlib.sha256(CARD.read_bytes()).hexdigest(),
        "host": {
            "machine": platform.machine(),
            "model": sysctl("hw.model"),
            "macos": platform.mac_ver()[0],
            "cpus": os.cpu_count(),
            "memory_bytes": int(sysctl("hw.memsize")),
            "python": platform.python_version(),
        },
        "loadavg_start": os.getloadavg(),
        "warmup_per_worker": WARMUP_PER_WORKER,
        "orders": args.orders,
        "engine": getattr(args, "engine", "python"),
        "model_dir": getattr(args, "model_dir", ""),
        "stop_when_free_pct_at_or_below": args.min_free_pct,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lock", type=Path, default=lock_path())
    parser.add_argument("--orders", default="1,2,4;4,2,1")
    parser.add_argument("--min-free-pct", default=20, type=int)
    # rust: every annotation route on the Rust engine (#181); config D's dense stage needs the
    # local model2vec directory
    parser.add_argument("--engine", default="python", choices=("python", "rust"))
    parser.add_argument("--model-dir", default="")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    docs = [annotate(d) for d in read_aida("testb")]
    measurements = []
    report: dict = {"runs": measurements}

    def write() -> None:
        args.out.write_text(json.dumps(report, indent=2) + "\n")

    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report["meta"] = run_metadata(args)
        for trial, order in enumerate(args.orders.split(";"), start=1):
            for workers in map(int, order.split(",")):
                try:
                    require_shared_index(KB_PATH)
                    result = run_count(
                        workers,
                        docs,
                        args.out.parent / f"workers-{trial}-{workers}.log",
                        args.min_free_pct,
                        args.engine,
                        args.model_dir,
                    )
                except Exception as exc:
                    measurements.append({"round": trial, "workers": workers, "stop": str(exc)})
                    write()
                    raise
                measurements.append({"round": trial, **result})
                assert result["answers_sha256"] == measurements[0]["answers_sha256"]
                report["meta"]["loadavg_end"] = os.getloadavg()
                write()
                print(trial, workers, result, flush=True)
                time.sleep(2)


if __name__ == "__main__":
    main()
