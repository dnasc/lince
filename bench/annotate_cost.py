"""What `lince annotate` costs end to end on config D, heap or mapped KB (#188, #208).

    uv run python bench/annotate_cost.py --out bench/results/annotate_cost.json
    uv run python bench/annotate_cost.py --modes heap,mmap_ballast --rounds 4 \
        --out bench/results/annotate_mmap.json

The data is the main checkout's ``data/`` (``--root`` names another). For each round, corpus
and KB mode (``heap``: the index loaded into memory, the default of ``lince annotate``;
``mmap``: index, CSR and dense vectors mapped, as ``lince annotate --mmap``; ``mmap_ballast``:
mapped, with ``--ballast-mib`` of random bytes held by helper processes of at most 2 GiB, so
the system has about as much free memory as during a heap run) a fresh child process calls the
real ``annotate_corpus`` with the Rust engine and records

* wall seconds of the call, the setup before the loop (corpus hash, KB load, engine build) and
  the streaming loop;
* the loop split into engine (``RustEngine.predict``), table (``predictions_table``),
  Parquet write (``ParquetWriter.write_table`` and ``close``) and the rest (corpus reading);
* peak RSS (``ru_maxrss``) and peak physical footprint, after the KB load and at the end;
* user and system CPU seconds and major / minor page faults of the child (``getrusage``);
* the lowest and mean system free memory (``memory_pressure``) and the mean one-minute load
  average during the run, sampled once a second;
* a digest of the predicted URIs, equal across modes and rounds.

The bench never changes ``src``: it wraps those functions in the child. ``annotate_corpus`` takes a
project directory and Wikidata5M has none, so the child passes a ``Project`` whose KB is
``data/kb/wd5m.duckdb`` and whose settings come from the config D card, as ``serve --model-card``.

Corpora: AIDA testb repeated ``--testb-repeat`` times (long news documents, ids made unique) and
``--synth-docs`` short documents of 2-8 AIDA train mentions joined by filler words (seed 0).
The parent holds the KB lock for the whole run, checks ``memory_pressure`` before each child and
stops a child when free memory falls to ``--min-free-pct``.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import random
import resource
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from worker_scale import memory_free

from kb_lock import hold, lock_path, main_checkout

KB_PATH = "data/kb/wd5m.duckdb"
CARD = "data/kb/ranker_combo_D_s0.cbm.json"
MODEL_DIR = "data/raw/models/potion-base-8M"
MODES = ("heap", "mmap", "mmap_ballast")
FILLER = ("said", "and", "met", "visited", "against", "with", "after", "in", "from", "beat")


class RusageInfoV4(ctypes.Structure):
    # Darwin <sys/resource.h>, RUSAGE_INFO_V4: 16 uuid bytes then 35 uint64 counters.
    _fields_ = [("uuid", ctypes.c_uint8 * 16), *((f"f{i}", ctypes.c_uint64) for i in range(35))]


def memory_now() -> dict:
    """RSS now, peak RSS and peak physical footprint of this process, in MiB."""
    usage = RusageInfoV4()
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    lib.proc_pid_rusage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(usage)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage")
    mib = 1 << 20
    return {
        "rss_mib": round(usage.f6 / mib),
        "footprint_mib": round(usage.f7 / mib),
        # ru_maxrss is in bytes on macOS
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / mib),
        "peak_footprint_mib": round(usage.f28 / mib),
    }


def write_testb(path: Path, repeat: int) -> dict:
    from lince.corpus.aida import read_aida
    from lince.corpus.format import write_jsonl

    docs = read_aida("testb")
    out = (type(d)(f"{d.id}#{r}", d.text, d.mentions) for r in range(repeat) for d in docs)
    n = write_jsonl(out, path)
    return {"docs": n, "mentions": repeat * sum(len(d.mentions) for d in docs)}


def write_synth(path: Path, n_docs: int, seed: int = 0) -> dict:
    from lince.core.document import Document, Mention
    from lince.corpus.aida import read_aida
    from lince.corpus.format import write_jsonl

    pool = [m for d in read_aida("train") for m in d.mentions]
    rng = random.Random(seed)

    def doc(k: int) -> Document:
        text, ms = "", []
        for m in rng.sample(pool, rng.randint(2, 8)):
            text += f"{rng.choice(FILLER)} "
            ms.append(Mention(len(text), len(text) + len(m.surface), m.surface, m.gold, m.tag))
            text += f"{m.surface} "
        return Document(f"s{k}", text.rstrip() + ".", ms)

    docs = [doc(k) for k in range(n_docs)]
    write_jsonl(docs, path)
    return {"docs": n_docs, "mentions": sum(len(d.mentions) for d in docs)}


class Clock:
    def __init__(self) -> None:
        self.s: dict[str, float] = {}
        self.calls: dict[str, int] = {}

    def wrap(self, name: str, fn):
        def timed(*a, **kw):
            t = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                self.s[name] = self.s.get(name, 0.0) + time.perf_counter() - t
                self.calls[name] = self.calls.get(name, 0) + 1

        return timed


def card_project(mode: str, clock: Clock, marks: dict):
    """A ``Project`` over the Wikidata5M KB with config D's card settings."""
    from types import SimpleNamespace

    from lince.artefacts.patches import attach
    from lince.index.dense import set_mmap
    from lince.kb.adapters import WIKIDATA
    from lince.kb.store import KnowledgeBase
    from lince.project.project import Project
    from lince.ranking.modelcard import serving_settings

    mapped = mode.startswith("mmap")
    set_mmap(mapped)

    class CardProject(Project):
        def __init__(self) -> None:
            self.root = Path.cwd()
            self.config = SimpleNamespace(encoder=SimpleNamespace(model=None))

        def kb(self, read_only=True, load_index=True, mmap=False, lock_timeout=0.0):
            t = time.perf_counter()
            kb = attach(KnowledgeBase(KB_PATH, WIKIDATA, read_only=read_only))
            if load_index:
                assert mmap == mapped, "annotate_corpus did not follow set_mmap"
                kb.load_index(mmap=mmap)
            clock.s["kb_load"] = time.perf_counter() - t
            marks["after_kb_load"] = memory_now()
            return kb

        def settings(self, profile="fast", **overrides):
            return serving_settings(CARD, ".")

    return CardProject()


def child(args) -> None:
    import pyarrow.parquet as pq

    from lince.engines import annotate as ann

    clock, marks = Clock(), {"start": memory_now()}
    proj = card_project(args.mode, clock, marks)
    build = ann.make_rust_engine
    ann.make_rust_engine = clock.wrap("engine_build", build)
    ann.RustEngine.predict = clock.wrap("predict", ann.RustEngine.predict)
    ann.predictions_table = clock.wrap("table", ann.predictions_table)
    pq.ParquetWriter.write_table = clock.wrap("write", pq.ParquetWriter.write_table)
    pq.ParquetWriter.close = clock.wrap("write_close", pq.ParquetWriter.close)
    out = Path(args.out_dir)
    shutil.rmtree(out, ignore_errors=True)
    t = time.perf_counter()
    summary = ann.annotate_corpus(
        proj,
        args.corpus,
        out,
        profile="fast",
        engine="rust",
        model_dir=MODEL_DIR,
        log=lambda _: None,
    )
    wall = time.perf_counter() - t
    marks["end"] = memory_now()
    ru = resource.getrusage(resource.RUSAGE_SELF)
    cpu = {
        "user_s": round(ru.ru_utime, 1),
        "sys_s": round(ru.ru_stime, 1),
        "major_faults": ru.ru_majflt,
        "minor_faults": ru.ru_minflt,
    }
    digest = hashlib.sha256()
    for part in sorted(out.glob("part-*.parquet")):
        for row in pq.read_table(part, columns=["id", "mentions"]).to_pylist():
            digest.update(json.dumps([row["id"], [m["uri"] for m in row["mentions"]]]).encode())
    shutil.rmtree(out)
    print(
        json.dumps(
            split(clock, wall, summary)
            | {"memory": marks, "cpu": cpu, "uris_sha256": digest.hexdigest()}
        )
    )


def split(clock: Clock, wall: float, summary: dict) -> dict:
    s = clock.s
    # VersionedEngine builds eagerly in open_engine, before the loop's clock starts; a second
    # build would mean a rebuild inside the loop, which the split below does not separate.
    assert clock.calls.get("engine_build") == 1, clock.calls
    loop = summary["seconds"]
    write = s.get("write", 0.0) + s.get("write_close", 0.0)
    parts = {"engine": s["predict"], "table": s["table"], "write": write}
    parts["other"] = loop - sum(parts.values())
    return {
        "engine_name": summary["engine"],
        "docs": summary["docs"],
        "mentions": summary["mentions"],
        "wall_s": round(wall, 3),
        "setup_s": round(wall - loop, 3),
        "kb_load_s": round(s["kb_load"], 3),
        "engine_build_s": round(s["engine_build"], 3),
        "loop_s": loop,
        "docs_per_s_loop": summary["docs_per_s"],
        "docs_per_s_wall": round(summary["docs"] / wall, 1),
        "loop_split_s": {k: round(v, 3) for k, v in parts.items()},
        "loop_split_pct": {k: round(100 * v / loop, 1) for k, v in parts.items()},
        "table_plus_write_pct_of_loop": round(100 * (s["table"] + write) / loop, 1),
        "table_plus_write_pct_of_wall": round(100 * (s["table"] + write) / wall, 1),
        "calls": clock.calls,
    }


def hold_ballast(mib: int) -> None:
    """Hold ``mib`` MiB of random bytes until stdin closes (random so the compressor cannot shrink it)."""
    import numpy as np

    data = np.random.default_rng(0).integers(0, 256, mib << 20, dtype=np.uint8)
    print("ready", flush=True)
    sys.stdin.read()
    del data


def start_ballast(mib: int) -> list[subprocess.Popen]:
    """Processes of at most 2 GiB each that together hold ``mib`` MiB, started and filled."""
    procs = []
    while mib > 0:
        part = min(mib, 2048)
        cmd = [sys.executable, __file__, "--hold-mib", str(part)]
        procs.append(
            subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)  # noqa: S603 (own script)
        )
        mib -= part
    for p in procs:
        assert p.stdout is not None and p.stdout.readline().strip() == "ready"
    return procs


def stop_ballast(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        p.communicate()


def run_child(cmd: list[str], minimum: int) -> tuple[dict, dict]:
    """Run one child; stop it when free memory reaches ``minimum`` percent.

    Also returns the system during the run: lowest and mean free memory and the mean one-minute
    load average (other work on the host slows a child without touching its CPU seconds).
    """
    free = [memory_free()]
    load = [os.getloadavg()[0]]
    if free[0] < 2 * minimum:
        raise RuntimeError(f"preflight: only {free[0]}% free memory, need {2 * minimum}%")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)  # noqa: S603 (own script)
    stopped: list[str] = []

    def watch() -> None:
        while proc.poll() is None:
            free.append(memory_free())
            load.append(os.getloadavg()[0])
            if free[-1] <= minimum:
                stopped.append(f"free memory fell to {free[-1]}%")
                proc.kill()
                return
            time.sleep(1)

    w = threading.Thread(target=watch, daemon=True)
    w.start()
    out, _ = proc.communicate()
    w.join()
    if stopped or proc.returncode != 0:
        raise RuntimeError(stopped[0] if stopped else f"child exited {proc.returncode}")
    system = {
        "min_free_pct": min(free),
        "mean_free_pct": round(sum(free) / len(free), 1),
        "mean_load_1m": round(sum(load) / len(load), 1),
    }
    return json.loads(out.strip().splitlines()[-1]), system


def metadata() -> dict:
    from contextlib import closing

    from lince.kb.store import KnowledgeBase

    with closing(KnowledgeBase(KB_PATH, read_only=True)) as kb:
        fingerprint = kb.fingerprint()
    here = Path(__file__).resolve().parent

    def git(*cmd: str) -> str:
        return subprocess.run(  # noqa: S603 (fixed git queries)
            ["git", "-C", str(here), *cmd], capture_output=True, text=True, check=True
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "worktree_dirty": bool(git("status", "--porcelain")),
        "kb": KB_PATH,
        "kb_fingerprint": fingerprint,
        "card": CARD,
        "card_sha256": hashlib.sha256(Path(CARD).read_bytes()).hexdigest(),
        "host": {
            "machine": platform.machine(),
            "macos": platform.mac_ver()[0],
            "cpus": os.cpu_count(),
            "python": platform.python_version(),
        },
        "annotate_defaults": {
            "batch_size": 256,
            "threads": os.cpu_count(),
            "partition_rows": 100_000,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=False)
    ap.add_argument("--lock", type=Path, default=lock_path())
    ap.add_argument(
        "--root", type=Path, default=None, help="checkout holding data/ (default: main)"
    )
    ap.add_argument("--work", type=Path, default=Path(".tmp/annotate_cost"))
    ap.add_argument("--testb-repeat", type=int, default=100)
    ap.add_argument("--synth-docs", type=int, default=200_000)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--modes", default="heap,mmap", help=f"comma-separated, of {', '.join(MODES)}")
    ap.add_argument(
        "--ballast-mib",
        type=int,
        default=4900,
        help="memory held next to an mmap_ballast run (default: heap minus mmap peak footprint, #207)",
    )
    ap.add_argument("--min-free-pct", type=int, default=15)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--hold-mib", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--mode", choices=MODES)
    ap.add_argument("--corpus")
    ap.add_argument("--out-dir")
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    if args.hold_mib:
        hold_ballast(args.hold_mib)
        return
    if args.child:
        child(args)
        return
    if args.out is None:
        ap.error("--out is required")
    modes = args.modes.split(",")
    if not modes or set(modes) - set(MODES):
        ap.error(f"--modes takes {', '.join(MODES)}")
    args.out, args.work = args.out.resolve(), args.work.resolve()
    os.chdir(args.root or main_checkout())
    args.work.mkdir(parents=True, exist_ok=True)
    corpora = {
        f"testb_x{args.testb_repeat}": (args.work / "testb.jsonl", write_testb, args.testb_repeat),
        f"synth_{args.synth_docs}": (args.work / "synth.jsonl", write_synth, args.synth_docs),
    }
    report: dict = {"corpora": {}, "runs": []}
    for name, (path, make, size) in corpora.items():
        report["corpora"][name] = make(path, size)
    with hold(args.lock):
        report["meta"] = metadata() | {"modes": modes, "ballast_mib": args.ballast_mib}
        for r in range(args.rounds):
            order = modes if r % 2 == 0 else modes[::-1]
            for name, (path, _, _) in corpora.items():
                for mode in order:
                    cmd = [sys.executable, __file__, "--child", "--mode", mode]
                    cmd += ["--corpus", str(path), "--out-dir", str(args.work / "out")]
                    ballast = start_ballast(args.ballast_mib if mode == "mmap_ballast" else 0)
                    try:
                        row, system = run_child(cmd, args.min_free_pct)
                    finally:
                        stop_ballast(ballast)
                    run = {"round": r, "corpus": name, "mode": mode, **system, **row}
                    report["runs"].append(run)
                    args.out.write_text(json.dumps(report, indent=1) + "\n")
                    print(name, mode, r, row["wall_s"], row["cpu"], system, flush=True)
    digests = {(x["corpus"], x["uris_sha256"]) for x in report["runs"]}
    assert len(digests) == len(corpora), f"predictions differ across modes or rounds: {digests}"


if __name__ == "__main__":
    main()
