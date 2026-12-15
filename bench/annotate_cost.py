"""What `lince annotate` costs end to end on config D, and how much of it is not the engine (#188).

    uv run python bench/annotate_cost.py --lock .tmp/kb.lock --out bench/results/annotate_cost.json

Run from the checkout that holds ``data/``. For each round, corpus and KB mode (``heap``: the
index loaded into memory, as ``lince annotate`` does today; ``mmap``: index, CSR and dense
vectors mapped, as ``lince serve --mmap``) a fresh child process calls the real
``annotate_corpus`` with the Rust engine and records

* wall seconds of the call, the setup before the loop (corpus hash, KB load, engine build) and
  the streaming loop;
* the loop split into engine (``RustEngine.predict``), table (``predictions_table``),
  Parquet write (``ParquetWriter.write_table`` and ``close``) and the rest (corpus reading);
* peak RSS (``ru_maxrss``) and peak physical footprint, after the KB load and at the end;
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
import fcntl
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

KB_PATH = "data/kb/wd5m.duckdb"
CARD = "data/kb/ranker_combo_D_s0.cbm.json"
MODEL_DIR = "data/raw/models/potion-base-8M"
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

    mapped = mode == "mmap"
    set_mmap(mapped)

    class CardProject(Project):
        def __init__(self) -> None:
            self.root = Path.cwd()
            self.config = SimpleNamespace(encoder=SimpleNamespace(model=None))

        def kb(self, read_only=True, load_index=True, mmap=False, lock_timeout=0.0):
            t = time.perf_counter()
            kb = attach(KnowledgeBase(KB_PATH, WIKIDATA, read_only=read_only))
            if load_index:
                kb.load_index(mmap=mapped)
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
    digest = hashlib.sha256()
    for part in sorted(out.glob("part-*.parquet")):
        for row in pq.read_table(part, columns=["id", "mentions"]).to_pylist():
            digest.update(json.dumps([row["id"], [m["uri"] for m in row["mentions"]]]).encode())
    shutil.rmtree(out)
    print(
        json.dumps(
            split(clock, wall, summary) | {"memory": marks, "uris_sha256": digest.hexdigest()}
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


def run_child(cmd: list[str], minimum: int) -> tuple[dict, int]:
    """Run one child; stop it when free memory reaches ``minimum`` percent."""
    free = [memory_free()]
    if free[0] < 2 * minimum:
        raise RuntimeError(f"preflight: only {free[0]}% free memory, need {2 * minimum}%")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)  # noqa: S603 (own script)
    stopped: list[str] = []

    def watch() -> None:
        while proc.poll() is None:
            free.append(memory_free())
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
    return json.loads(out.strip().splitlines()[-1]), min(free)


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=False)
    ap.add_argument("--lock", type=Path, default=os.environ.get("LINCE_KB_LOCK"))
    ap.add_argument("--work", type=Path, default=Path(".tmp/annotate_cost"))
    ap.add_argument("--testb-repeat", type=int, default=100)
    ap.add_argument("--synth-docs", type=int, default=200_000)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--min-free-pct", type=int, default=15)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--mode", choices=("heap", "mmap"))
    ap.add_argument("--corpus")
    ap.add_argument("--out-dir")
    args = ap.parse_args()
    if args.child:
        child(args)
        return
    if args.lock is None or args.out is None:
        ap.error("--out and --lock (or LINCE_KB_LOCK) are required")
    args.work.mkdir(parents=True, exist_ok=True)
    corpora = {
        f"testb_x{args.testb_repeat}": (args.work / "testb.jsonl", write_testb, args.testb_repeat),
        f"synth_{args.synth_docs}": (args.work / "synth.jsonl", write_synth, args.synth_docs),
    }
    report: dict = {"corpora": {}, "runs": []}
    for name, (path, make, size) in corpora.items():
        report["corpora"][name] = make(path, size)
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report["meta"] = metadata()
        for r in range(args.rounds):
            modes = ("heap", "mmap") if r % 2 == 0 else ("mmap", "heap")
            for name, (path, _, _) in corpora.items():
                for mode in modes:
                    cmd = [
                        sys.executable,
                        __file__,
                        "--child",
                        "--mode",
                        mode,
                        "--corpus",
                        str(path),
                    ]
                    cmd += ["--out-dir", str(args.work / "out")]
                    row, low = run_child(cmd, args.min_free_pct)
                    run = {"round": r, "corpus": name, "mode": mode, "min_free_pct": low, **row}
                    report["runs"].append(run)
                    args.out.write_text(json.dumps(report, indent=1) + "\n")
                    print(name, mode, r, row["wall_s"], row["loop_split_pct"], flush=True)
    digests = {(x["corpus"], x["uris_sha256"]) for x in report["runs"]}
    assert len(digests) == len(corpora), f"predictions differ across modes or rounds: {digests}"


if __name__ == "__main__":
    main()
