"""Measure a seeded synthetic KG in isolated phases; see bench/results/synth_scale.md."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import resource
import shutil
import statistics
import sys
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.kb_lock import lock_path  # noqa: E402
from bench.synth import (  # noqa: E402
    ENTITY,
    LABEL,
    RDF_TYPE,
    RELATION,
    TYPE,
    Generator,
    Parameters,
    generate,
    triple,
)

BASE = Parameters(seed=17, entities=1000000, topics=2048, alias_sizes=(5,), docs_per_split=120)
VARIANTS = {
    "base": {},
    "high-degree": {"relations": (("related", 1.3),)},
    "high-ambiguity": {"alias_sizes": (20,)},
}


def parameters(entities: int, variant: str) -> Parameters:
    return replace(
        BASE, entities=entities, topics=min(BASE.topics, entities // 2), **VARIANTS[variant]
    )


def rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else 1024 * value


def emit(root: Path, params: Parameters) -> dict:
    generate(root, params)
    return {"graph_bytes": (root / "graph.nt").stat().st_size}


def build(root: Path) -> dict:
    from lince.project.builder import build_project

    project, _ = build_project(root / "config.yaml", out=root / "project", only=["coarse_types"])
    kb = project.kb(load_index=True)
    try:
        _ = kb.graph
        db = project.kb_path
        return {
            "db_bytes": db.stat().st_size,
            "index_and_graph_bytes": sum(
                f.stat().st_size for f in db.parent.rglob("*") if f.is_file() and f != db
            ),
            "project_bytes": sum(f.stat().st_size for f in project.root.rglob("*") if f.is_file()),
            "stats": kb.stats(),
        }
    finally:
        kb.close()


def train(root: Path) -> dict:
    from lince.project.project import Project
    from lince.project.training import train_project

    project = Project.open(root / "project")
    return train_project(
        project,
        root / "train.jsonl",
        root / "dev.jsonl",
        use=(),
        iterations=80,
        prior_folds=1,
        threads=2,
        seed=BASE.seed,
    )


def prior(root: Path, keep: Path | None) -> dict:
    """``lince prior`` with the train split; ``keep`` receives prior.parquet and the pem table.

    ``merge_s`` and ``merge_peak_rss_bytes`` stop at the end of ``load_prior``, before
    ``build_prior`` reloads the index, so they measure the merge alone."""
    from lince.project import training
    from lince.project.project import Project

    marks: dict = {}
    load_prior = training.load_prior

    def timed(*args, **kwargs):
        t = time.perf_counter()
        result = load_prior(*args, **kwargs)
        marks.update(merge_s=time.perf_counter() - t, merge_peak_rss_bytes=rss_bytes())
        return result

    training.load_prior = timed
    project = Project.open(root / "project")
    out = training.build_prior(project, [root / "train.jsonl"])
    if keep is not None:
        keep.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project.path("prior") / "prior.parquet", keep / "prior.parquet")
        kb = project.kb(load_index=False)
        try:
            kb.con.execute(f"COPY pem TO '{(keep / 'pem.parquet').as_posix()}' (FORMAT parquet)")  # noqa: S608 (our path)
        finally:
            kb.close()
    return {"prior": out["summary"], "stats": out["stats"], **marks}


def batch_request(client, body) -> dict:
    reply = client.post("/disambiguate/batch", json=body).raise_for_status().json()
    if len(reply["results"]) != len(body["documents"]) or any(
        "entities" not in row for row in reply["results"]
    ):
        raise RuntimeError(f"Rust batch returned document errors: {reply}")
    return reply


def latency(call, docs) -> dict:
    durations = []
    for doc in docs:
        start = time.perf_counter()
        call(doc)
        durations.append(1000 * (time.perf_counter() - start))
    return {
        "p50_ms": statistics.median(durations),
        "p95_ms": statistics.quantiles(durations, n=20, method="inclusive")[18],
    }


def serve(root: Path, mmap: bool) -> dict:
    from bench.batch_throughput import annotate
    from fastapi.testclient import TestClient

    from lince.core.env import AnnotationEnv
    from lince.corpus.format import read_corpus
    from lince.project.project import Project
    from lince.serving.api import create_app, prewarm_mapped, project_batch_engine

    docs = [annotate(d) for d in read_corpus(root / "test.jsonl")]
    start = time.perf_counter()
    project = Project.open(root / "project")
    kb = project.kb(mmap=mmap)
    try:
        dis = project.disambiguator(kb, "fast")
        if mmap:
            prewarm_mapped(kb, dis.s)
        limits = AnnotationEnv(batch_engine="rust", batch_threads=1)
        engine = project_batch_engine(project, kb, "fast", dis.s, limits=limits)
        app = create_app(kb, disambiguator=dis, writable=False, batch_engine=engine, limits=limits)
        with TestClient(app) as client:
            startup = time.perf_counter() - start
            startup_rss = rss_bytes()
            batches = [
                {"documents": [{"text": s} for s in docs[i : i + 32]]}
                for i in range(0, len(docs), 32)
            ]
            start = time.perf_counter()
            first_reply = batch_request(client, batches[0])
            cold = time.perf_counter() - start
            python_latency = latency(
                lambda doc: client.post("/disambiguate", json={"text": doc}).raise_for_status(),
                docs,
            )
            rust_latency = latency(
                lambda doc: batch_request(client, {"documents": [{"text": doc}]}), docs
            )
            rates = []
            for _ in range(3):
                start = time.perf_counter()
                for body in batches:
                    batch_request(client, body)
                rates.append(len(docs) / (time.perf_counter() - start))
        return {
            "startup_s": startup,
            "startup_peak_rss_bytes": startup_rss,
            "first_batch_s": cold,
            "kb_version": first_reply["kb_version"],
            "single_python": python_latency,
            "single_rust": rust_latency,
            "batch_docs_per_s": rates,
            "docs": len(docs),
            "threads": 1,
            "batch_size": 32,
        }
    finally:
        kb.close()


def delta_files(root: Path, params: Parameters, count: int, start: int = 0):
    generator = Generator(params)
    additions, removals = root / "added.nt", root / "removed.nt"
    predicate = RELATION + params.relations[0][0]
    with additions.open("w") as added, removals.open("w") as removed:
        for i in range(start, start + count):
            entity = i + params.entities
            added.write(triple(f"{ENTITY}{entity}", LABEL, json.dumps(f"New entity {entity}")))
            added.write(triple(f"{ENTITY}{entity}", RDF_TYPE, f"<{TYPE}PERMember>"))
            added.write(triple(f"{ENTITY}{entity}", predicate, f"<{ENTITY}{i}>"))
            removed.write(
                triple(f"{ENTITY}{i}", predicate, f"<{ENTITY}{generator.neighbours(i, 0)[0]}>")
            )
    return additions, removals


def delta(root: Path, params: Parameters, *, components: bool = False) -> dict:
    from lince.engines.annotate import make_rust_engine
    from lince.engines.rust import VersionedEngine
    from lince.project.project import Project

    proj = Project.open(root / "project")
    kb = proj.kb(read_only=False)
    results = []
    try:
        engine = VersionedEngine(
            kb, lambda: make_rust_engine(proj, kb, proj.settings("fast"), None), lazy=True
        )
        then = time.perf_counter()
        engine.get()
        engine_startup_s = time.perf_counter() - then
        refresher = proj.refresher()
        for i, n in enumerate((10, 1000, 20000)):
            start = sum((10, 1000, 20000)[:i])
            size = min(n, params.entities - start)
            if size <= 0:
                break
            added, removed = delta_files(root, params, size, start)
            refresh_s = 0.0

            def refresh(*args):
                nonlocal refresh_s
                then = time.perf_counter()
                out = refresher(*args)
                refresh_s = time.perf_counter() - then
                return out

            then = time.perf_counter()
            outcome = kb.apply_delta([added], [removed], refresher=refresh)
            elapsed = time.perf_counter() - then
            assert outcome["refresh"]["mode"] == "incremental", outcome
            then = time.perf_counter()
            engine.get()
            row = {
                "size": size,
                "apply_excluding_refresh_s": elapsed - refresh_s,
                "refresh_s": refresh_s,
                "engine_pickup_s": time.perf_counter() - then,
                "outcome": outcome,
            }
            if components:
                timings = {}
                kb._deg_version = None
                for name, fn in (
                    ("index_merge_s", kb.index.merged),
                    ("graph_patch_s", kb.graph.csr_arrays),
                    ("in_degree_s", kb.in_degree),
                ):
                    start_component = time.perf_counter()
                    fn()
                    timings[name] = time.perf_counter() - start_component
                row.update(timings)
            results.append(row)
    finally:
        kb.close()
    return {"engine_startup_s": engine_startup_s, "deltas": results}


def configure_duckdb(memory: str, threads: int, temp: str) -> None:
    import duckdb

    connect = duckdb.connect
    defaults = {"threads": str(threads), "memory_limit": memory, "max_temp_directory_size": temp}

    def bounded(*args, config=None, **kwargs):
        return connect(*args, config=defaults | (config or {}), **kwargs)

    duckdb.connect = bounded


def monitor_resources(path: Path, out: Path, metadata: dict, started: float, disk: dict) -> None:
    cap = metadata["max_rss_gib"]
    reserve = metadata["min_free_gib"]
    while True:
        rss = rss_bytes()
        free = shutil.disk_usage(path).free
        disk["minimum_free_disk_bytes"] = min(disk["minimum_free_disk_bytes"], free)
        reason = None
        if cap is not None and rss >= cap * 2**30:
            reason = "peak RSS limit"
        elif reserve is not None and free < reserve * 2**30:
            reason = "free disk floor"
        if reason:
            result = (
                metadata
                | disk
                | {
                    "stop_reason": reason,
                    "elapsed_s": time.perf_counter() - started,
                    "peak_rss_bytes": rss,
                }
            )
            stopped = out.with_suffix(".stopped.json")
            stopped.write_text(json.dumps(result, indent=2) + "\n")
            print(f"Stopped on {reason}; see {stopped}", flush=True)
            os._exit(75)
        time.sleep(0.1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("generate", "build", "prior", "train", "heap", "mmap", "delta")
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--entities", required=True, type=int)
    parser.add_argument("--variant", choices=VARIANTS, default="base")
    parser.add_argument("--lock", type=Path, default=lock_path(), help="shared KB lock")
    parser.add_argument("--json", required=True, type=Path)
    parser.add_argument("--duckdb-memory", help="DuckDB memory limit per connection, e.g. 5GB")
    parser.add_argument("--duckdb-threads", type=int, default=2)
    parser.add_argument("--duckdb-temp", default="15GB")
    parser.add_argument("--max-rss-gib", type=float, help="stop the phase if peak RSS reaches this")
    parser.add_argument("--min-free-gib", type=float, help="stop below this much free disk space")
    parser.add_argument("--keep-prior", type=Path, help="prior phase: copy its outputs here")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    for name in ("max_rss_gib", "min_free_gib"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.duckdb_memory:
        configure_duckdb(args.duckdb_memory, args.duckdb_threads, args.duckdb_temp)
    params = parameters(args.entities, args.variant)
    actions = {
        "generate": lambda: emit(args.root, params),
        "build": lambda: build(args.root),
        "prior": lambda: prior(args.root, args.keep_prior),
        "train": lambda: train(args.root),
        "heap": lambda: serve(args.root, False),
        "mmap": lambda: serve(args.root, True),
        "delta": lambda: delta(args.root, params),
    }
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        start = time.perf_counter()
        metadata = {
            "phase": args.phase,
            "params": asdict(params),
            "variant": args.variant,
            "duckdb_memory": args.duckdb_memory,
            "duckdb_threads": args.duckdb_threads if args.duckdb_memory else None,
            "duckdb_temp": args.duckdb_temp if args.duckdb_memory else None,
            "max_rss_gib": args.max_rss_gib,
            "min_free_gib": args.min_free_gib,
        }
        source = args.root.resolve()
        disk_path = next(path for path in (source, *source.parents) if path.exists())
        free = shutil.disk_usage(disk_path).free
        disk = {"initial_free_disk_bytes": free, "minimum_free_disk_bytes": free}
        threading.Thread(
            target=monitor_resources,
            args=(disk_path, args.json, metadata, start, disk),
            daemon=True,
        ).start()
        try:
            result = actions[args.phase]()
        except Exception as exc:
            failed = args.json.with_suffix(".failed.json")
            failed.write_text(
                json.dumps(
                    metadata
                    | disk
                    | {
                        "stop_reason": type(exc).__name__,
                        "error": str(exc),
                        "elapsed_s": time.perf_counter() - start,
                        "peak_rss_bytes": rss_bytes(),
                    },
                    indent=2,
                )
                + "\n"
            )
            raise
        result.update(
            **metadata,
            **disk,
            elapsed_s=time.perf_counter() - start,
            peak_rss_bytes=rss_bytes(),
        )
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
