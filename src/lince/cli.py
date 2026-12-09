"""Command line: ingest, disambiguate, apply deltas, compact, serve; project build / prior / train / evaluate.

Two ways to point at a knowledge base: ``--kb FILE`` (a DuckDB file, explicit flags as before) or
``--project DIR --profile classic|fast|quality`` (a directory made by ``lince build``; the
profile picks settings and artefacts, explicit flags still override it).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

from .adapters import WIKIDATA, wikidata5m
from .disambiguate import Disambiguator, Settings
from .kb import ALT, LABEL, Config, KnowledgeBase
from .nif import Document
from .project import ARTEFACTS, PROFILE_NAMES, Project

# defaults of the ranking flags; the flags themselves default to "not given" so that a project
# profile can tell an explicit flag from a default
_RANK_DEFAULTS = {
    "algorithm": "hits",
    "max_depth": 2,
    "max_out_degree": None,
    "partial_names_k": 0,
    "prior_k": 0,
    "model": None,
}
_RANK_TO_SETTING = {"model": "model_path"}


def _kb(args, read_only=False) -> KnowledgeBase:
    if getattr(args, "project", None):
        return Project.open(args.project).kb(read_only=read_only, load_index=False)
    if not args.kb:
        raise SystemExit("error: give --kb FILE or --project DIR")
    return KnowledgeBase(args.kb, WIKIDATA if args.wikidata else Config(), read_only=read_only)


def _settings(args) -> Settings:
    g = lambda k: getattr(args, k, _RANK_DEFAULTS[k])
    return Settings(
        algorithm=g("algorithm"),
        max_depth=g("max_depth"),
        partial_names_k=g("partial_names_k"),
        prior_k=g("prior_k"),
        max_out_degree=g("max_out_degree"),
        model_path=g("model"),
        fuzzy_kind=LABEL if args.wikidata else ALT,
        common_entities=args.wikidata,
    )


def _overrides(args) -> dict:
    """Explicitly given ranking flags as Settings fields (for a project profile)."""
    return {
        _RANK_TO_SETTING.get(k, k): getattr(args, k) for k in _RANK_DEFAULTS if hasattr(args, k)
    }


def _ranking_args(p: argparse.ArgumentParser) -> None:
    S = argparse.SUPPRESS
    p.add_argument(
        "--algorithm",
        default=S,
        choices=["hits", "pagerank", "coherence", "prior", "hybrid", "ranker"],
    )
    p.add_argument("--max-depth", type=int, default=S)
    p.add_argument("--max-out-degree", type=int, default=S, help="hub cap in BFS (ranker: 200)")
    p.add_argument("--partial-names-k", type=int, default=S)
    p.add_argument(
        "--prior-k", type=int, default=S, help="add top-k candidates by p(e|m) (ranker: 30)"
    )
    p.add_argument("--model", default=S, help="CatBoost model for --algorithm ranker")


def _project_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--project", default=argparse.SUPPRESS, help="project directory made by `lince build`"
    )
    p.add_argument(
        "--profile",
        default=argparse.SUPPRESS,
        choices=list(PROFILE_NAMES),
        help="classic (AGDISTIS, no training) | fast (trained ranker) | quality (fast + cross-encoder)",
    )


def _json(obj) -> None:
    print(json.dumps(obj, indent=1, ensure_ascii=False, default=str))


def main(argv: list[str] | None = None) -> None:
    from .project import ProjectError

    try:
        _main(argv)
    except ProjectError as exc:
        raise SystemExit(f"error: {exc}") from exc


def _main(argv: list[str] | None = None) -> None:  # noqa: PLR0915
    ap = argparse.ArgumentParser(prog="lince")
    ap.add_argument("--kb", default=None, help="DuckDB file (or use --project)")
    ap.add_argument("--wikidata", action="store_true", help="Wikidata ids (Wikidata5M KBs)")
    ap.add_argument("--project", default=None, help="project directory made by `lince build`")
    ap.add_argument(
        "--profile",
        default="fast",
        choices=list(PROFILE_NAMES),
        help="with --project: classic | fast | quality (default fast)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser(
        "build", help="build a project (KB + artefacts + manifest) from a config.yaml"
    )
    p.add_argument("config")
    p.add_argument("--out", default=None, help="project directory (default: config `output`)")
    p.add_argument("--force", action="store_true", help="rebuild even when inputs are unchanged")
    p.add_argument(
        "--only", default=None, help="comma-separated artefacts: " + ", ".join(ARTEFACTS)
    )

    p = sub.add_parser(
        "prior",
        help="p(e|m) from aliases + annotated corpora (JSONL or Parquet; editorial links, tags)",
    )
    p.add_argument("project_dir")
    p.add_argument("corpora", nargs="*", help="JSONL / Parquet corpora (none: aliases only)")
    p.add_argument("--alias-weight", type=float, default=None)

    p = sub.add_parser(
        "train",
        help="train the prune model and the ranker on an annotated corpus (JSONL or Parquet)",
    )
    p.add_argument("project_dir")
    p.add_argument("train")
    p.add_argument(
        "--dev", default=None, help="JSONL for early stopping (default: every 5th training doc)"
    )
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument(
        "--loss", default=None, choices=["YetiRank", "Logloss", "PairLogit", "QuerySoftMax"]
    )
    p.add_argument(
        "--prior-folds",
        type=int,
        default=None,
        help="cross-fit the prior when built from the training data",
    )
    p.add_argument("--threads", type=int, default=None)

    p = sub.add_parser(
        "evaluate", help="accuracy of profiles on an annotated corpus (JSONL or Parquet)"
    )
    p.add_argument("project_dir")
    p.add_argument("corpus")
    p.add_argument("--profiles", default="classic,fast", help="comma-separated profiles to compare")

    p = sub.add_parser(
        "annotate",
        help="batch-link pre-marked mentions (JSONL or Parquet) into partitioned Parquet",
    )
    p.add_argument(
        "input",
        help="annotated corpus: .jsonl, .jsonl.gz, .parquet or a directory of Parquet files",
    )
    p.add_argument("output_dir", help="directory for part-00000.parquet, ...")
    p.add_argument(
        "--batch-size", type=int, default=256, help="documents per engine call (default 256)"
    )
    p.add_argument("--threads", type=int, default=None, help="worker threads (default: all cores)")
    p.add_argument(
        "--partition-rows",
        type=int,
        default=100_000,
        help="documents per output part (default 100000)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="keep the parts already written (same input and settings)",
    )
    p.add_argument(
        "--engine",
        choices=["auto", "rust", "python"],
        default="auto",
        help="auto: Rust when the profile and KB allow it, else Python",
    )
    p.add_argument(
        "--model-dir",
        default=None,
        help="local model2vec directory (Rust engine with a dense stage)",
    )
    p.add_argument(
        "--no-text", action="store_true", help="leave the document text out of the output"
    )

    p = sub.add_parser(
        "refresh",
        help="after a delta: refresh the derived artefacts of the touched entities (incremental)",
    )
    p.add_argument("project_dir")
    p.add_argument("--compact", action="store_true", help="also fold the delta into the CSR first")
    p.add_argument(
        "--full",
        action="store_true",
        help="rebuild dense, FastRP, graph aux and types from the whole KB (retrain the ranker after)",
    )
    p.add_argument(
        "--full-threshold",
        type=float,
        default=None,
        help="rebuild fully once this share of entities was touched since the last full build (0.05)",
    )

    p = sub.add_parser("info", help="manifest summary and readiness of each profile")
    p.add_argument("project_dir")

    p = sub.add_parser(
        "convert", help="convert a benchmark corpus (or any corpus file) to JSONL or Parquet"
    )
    p.add_argument("source", choices=["aida", "nif", "corpus"])
    p.add_argument(
        "input", help="aida: split (train|testa|testb); nif: Turtle file; corpus: JSONL / Parquet"
    )
    p.add_argument(
        "output", help="format by extension: .parquet, otherwise JSONL (.jsonl, .jsonl.gz)"
    )
    p.add_argument("--root", default="data/corpus/aida", help="aida: folder with the parquet files")

    p = sub.add_parser("ingest", help="build a KB from N-Triples (or Wikidata5M with --wd5m)")
    p.add_argument("files", nargs="*")
    p.add_argument("--wd5m", help="Wikidata5M folder with alias/ and triples/")

    p = sub.add_parser("disambiguate", help="text with <entity>…</entity> marks (or - for stdin)")
    p.add_argument("text")
    _ranking_args(p)
    _project_args(p)

    p = sub.add_parser("delta", help="apply N-Triples of added/removed triples as a new version")
    p.add_argument("--add", nargs="*", default=[])
    p.add_argument("--remove", nargs="*", default=[])
    p.add_argument("--note", default="")
    p.add_argument(
        "--refresh",
        action="store_true",
        help="with --project: refresh the derived artefacts of the touched entities too",
    )

    p = sub.add_parser(
        "pem", help="load a mention prior p(e|m) from parquet (mention, qid, count|p)"
    )
    p.add_argument("parquet")

    p = sub.add_parser(
        "experiment",
        help="run a declarative ablation (experiments/<name>.yaml) -> one results table",
    )
    p.add_argument("file")
    p.add_argument(
        "--select-only", action="store_true", help="skip the report splits while iterating"
    )
    p.add_argument(
        "--no-cache", action="store_true", help="ignore the feature cache and finished runs"
    )
    p.add_argument("--seeds", default=None, help="comma-separated, overrides the YAML")
    p.add_argument("--out", default=None, help="results directory (default experiments/<name>/)")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print the resolved variants and columns; no KB, no training",
    )

    p = sub.add_parser(
        "features", help="write the feature-group registry as JSON (for other engines)"
    )
    p.add_argument("--out", default="features.json")
    p.add_argument(
        "--card", default=None, help="model path: also list that model's active groups and columns"
    )

    sub.add_parser("compact", help="rebuild the CSR from the edges table")
    sub.add_parser("stats")

    p = sub.add_parser("serve", help="HTTP API (needs the 'api' extra)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    _ranking_args(p)
    _project_args(p)
    p.add_argument("--no-index", action="store_true", help="serve lookups from DuckDB SQL")
    p.add_argument(
        "--workers", type=int, default=1, help="worker processes (read-only, each loads the index)"
    )
    p.add_argument(
        "--mmap",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="memory-map index/dense/graph files and prewarm the page cache so workers "
        "share one copy (default: on when --workers > 1, else off)",
    )
    p.add_argument(
        "--serialize", action="store_true", help="one request at a time (load-test baseline)"
    )
    p.add_argument(
        "--threads-per-worker",
        type=int,
        default=None,
        help="cap library thread pools (BLAS, OpenMP, rayon, CatBoost) per process "
        "(default: 1 when --workers > 1)",
    )
    p.add_argument("--dense", default=None, help="dense index dir")
    p.add_argument("--dense-k", type=int, default=0)
    p.add_argument("--kge", default=None, help="graph embedding dir")
    p.add_argument(
        "--writable",
        action="store_true",
        help="enable /kb/delta (and /kb/compact with one worker). One worker holds the "
        "DuckDB file read-write; with --workers > 1 each delta opens it briefly and every "
        "worker follows the new version",
    )

    args = ap.parse_args(argv)
    if args.cmd in ("experiment", "features"):
        _experiment_command(args)
        return
    if args.cmd in (
        "build",
        "prior",
        "train",
        "evaluate",
        "annotate",
        "refresh",
        "info",
        "convert",
    ):
        _project_command(args)
        return
    if args.project and args.wikidata:
        raise SystemExit(
            "error: --wikidata applies to --kb files; a project carries its own namespaces"
        )
    if args.cmd == "ingest":
        kb = _kb(args)
        if args.wd5m:
            root = Path(args.wd5m)
            out = kb.ingest_query(
                wikidata5m(
                    root / "alias/wikidata5m_entity.txt", sorted((root / "triples").glob("*.txt"))
                )
            )
        else:
            out = kb.ingest(args.files)
        print(json.dumps(out, indent=1))
    elif args.cmd == "disambiguate":
        text = sys.stdin.read() if args.text == "-" else args.text
        kb = _kb(args, read_only=True)
        if args.project:
            kb.load_index()
            dis = Project.open(args.project).disambiguator(kb, args.profile, **_overrides(args))
        else:
            dis = Disambiguator(kb, _settings(args))
        results, trace = dis.run(Document.from_annotated(text))
        print(
            json.dumps(
                {
                    "kb_version": trace.kb_version,
                    "entities": [
                        {
                            "surface": r.mention.surface,
                            "start": r.mention.start,
                            "uri": r.uri,
                            "score": round(r.score, 6),
                            "candidates": len(r.candidates),
                        }
                        for r in results
                    ],
                    "ms": round(trace.ms_candidates + trace.ms_graph + trace.ms_rank, 2),
                },
                indent=1,
                ensure_ascii=False,
            )
        )
    elif args.cmd == "delta":
        refresher = None
        if args.refresh:
            if not args.project:
                raise SystemExit("error: --refresh needs --project DIR")
            refresher = Project.open(args.project).refresher()
        kb = _kb(args)
        print(
            json.dumps(
                kb.apply_delta(args.add, args.remove, args.note, refresher=refresher), indent=1
            )
        )
    elif args.cmd == "pem":
        print(json.dumps(_kb(args).load_pem(args.parquet), indent=1))
    elif args.cmd == "compact":
        print(json.dumps(_kb(args).compact(), indent=1))
    elif args.cmd == "stats":
        print(json.dumps(_kb(args, read_only=True).stats(), indent=1))
    elif args.cmd == "serve":
        import uvicorn

        from .api import create_app

        settings = _settings(args)
        if args.dense:
            settings = dataclasses.replace(
                settings, dense_path=args.dense, dense_k=args.dense_k, dense_pool=5000
            )
        if args.kge:
            settings = dataclasses.replace(settings, kge_path=args.kge)
        mmap = args.mmap if args.mmap is not None else args.workers > 1
        if args.project:
            _serve_project(args, mmap)
            return
        if mmap:
            from .dense import set_mmap

            set_mmap(True)
        if args.workers > 1:
            if args.serialize or args.no_index:
                raise SystemExit("--workers > 1 needs the in-memory index")
            t = str(args.threads_per_worker or 1)
            # children inherit these before importing numpy/catboost/model2vec
            os.environ.update(
                OMP_NUM_THREADS=t,
                OPENBLAS_NUM_THREADS=t,
                VECLIB_MAXIMUM_THREADS=t,
                MKL_NUM_THREADS=t,
                RAYON_NUM_THREADS=t,
                LINCE_PREDICT_THREADS=t,
            )
            os.environ.update(
                LINCE_KB=args.kb,
                LINCE_WIKIDATA="1" if args.wikidata else "0",
                LINCE_MMAP="1" if mmap else "0",
                LINCE_WRITABLE="1" if args.writable else "0",
                LINCE_SETTINGS=json.dumps(dataclasses.asdict(settings)),
            )
            uvicorn.run(
                "lince.api:app_from_env",
                factory=True,
                workers=args.workers,
                host=args.host,
                port=args.port,
            )
            return
        kb = _kb(args, read_only=not args.writable)
        if not args.no_index:
            kb.load_index(mmap=mmap)
        if mmap:
            from .api import prewarm_mapped

            prewarm_mapped(kb, settings)
        uvicorn.run(
            create_app(kb, settings, writable=args.writable, serialize=args.serialize),
            host=args.host,
            port=args.port,
        )


def _experiment_command(args) -> None:
    from . import features

    if args.cmd == "features":
        s = None
        if args.card:
            from .experiment import base_settings

            s = base_settings({"card": args.card})
        print(features.write_json(args.out, s))
        return
    from .experiment import load_experiment, run_experiment

    exp = load_experiment(args.file)
    if args.dry_run:
        for v in exp.variants:
            note = f" (no-op: same as {v.noop_of})" if v.noop_of else ""
            print(f"{v.name}: {len(v.columns)} features, extraction group {v.extraction}{note}")
        return
    seeds = [int(x) for x in args.seeds.split(",") if x] if args.seeds else None
    run_experiment(
        exp,
        select_only=args.select_only,
        use_cache=not args.no_cache,
        seeds=seeds,
        out_dir=args.out,
    )


def _serve_project(args, mmap: bool) -> None:
    import uvicorn

    from .api import create_app, prewarm_mapped

    over = _overrides(args)
    if args.dense:
        over.update(dense_path=args.dense, dense_k=args.dense_k, dense_pool=5000)
    if args.kge:
        over["kge_path"] = args.kge
    proj = Project.open(args.project)
    if args.workers > 1:
        if args.serialize or args.no_index:
            raise SystemExit("--workers > 1 needs the in-memory index")
        proj.settings(args.profile, **over)  # fail early with a readable message
        t = str(args.threads_per_worker or 1)
        os.environ.update(
            OMP_NUM_THREADS=t,
            OPENBLAS_NUM_THREADS=t,
            VECLIB_MAXIMUM_THREADS=t,
            MKL_NUM_THREADS=t,
            RAYON_NUM_THREADS=t,
            LINCE_PREDICT_THREADS=t,
            LINCE_PROJECT=str(proj.root),
            LINCE_PROFILE=args.profile,
            LINCE_MMAP="1" if mmap else "0",
            LINCE_WRITABLE="1" if args.writable else "0",
            LINCE_SETTINGS=json.dumps(over),
        )
        uvicorn.run(
            "lince.api:app_from_env",
            factory=True,
            workers=args.workers,
            host=args.host,
            port=args.port,
        )
        return
    if mmap:
        from .dense import set_mmap

        set_mmap(True)
    kb = proj.kb(read_only=not args.writable, load_index=not args.no_index, mmap=mmap)
    dis = proj.disambiguator(kb, args.profile, **over)
    if mmap:
        prewarm_mapped(kb, dis.s)
    uvicorn.run(
        create_app(kb, writable=args.writable, serialize=args.serialize, disambiguator=dis),
        host=args.host,
        port=args.port,
    )


def _project_command(args) -> None:
    from .project import ConfigError, ProjectError, build_project

    log = lambda m: print(m, file=sys.stderr, flush=True)
    try:
        if args.cmd == "build":
            only = [x for x in args.only.split(",") if x] if args.only else None
            bad = [x for x in only or [] if x not in ARTEFACTS]
            if bad:
                raise SystemExit(
                    f"error: unknown artefact {bad}; choose from {', '.join(ARTEFACTS)}"
                )
            proj, steps = build_project(args.config, args.out, args.force, only, log=log)
            _json(
                {
                    "project": str(proj.root),
                    "steps": [dataclasses.asdict(x) for x in steps],
                    "profiles": proj.describe()["profiles"],
                }
            )
        elif args.cmd == "convert":
            from .corpus import aida_to_jsonl, corpus_to_corpus, nif_to_jsonl

            n = (
                aida_to_jsonl(args.input, args.output, args.root)
                if args.source == "aida"
                else nif_to_jsonl(args.input, args.output)
                if args.source == "nif"
                else corpus_to_corpus(args.input, args.output)
            )
            print(f"{n} documents -> {args.output}")
        elif args.cmd == "prior":
            from .training import build_prior

            _json(build_prior(Project.open(args.project_dir), args.corpora, args.alias_weight))
        elif args.cmd == "train":
            from .training import train_project

            _json(
                train_project(
                    Project.open(args.project_dir),
                    args.train,
                    args.dev,
                    log=log,
                    iterations=args.iterations,
                    loss=args.loss,
                    prior_folds=args.prior_folds,
                    threads=args.threads,
                )
            )
        elif args.cmd == "evaluate":
            from .training import evaluate_project

            proj = Project.open(args.project_dir)
            _json(
                {p: evaluate_project(proj, args.corpus, p) for p in args.profiles.split(",") if p}
            )
        elif args.cmd == "annotate":
            from .annotate import annotate_corpus

            if not args.project:
                raise SystemExit("error: annotate needs --project DIR")
            res = annotate_corpus(
                args.project,
                args.input,
                args.output_dir,
                args.profile,
                args.batch_size,
                args.threads,
                args.partition_rows,
                args.resume,
                args.engine,
                args.model_dir,
                not args.no_text,
                log=log,
            )
            _json(res)
            print(
                f"{res['docs']} docs, {res['mentions']} mentions in {res['seconds']} s: "
                f"{res['docs_per_s']} docs/s ({res['engine']} engine)"
            )
        elif args.cmd == "refresh":
            _json(
                Project.open(args.project_dir).refresh(
                    compact=args.compact, full=args.full, threshold=args.full_threshold, log=log
                )
            )
        elif args.cmd == "info":
            _json(Project.open(args.project_dir).describe())
    except (ConfigError, ProjectError) as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    main()
