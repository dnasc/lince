"""The `lince` argument parser; each subcommand's `func` is its handler in `commands`."""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from lince.cli import commands as cmd
from lince.project.config import ARTEFACTS
from lince.project.project import PROFILE_NAMES

if TYPE_CHECKING:
    _Sub = argparse._SubParsersAction[argparse.ArgumentParser]


def _ranking_args(p: argparse.ArgumentParser) -> None:
    unset = argparse.SUPPRESS
    p.add_argument(
        "--algorithm",
        default=unset,
        choices=["hits", "pagerank", "coherence", "prior", "hybrid", "ranker"],
    )
    p.add_argument("--max-depth", type=int, default=unset)
    p.add_argument("--max-out-degree", type=int, default=unset, help="hub cap in BFS (ranker: 200)")
    p.add_argument("--partial-names-k", type=int, default=unset)
    p.add_argument(
        "--prior-k", type=int, default=unset, help="add top-k candidates by p(e|m) (ranker: 30)"
    )
    p.add_argument("--model", default=unset, help="CatBoost model for --algorithm ranker")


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


def _add_build_parsers(sub: _Sub) -> None:
    p = sub.add_parser(
        "build", help="build a project (KB + artefacts + manifest) from a config.yaml"
    )
    p.set_defaults(func=cmd.build)
    p.add_argument("config")
    p.add_argument("--out", default=None, help="project directory (default: config `output`)")
    p.add_argument("--force", action="store_true", help="rebuild even when inputs are unchanged")
    p.add_argument(
        "--only", default=None, help="comma-separated artefacts: " + ", ".join(ARTEFACTS)
    )
    p.add_argument("--json", action="store_true", help="print the full build report as JSON")

    p = sub.add_parser(
        "prior",
        help="p(e|m) from aliases + annotated corpora (JSONL or Parquet; editorial links, tags)",
    )
    p.set_defaults(func=cmd.prior)
    p.add_argument("project_dir")
    p.add_argument("corpora", nargs="*", help="JSONL / Parquet corpora (none: aliases only)")
    p.add_argument("--alias-weight", type=float, default=None)
    p.add_argument("--memory-limit", default="4GB", help="DuckDB memory_limit for the merge")
    p.add_argument("--json", action="store_true", help="print the full prior report as JSON")


def _add_train_parsers(sub: _Sub) -> None:
    p = sub.add_parser(
        "train",
        help="train the prune model and the ranker on an annotated corpus (JSONL or Parquet)",
    )
    p.set_defaults(func=cmd.train)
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
    p.add_argument(
        "--coref",
        action="store_true",
        default=None,
        help="fit the pairwise mention coreference model; it replaces the AGDISTIS name rewrite",
    )
    p.add_argument("--json", action="store_true", help="print the full training report as JSON")

    p = sub.add_parser(
        "evaluate", help="accuracy of profiles on an annotated corpus (JSONL or Parquet)"
    )
    p.set_defaults(func=cmd.evaluate)
    p.add_argument("project_dir")
    p.add_argument("corpus")
    p.add_argument("--profiles", default="classic,fast", help="comma-separated profiles to compare")


def _add_annotate_parser(sub: _Sub) -> None:
    p = sub.add_parser(
        "annotate",
        help="batch-link pre-marked mentions (JSONL or Parquet) into partitioned Parquet",
    )
    p.set_defaults(func=cmd.annotate)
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
    p.add_argument(
        "--mmap",
        action="store_true",
        help="memory-map index, graph and dense files instead of loading them (same predictions, "
        "a fraction of the memory; use it next to a served KB)",
    )


def _add_upkeep_parsers(sub: _Sub) -> None:
    p = sub.add_parser(
        "refresh",
        help="after a delta: refresh the derived artefacts of the touched entities (incremental)",
    )
    p.set_defaults(func=cmd.refresh)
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
    p.set_defaults(func=cmd.info)
    p.add_argument("project_dir")

    p = sub.add_parser(
        "convert", help="convert a benchmark corpus (or any corpus file) to JSONL or Parquet"
    )
    p.set_defaults(func=cmd.convert)
    p.add_argument("source", choices=["aida", "nif", "corpus"])
    p.add_argument(
        "input", help="aida: split (train|testa|testb); nif: Turtle file; corpus: JSONL / Parquet"
    )
    p.add_argument(
        "output", help="format by extension: .parquet, otherwise JSONL (.jsonl, .jsonl.gz)"
    )
    p.add_argument("--root", default="data/corpus/aida", help="aida: folder with the parquet files")


def _add_kb_parsers(sub: _Sub) -> None:
    p = sub.add_parser(
        "ingest",
        help="build a KB from N-Triples (or Wikidata5M with --wd5m, DBpedia with --dbpedia)",
    )
    p.set_defaults(func=cmd.ingest)
    p.add_argument("files", nargs="*")
    p.add_argument("--wd5m", help="Wikidata5M folder with alias/ and triples/")
    p.add_argument(
        "--dbpedia",
        help="folder with the DBpedia dump files (labels_en.nt.gz, ...): adds the altLabels of "
        "redirect and disambiguation pages",
    )
    p.add_argument("--memory-limit", help="DuckDB memory_limit, e.g. 5GB")
    p.add_argument("--threads", type=int, default=None, help="DuckDB threads (default: all cores)")
    p.add_argument(
        "--nt-parser",
        choices=("duckdb", "rust"),
        default="duckdb",
        help="N-Triples parser; rust stages the triples to Parquet first (same KB)",
    )

    p = sub.add_parser("disambiguate", help="link a /disambiguate JSON request (text, file or -)")
    p.set_defaults(func=cmd.disambiguate)
    p.add_argument("request")
    _ranking_args(p)
    _project_args(p)

    p = sub.add_parser("delta", help="apply N-Triples of added/removed triples as a new version")
    p.set_defaults(func=cmd.delta)
    p.add_argument("--add", nargs="*", default=[])
    p.add_argument("--remove", nargs="*", default=[])
    p.add_argument("--note", default="")
    p.add_argument(
        "--batch-id",
        default=None,
        help="apply once: a batch id already in the version log applies nothing and reports "
        "its original version with duplicate true",
    )
    p.add_argument(
        "--refresh",
        action="store_true",
        help="with --project: refresh the derived artefacts of the touched entities too",
    )

    p = sub.add_parser(
        "pem", help="load a mention prior p(e|m) from parquet (mention, qid, count|p)"
    )
    p.set_defaults(func=cmd.pem)
    p.add_argument("parquet")


def _add_experiment_parsers(sub: _Sub) -> None:
    p = sub.add_parser(
        "experiment",
        help="run a declarative ablation (experiments/<name>.yaml) -> one results table",
    )
    p.set_defaults(func=cmd.experiment)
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
    p.set_defaults(func=cmd.features)
    p.add_argument("--out", default="features.json")
    p.add_argument(
        "--card", default=None, help="model path: also list that model's active groups and columns"
    )


def _add_serve_parser(sub: _Sub) -> None:
    p = sub.add_parser("serve", help="HTTP API (needs the 'api' extra)")
    p.set_defaults(func=cmd.serve)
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
    _serve_artefact_args(p)


def _serve_artefact_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dense", default=None, help="dense index dir")
    p.add_argument("--dense-k", type=int, default=0)
    p.add_argument("--kge", default=None, help="graph embedding dir")
    p.add_argument(
        "--model-card",
        help="ranker sidecar .json with settings and artefact paths (read-only --kb serving)",
    )
    p.add_argument(
        "--model-dir",
        default=None,
        help="local model2vec directory: the Rust engine of /disambiguate/batch with a dense stage "
        "(with --project or --model-card)",
    )
    p.add_argument(
        "--card-root",
        default=None,
        help="directory the --model-card's relative artefact paths start from "
        "(default: the nearest of the card's directory and its parents that holds them)",
    )
    p.add_argument(
        "--allow-kb-mismatch",
        action="store_true",
        help="serve --model-card on a KB older than the card's or re-ingested since",
    )
    p.add_argument(
        "--writable",
        action="store_true",
        help="enable /kb/delta (and /kb/compact with one worker). One worker holds the "
        "DuckDB file read-write; with --workers > 1 each delta opens it briefly and every "
        "worker follows the new version",
    )


def build_parser() -> argparse.ArgumentParser:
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
    # the order of the calls is the order of `lince --help`
    _add_build_parsers(sub)
    _add_train_parsers(sub)
    _add_annotate_parser(sub)
    _add_upkeep_parsers(sub)
    _add_kb_parsers(sub)
    _add_experiment_parsers(sub)
    sub.add_parser("compact", help="rebuild the CSR from the edges table").set_defaults(
        func=cmd.compact
    )
    sub.add_parser("stats").set_defaults(func=cmd.stats)
    _add_serve_parser(sub)
    return ap
