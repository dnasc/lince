"""Command line: ingest, disambiguate, apply deltas, compact, serve."""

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


def _kb(args, read_only=False) -> KnowledgeBase:
    return KnowledgeBase(args.kb, WIKIDATA if args.wikidata else Config(), read_only=read_only)


def _settings(args) -> Settings:
    return Settings(algorithm=args.algorithm, max_depth=args.max_depth,
                    partial_names_k=args.partial_names_k, prior_k=args.prior_k,
                    max_out_degree=args.max_out_degree, model_path=args.model,
                    fuzzy_kind=LABEL if args.wikidata else ALT,
                    common_entities=args.wikidata)


def _ranking_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--algorithm", default="hits",
                   choices=["hits", "pagerank", "coherence", "prior", "hybrid", "ranker"])
    p.add_argument("--max-depth", type=int, default=2)
    p.add_argument("--max-out-degree", type=int, default=None, help="hub cap in BFS (ranker: 200)")
    p.add_argument("--partial-names-k", type=int, default=0)
    p.add_argument("--prior-k", type=int, default=0, help="add top-k candidates by p(e|m) (ranker: 30)")
    p.add_argument("--model", default=None, help="CatBoost model for --algorithm ranker")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="agdistis-ng")
    ap.add_argument("--kb", required=True, help="DuckDB file")
    ap.add_argument("--wikidata", action="store_true", help="Wikidata ids (Wikidata5M KBs)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="build a KB from N-Triples (or Wikidata5M with --wd5m)")
    p.add_argument("files", nargs="*")
    p.add_argument("--wd5m", help="Wikidata5M folder with alias/ and triples/")

    p = sub.add_parser("disambiguate", help='text with <entity>…</entity> marks (or - for stdin)')
    p.add_argument("text")
    _ranking_args(p)

    p = sub.add_parser("delta", help="apply N-Triples of added/removed triples as a new version")
    p.add_argument("--add", nargs="*", default=[])
    p.add_argument("--remove", nargs="*", default=[])
    p.add_argument("--note", default="")

    p = sub.add_parser("pem", help="load a mention prior p(e|m) from parquet (mention, qid, count|p)")
    p.add_argument("parquet")

    sub.add_parser("compact", help="rebuild the CSR from the edges table")
    sub.add_parser("stats")

    p = sub.add_parser("serve", help="HTTP API (needs the 'api' extra)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    _ranking_args(p)
    p.add_argument("--no-index", action="store_true", help="serve lookups from DuckDB SQL")
    p.add_argument("--workers", type=int, default=1, help="worker processes (read-only, each loads the index)")
    p.add_argument("--mmap", action=argparse.BooleanOptionalAction, default=None,
                   help="memory-map index/dense/graph files and prewarm the page cache so workers "
                        "share one copy (default: on when --workers > 1, else off)")
    p.add_argument("--serialize", action="store_true", help="one request at a time (load-test baseline)")
    p.add_argument("--threads-per-worker", type=int, default=None,
                   help="cap library thread pools (BLAS, OpenMP, rayon, CatBoost) per process "
                        "(default: 1 when --workers > 1)")
    p.add_argument("--dense", default=None, help="dense index dir")
    p.add_argument("--dense-k", type=int, default=0)
    p.add_argument("--kge", default=None, help="graph embedding dir")
    p.add_argument("--writable", action="store_true",
                   help="open the KB read-write and enable /kb/delta and /kb/compact "
                        "(locks the DuckDB file for other processes)")

    args = ap.parse_args(argv)
    if args.cmd == "ingest":
        kb = _kb(args)
        if args.wd5m:
            root = Path(args.wd5m)
            out = kb.ingest_query(wikidata5m(root / "alias/wikidata5m_entity.txt",
                                             sorted((root / "triples").glob("*.txt"))))
        else:
            out = kb.ingest(args.files)
        print(json.dumps(out, indent=1))
    elif args.cmd == "disambiguate":
        text = sys.stdin.read() if args.text == "-" else args.text
        kb = _kb(args, read_only=True)
        results, trace = Disambiguator(kb, _settings(args)).run(Document.from_annotated(text))
        print(json.dumps({
            "kb_version": trace.kb_version,
            "entities": [{"surface": r.mention.surface, "start": r.mention.start,
                          "uri": r.uri, "score": round(r.score, 6),
                          "candidates": len(r.candidates)} for r in results],
            "ms": round(trace.ms_candidates + trace.ms_graph + trace.ms_rank, 2),
        }, indent=1, ensure_ascii=False))
    elif args.cmd == "delta":
        print(json.dumps(_kb(args).apply_delta(args.add, args.remove, args.note), indent=1))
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
            settings = dataclasses.replace(settings, dense_path=args.dense, dense_k=args.dense_k,
                                           dense_pool=5000)
        if args.kge:
            settings = dataclasses.replace(settings, kge_path=args.kge)
        mmap = args.mmap if args.mmap is not None else args.workers > 1
        if mmap:
            from .dense import set_mmap
            set_mmap(True)
        if args.workers > 1:
            if args.writable or args.serialize or args.no_index:
                raise SystemExit("--workers > 1 is read-only with the in-memory index")
            t = str(args.threads_per_worker or 1)
            # children inherit these before importing numpy/catboost/model2vec
            os.environ.update(OMP_NUM_THREADS=t, OPENBLAS_NUM_THREADS=t, VECLIB_MAXIMUM_THREADS=t,
                              MKL_NUM_THREADS=t, RAYON_NUM_THREADS=t, AGDISTIS_PREDICT_THREADS=t)
            os.environ.update(AGDISTIS_KB=args.kb, AGDISTIS_WIKIDATA="1" if args.wikidata else "0",
                              AGDISTIS_MMAP="1" if mmap else "0",
                              AGDISTIS_SETTINGS=json.dumps(dataclasses.asdict(settings)))
            uvicorn.run("agdistis_ng.api:app_from_env", factory=True, workers=args.workers,
                        host=args.host, port=args.port)
            return
        kb = _kb(args, read_only=not args.writable)
        if not args.no_index:
            kb.load_index(mmap=mmap)
        if mmap:
            from .api import prewarm_mapped
            prewarm_mapped(kb, settings)
        uvicorn.run(create_app(kb, settings, writable=args.writable, serialize=args.serialize),
                    host=args.host, port=args.port)


if __name__ == "__main__":
    main()
