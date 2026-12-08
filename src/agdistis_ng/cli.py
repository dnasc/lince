"""Command line: ingest, disambiguate, apply deltas, compact, serve."""

from __future__ import annotations

import argparse
import json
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
        kb = _kb(args, read_only=not args.writable)
        if not args.no_index:
            kb.load_index()
        uvicorn.run(create_app(kb, _settings(args), writable=args.writable), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
