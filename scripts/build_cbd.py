"""Build the CBD index (description + out-neighbour labels per entity) for the ``cbd`` feature group.

    uv run python scripts/build_cbd.py data/kb/wd5m.duckdb data/kb/descriptions.parquet \
        --key qid --out data/kb/cbd

A KB job: run it under the KB lock. DuckDB stays under ``--memory-limit`` and spills to disk.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lince.artefacts.cbd import build_cbd
from lince.kb.adapters import WIKIDATA
from lince.kb.schema import Config
from lince.kb.store import KnowledgeBase


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kb")
    ap.add_argument("descriptions")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--key", default="qid", help="column of the descriptions naming the entity")
    ap.add_argument("--wikidata", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--memory-limit", default="3GB")
    args = ap.parse_args()
    kb = KnowledgeBase(args.kb, WIKIDATA if args.wikidata else Config(), read_only=True)
    try:
        card = build_cbd(kb, args.descriptions, args.out, args.key, memory_limit=args.memory_limit)
    finally:
        kb.close()
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
