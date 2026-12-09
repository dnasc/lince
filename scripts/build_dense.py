"""Encode entity descriptions into a dense matrix aligned with KB entity ids.

    uv run python scripts/build_dense.py data/kb/wd5m.duckdb data/kb/descriptions.parquet \
        --model minishlab/potion-base-8M --out data/kb/dense/potion-base-8M

Thin wrapper around ``lince.artefacts.build.build_dense`` (Wikidata5M ids: the parquet has ``qid``;
use ``--key uri`` for a parquet of full entity URIs, or ``lince build`` for a whole project).
Writes vectors.npy (float16, row = entity id), has.npy and card.json.
"""

from __future__ import annotations

import argparse
import json

from lince.artefacts.build import build_dense
from lince.kb.adapters import WIKIDATA
from lince.kb.store import Config, KnowledgeBase


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kb")
    ap.add_argument("descriptions")
    ap.add_argument("--model", default="minishlab/potion-base-8M")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-seq", type=int, default=128, help="token cap (sentence-transformers)")
    ap.add_argument("--fp16", action="store_true", help="half precision for offline encoding")
    ap.add_argument(
        "--key", choices=["qid", "uri"], default="qid", help="id column of the descriptions parquet"
    )
    args = ap.parse_args()
    kb = KnowledgeBase(args.kb, WIKIDATA if args.key == "qid" else Config(), read_only=True)
    card = build_dense(
        kb,
        args.descriptions,
        args.out,
        args.model,
        args.key,
        args.batch,
        args.device,
        args.max_seq,
        args.fp16,
        log=lambda m: print(m, flush=True),
    )
    kb.close()
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
