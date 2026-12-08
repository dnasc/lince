"""Encode entity descriptions into a dense matrix aligned with KB entity ids.

    uv run python scripts/build_dense.py data/kb/wd5m.duckdb data/kb/descriptions.parquet \
        --model minishlab/potion-base-8M --out data/kb/dense/potion-base-8M

Writes vectors.npy (float16, row = entity id), has.npy and card.json (model, dims, source
sha256, KB fingerprint). The text is "<main label>: <description>" so the name is always
present even when the description does not start with it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import duckdb
import numpy as np

from agdistis_ng.adapters import WIKIDATA
from agdistis_ng.dense import Encoder
from agdistis_ng.kb import KnowledgeBase


def sha256(path: Path, limit: int = 1 << 30) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
            limit -= len(chunk)
            if limit <= 0:
                break
    return h.hexdigest()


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
    args = ap.parse_args()

    t0 = time.time()
    kb = KnowledgeBase(args.kb, WIKIDATA, read_only=True)
    n = kb.n_entities()
    fp = kb.fingerprint()
    con = duckdb.connect()
    con.execute(f"ATTACH '{args.kb}' AS kb (READ_ONLY)")
    rows = con.sql(f"""
        WITH main AS (SELECT entity, arg_min(label, length(label)) AS label
                      FROM kb.labels WHERE kind = 0 GROUP BY entity)
        SELECT e.id, coalesce(m.label || ': ', '') || d.text AS text
        FROM read_parquet('{args.descriptions}') d
        JOIN kb.entities e ON e.uri = '{WIKIDATA.node_type}' || d.qid
        LEFT JOIN main m ON m.entity = e.id
        ORDER BY e.id""").to_arrow_table()
    kb.close()
    ids = rows["id"].to_numpy()
    texts = rows["text"].to_pylist()
    print(f"{len(ids):,} descriptions for {n:,} entities, query {time.time() - t0:.0f}s", flush=True)

    enc = Encoder(args.model, device=args.device, max_seq=args.max_seq, fp16=args.fp16)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vec = np.lib.format.open_memmap(out / "vectors.npy.tmp", mode="w+", dtype=np.float16, shape=(n + 1, enc.dim))
    t1 = time.time()
    for lo in range(0, len(ids), args.batch):
        hi = min(lo + args.batch, len(ids))
        vec[ids[lo:hi]] = enc.encode(texts[lo:hi], batch_size=min(args.batch, 512)).astype(np.float16)
        if (lo // args.batch) % 50 == 0:
            rate = hi / max(1e-9, time.time() - t1)
            print(f"  {hi:,}/{len(ids):,}  {rate:,.0f}/s  eta {(len(ids) - hi) / rate / 60:.1f} min", flush=True)
    vec.flush()
    del vec
    (out / "vectors.npy.tmp").rename(out / "vectors.npy")
    has = np.zeros(n + 1, dtype=bool)
    has[ids] = True
    np.save(out / "has.npy", has)
    card = {"model": args.model, "dim": enc.dim, "max_seq": args.max_seq, "fp16_offline": args.fp16, "rows": n + 1, "with_description": len(ids),
            "text": "<shortest main label>: <description, first ~400 chars>",
            "descriptions": {"path": args.descriptions, "sha256_first_GiB": sha256(Path(args.descriptions))},
            "kb": {"path": args.kb, "fingerprint": fp},
            "encode_seconds": round(time.time() - t1, 1), "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "card.json").write_text(json.dumps(card, indent=1))
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
