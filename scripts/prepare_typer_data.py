"""Turn Wikipedia hyperlink examples (BLINK pretraining parquet) into typer training arrays.

    uv run python scripts/prepare_typer_data.py data/raw/blink_wiki/*.parquet \
        --kb data/kb/wd5m.duckdb --wiki-lmdb data/raw/refined/wikipedia_data/qcode_to_wiki.lmdb \
        --types data/kb/types --out .lince-cache/typer

Each parquet row has left_context / mention / right_context and the linked page title; the title is
mapped to a KB entity through the Q-id -> Wikipedia title LMDB, and only entities with at least one
vocabulary type are kept (at most ``--max-per-entity`` examples per entity so that countries do not
dominate). Writes X.npy (float16, N x 4*dim: window, surface, near-left, near-right embeddings),
ent.npy (KB entity id) and meta.json. The parquet files are untrusted data: read with pyarrow only.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq

from lince.artefacts.types import TypeIndex, encode_mentions
from lince.index.dense import encoder


def title_map(kb: str, lmdb_path: str, prefix: str, keep: np.ndarray) -> dict[str, int]:
    """Wikipedia title -> KB entity id for entities flagged in ``keep``."""
    import lmdb

    con = duckdb.connect(kb, read_only=True)
    ids = {
        u[len(prefix) :]: i
        for i, u in con.execute("select id, uri from entities").fetchall()
        if i < len(keep) and keep[i]
    }
    out: dict[str, int] = {}
    env = lmdb.open(lmdb_path, readonly=True, lock=False, subdir=False)
    with env.begin() as txn:
        for k, v in txn.cursor():
            i = ids.get(k.decode())
            if i is not None:
                out.setdefault(json.loads(v), i)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet", nargs="+")
    ap.add_argument("--kb", default="data/kb/wd5m.duckdb")
    ap.add_argument("--wiki-lmdb", required=True)
    ap.add_argument("--types", default="data/kb/types")
    ap.add_argument("--encoder", default="minishlab/potion-base-8M")
    ap.add_argument("--out", default=".lince-cache/typer")
    ap.add_argument("--max-per-entity", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    idx = TypeIndex.load(args.types)
    typed = np.diff(idx.indptr) > 0
    tm = title_map(args.kb, args.wiki_lmdb, "http://www.wikidata.org/entity/", typed)
    print(f"titles mapped: {len(tm):,} ({time.time() - t0:.0f}s)", flush=True)
    enc = encoder(args.encoder)
    seen: Counter = Counter()
    xs, ents = [], []
    n_rows = n_hit = 0
    for f in args.parquet:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=20000, columns=["meta", "label_title"]):
            rows = batch.to_pylist()
            items, es = [], []
            for r in rows:
                n_rows += 1
                e = tm.get(r["label_title"])
                if e is None or seen[e] >= args.max_per_entity:
                    continue
                m = r["meta"]
                left, ment, right = m["left_context"], m["mention"], m["right_context"]
                if not ment:
                    continue
                text = f"{left} {ment} {right}" if left or right else ment
                s = len(left) + 1 if left else 0
                items.append((text, s, s + len(ment)))
                es.append(e)
                seen[e] += 1
            n_hit += len(items)
            if items:
                xs.append(encode_mentions(enc, items).astype(np.float16))
                ents.append(np.array(es, dtype=np.int32))
            if len(xs) % 10 == 0:
                print(f"{n_rows:,} rows, {n_hit:,} kept, {time.time() - t0:.0f}s", flush=True)
            if args.limit and n_hit >= args.limit:
                break
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X.npy", np.concatenate(xs))
    np.save(out / "ent.npy", np.concatenate(ents))
    meta = {
        "rows_read": n_rows,
        "kept": n_hit,
        "distinct_entities": len(seen),
        "encoder": args.encoder,
        "files": args.parquet,
        "max_per_entity": args.max_per_entity,
        "seconds": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
