"""Convert ReFinED's public pem.lmdb (mention -> [[qid, p], ...], JSON values) to data/kb/pem.parquet.

Run: uv run --with lmdb python -I scripts/build_pem.py   (lmdb is only needed for this one-off conversion)
Columns: mention (normalized/lowercased ReFinED surface form), qid, p (p(e|m)). No raw counts exist in the source.
"""

import json
import sys
import time
from pathlib import Path

import lmdb
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/raw/pem/pem.lmdb"
OUT = ROOT / "data/kb/pem.parquet"
SCHEMA = pa.schema([("mention", pa.string()), ("qid", pa.string()), ("p", pa.float64())])
BATCH = 2_000_000


def main():
    env = lmdb.open(str(SRC), readonly=True, subdir=False, lock=False, max_dbs=1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".parquet.tmp")
    m, q, p = [], [], []
    n_m = n_rows = n_skip = 0
    t0 = time.time()

    def flush(w):
        w.write_table(pa.table({"mention": m, "qid": q, "p": p}, schema=SCHEMA))
        m.clear()
        q.clear()
        p.clear()

    with pq.ParquetWriter(tmp, SCHEMA, compression="zstd") as w, env.begin() as txn:
        for k, v in txn.cursor():
            try:
                ms = k.decode("utf-8")
                pairs = json.loads(v)
            except Exception:
                n_skip += 1
                continue
            n_m += 1
            for qid, pr in pairs:
                if not (isinstance(qid, str) and qid.startswith("Q")):
                    continue
                m.append(ms)
                q.append(qid)
                p.append(float(pr))
                n_rows += 1
            if len(m) >= BATCH:
                flush(w)
                print(f"{n_m} mentions, {n_rows} rows, {time.time() - t0:.0f}s", file=sys.stderr)
        if m:
            flush(w)
    tmp.replace(OUT)
    print(f"done: {n_m} mentions, {n_rows} rows, {n_skip} skipped, {time.time() - t0:.0f}s")


main()
