"""Build data/kb/descriptions.parquet (qid, text<=~400 chars) from wikidata5m_text.txt.gz."""

import gzip
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from lince.core.text import truncate_description

SRC = sys.argv[1] if len(sys.argv) > 1 else "data/raw/wd5m_text/wikidata5m_text.txt.gz"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/kb/descriptions.parquet"
trunc = truncate_description

schema = pa.schema([("qid", pa.string()), ("text", pa.string())])
with (
    pq.ParquetWriter(OUT, schema, compression="zstd") as w,
    gzip.open(SRC, "rt", encoding="utf-8") as f,
):
    q, t = [], []

    def flush():
        w.write_table(pa.table({"qid": q, "text": t}, schema=schema))
        q.clear()
        t.clear()

    for line in f:
        qid, sep, text = line.rstrip("\n").partition("\t")
        text = text.strip()
        if not sep or not qid.startswith("Q") or not text:
            continue
        q.append(qid)
        t.append(trunc(text))
        if len(q) >= 200000:
            flush()
    if q:
        flush()
print("written", OUT)
