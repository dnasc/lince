"""N-Triples -> Parquet through the Rust ``NtReader``, row for row what ``schema.PARSE_NT``
yields (``adapters.ntriples_with_lang`` with ``lang=True``), without DuckDB's regex pass."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def _strings(col: tuple[np.ndarray, np.ndarray], valid: np.ndarray | None = None) -> pa.Array:
    offsets, data = col
    mask = (
        None
        if valid is None
        else pa.py_buffer(np.packbits(valid.view(np.bool_), bitorder="little"))
    )
    return pa.Array.from_buffers(
        pa.large_string(), len(offsets) - 1, [mask, pa.py_buffer(offsets), pa.py_buffer(data)]
    )


def write_parquet(
    files: Sequence[str | Path], out: str | Path, lang: bool = False, chunk_rows: int = 100_000
) -> int:
    """Write (s, p, o, is_lit[, lang]) to ``out``; returns the row count. Plain or .gz input.

    A chunk is one row group. Peak RSS on 31.6 M DBpedia triples: 2229 MB at 1 M rows per chunk,
    467 MB at 100 k, same speed (docs/spikes/2026-12-14-streaming-nt-parser.md).
    """
    import lince_core

    fields = [
        pa.field("s", pa.large_string()),
        pa.field("p", pa.large_string()),
        pa.field("o", pa.large_string()),
        pa.field("is_lit", pa.bool_()),
    ]
    if lang:
        fields.append(pa.field("lang", pa.large_string()))
    schema = pa.schema(fields)
    n = 0
    reader = lince_core.NtReader([str(f) for f in files], chunk_rows, lang)
    with pq.ParquetWriter(str(out), schema) as w:
        for s, p, o, is_lit, lg, lg_valid in reader:
            cols = [_strings(s), _strings(p), _strings(o), pa.array(is_lit.view(np.bool_))]
            if lang:
                cols.append(_strings(lg, lg_valid))
            w.write_batch(pa.record_batch(cols, schema=schema))
            n += len(is_lit)
    return n
