"""Offline graph signals from the KB's CSR: global PageRank and the reverse CSR (in-link lists).

    uv run --no-sync python scripts/build_graph_aux.py data/kb/wd5m.duckdb --out data/kb/graph

Writes pagerank.npy (float32, sums to 1; damping 0.85, power iteration, dangling mass spread
uniformly), rev_indptr.npy / rev_indices.npy (CSR of the transpose: row v = sources linking to v,
sorted, int32) and card.json (parameters, KB fingerprint, timings, sizes). Reads the cached
``<db>.csr`` directory directly, so it needs no DuckDB connection and little RAM.
Used by Settings.graph_extra (pr / mw / ppr features); static: not updated by KB deltas.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from agdistis_ng.graphfeat import pagerank_global


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kb", help="KB path; its <db>.csr directory is read")
    ap.add_argument("--out", default="data/kb/graph")
    ap.add_argument("--damping", type=float, default=0.85)
    args = ap.parse_args()
    t0 = time.time()
    csr = Path(args.kb + ".csr")
    fp = json.loads((csr / "fingerprint.json").read_text())
    indptr = np.load(csr / "indptr.npy")
    indices = np.load(csr / "indices.npy")
    n = len(indptr) - 1
    a = sp.csr_matrix((np.ones(len(indices), np.float32), indices, indptr), shape=(n, n))
    t1 = time.time()
    pr, iters = pagerank_global(a, args.damping)
    t2 = time.time()
    rev = a.T.tocsr()
    rev.sort_indices()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pagerank.npy", pr)
    np.save(out / "rev_indptr.npy", rev.indptr.astype(np.int64))
    np.save(out / "rev_indices.npy", rev.indices.astype(np.int32))
    card = {"pagerank": {"damping": args.damping, "iterations": iters, "dangling": "uniform",
                         "seconds": round(t2 - t1, 1), "max": float(pr.max()), "n": n},
            "reverse_csr": {"edges": int(rev.nnz), "seconds": round(time.time() - t2, 1)},
            "kb_fingerprint": fp, "seconds_total": round(time.time() - t0, 1),
            "bytes": {p.name: p.stat().st_size for p in sorted(out.glob("*.npy"))},
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "card.json").write_text(json.dumps(card, indent=1))
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
