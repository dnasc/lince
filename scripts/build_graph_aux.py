"""Offline graph signals from the KB's CSR: global PageRank and the reverse CSR (in-link lists).

    uv run --no-sync python scripts/build_graph_aux.py data/kb/wd5m.duckdb --out data/kb/graph

Writes pagerank.npy (float32, sums to 1; damping 0.85, power iteration, dangling mass spread
uniformly), rev_indptr.npy / rev_indices.npy (CSR of the transpose: row v = sources linking to v,
sorted, int32) and card.json (parameters, KB fingerprint, timings, sizes). Reads the cached
``<db>.csr`` directory directly, so it needs no DuckDB connection and little RAM.
Used by Settings.graph_extra (pr / mw / ppr features); static: not updated by KB deltas.
Thin wrapper around ``agdistis_ng.build.build_graph_aux``.
"""

from __future__ import annotations

import argparse
import json

from agdistis_ng.build import build_graph_aux


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kb", help="KB path; its <db>.csr directory is read")
    ap.add_argument("--out", default="data/kb/graph")
    ap.add_argument("--damping", type=float, default=0.85)
    args = ap.parse_args()
    print(json.dumps(build_graph_aux(args.kb, args.out, args.damping), indent=1))


if __name__ == "__main__":
    main()
