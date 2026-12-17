"""Peak RSS of DuckDB's ART index build on a synthetic ``pem`` key column, and whether a memory
limit bounds it or fails it (#231).

    uv run python bench/pem_index.py --keys 3000000:100MB,12500000,24000000 \
        --out bench/results/pem_index.json

Each case is ``keys`` or ``keys:limit``. A child per case writes ``keys`` synthetic VARCHAR keys
(``'k' || a permutation of 0..keys-1 || 'abcdefgh'``, 10 to 17 bytes, like normalised mention
keys) to a file-backed DuckDB with 2 threads, reopens it, then runs
``CREATE INDEX ... ON pem(key)`` under ``limit`` (DuckDB's default when absent). It reports the
peak RSS before and after the index and the error, if any. The parent holds the KB lock, checks
``memory_pressure`` first and kills a child whose RSS passes ``--max-rss-gib``.
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import sys
import time
from pathlib import Path

from type_build import run_guarded

from kb_lock import hold, lock_path


def child(db: Path, keys: int, limit: str | None) -> None:
    import duckdb

    config = {"threads": 2} | ({"memory_limit": limit} if limit else {})
    con = duckdb.connect(str(db), config={"threads": 2})
    con.execute(
        "CREATE TABLE pem AS SELECT 'k' || (i * 7919 % ?)::VARCHAR || 'abcdefgh' AS key, "
        "i AS entity FROM range(?) t(i)",
        [keys, keys],
    )
    con.execute("CHECKPOINT")
    con.close()
    con = duckdb.connect(str(db), config=config)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
    t = time.perf_counter()
    error = None
    try:
        con.execute("CREATE INDEX idx_pem_key ON pem(key)")
    except duckdb.Error as exc:
        error = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"
    seconds = time.perf_counter() - t
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            {
                "seconds": round(seconds, 2),
                "peak_rss_before_index_gib": round(before / 2**30, 3),
                "peak_rss_gib": round(after / 2**30, 3),
                "index_gib": round((after - before) / 2**30, 3),
                "error": error,
            }
        )
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keys", default="3000000:100MB,12500000,24000000")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--work", type=Path, default=Path(".tmp/pem_index"))
    ap.add_argument("--lock", type=Path, default=lock_path(), help="shared KB lock")
    ap.add_argument("--max-rss-gib", type=float, default=6.0)
    ap.add_argument("--min-free-pct", type=int, default=15)
    ap.add_argument("--child", nargs=3, metavar=("DB", "KEYS", "LIMIT"), help=argparse.SUPPRESS)
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    if args.child:
        db, keys, limit = args.child
        child(Path(db), int(keys), limit or None)
        return
    if args.out is None:
        ap.error("--out is required")
    import duckdb

    report: dict = {"duckdb": duckdb.__version__, "max_rss_gib": args.max_rss_gib, "runs": []}
    with hold(args.lock):
        for case in args.keys.split(","):
            keys, _, limit = case.partition(":")
            shutil.rmtree(args.work, ignore_errors=True)
            args.work.mkdir(parents=True)
            cmd = [sys.executable, __file__, "--child", str(args.work / "pem.duckdb"), keys, limit]
            result = run_guarded(cmd, args.max_rss_gib, args.min_free_pct)
            print(case, result, flush=True)
            report["runs"].append({"keys": int(keys), "memory_limit": limit or None, **result})
            args.out.write_text(json.dumps(report, indent=1) + "\n")
        shutil.rmtree(args.work, ignore_errors=True)


if __name__ == "__main__":
    main()
