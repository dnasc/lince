"""Peak RSS and wall time of N-Triples ingest: DuckDB's PARSE_NT against the Rust ``NtReader``.

Each job runs in its own process (peak RSS from ``wait4``), one after the other, under
``kb_lock.hold`` on the KB lock. Two kinds of job:

- ``stage``: N-Triples -> Parquet, the parse alone (``COPY (PARSE_NT) TO`` vs ``write_parquet``);
- ``kb``: ``KnowledgeBase.ingest(files, parser=...)`` into a fresh DuckDB file.

Both outputs are fingerprinted (row count and order-free hash sum per table) so the result file
shows the two parsers produced the same rows and the same KB.

    uv run python bench/nt_ingest.py --work <dir> --out bench/results/x.json \
        --threads 4 --memory-limit 5GB <files...>
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from kb_lock import hold, lock_path

VERSIONS = "(SELECT * EXCLUDE (created) FROM versions)"
TABLES = (
    "entities",
    "predicates",
    "labels",
    "label_tokens",
    "redirects",
    "disamb",
    "types",
    "edges",
)


def fingerprint(con, relation: str) -> list:
    return list(
        con.execute(
            f"SELECT count(*), coalesce(sum(hash(t)::HUGEINT), 0)::VARCHAR FROM {relation} t"  # noqa: S608 (bench-internal names)
        ).fetchone()
    )


def job(args) -> dict:
    import duckdb

    from lince.core.text import sql_list, sql_str
    from lince.kb.schema import PARSE_NT
    from lince.kb.store import KnowledgeBase

    work = Path(args.work)
    settings = [f"SET threads = {args.threads}", f"SET memory_limit = '{args.memory_limit}'"]
    settings.append(f"SET temp_directory = {sql_str((work / 'duck_tmp').as_posix())}")
    t0 = time.time()
    if args.kind == "stage":
        out = work / f"stage_{args.parser}.parquet"
        con = duckdb.connect()
        for s in settings:
            con.execute(s)
        if args.parser == "rust":
            from lince.kb.nt_stream import write_parquet

            write_parquet(args.files, out)
        else:
            con.execute(
                f"COPY ({PARSE_NT.format(src=sql_list(args.files))}) TO {sql_str(out.as_posix())} (FORMAT parquet)"
            )
        return {"seconds": round(time.time() - t0, 1), "output": str(out)}
    db = work / f"kb_{args.parser}.duckdb"
    kb = KnowledgeBase(str(db))
    for s in settings:
        kb.con.execute(s)
    stats = kb.ingest(args.files, parser=args.parser)
    seconds = time.time() - t0
    kb.close()
    return {"seconds": round(seconds, 1), "triples_read": stats["triples_read"], "output": str(db)}


def output_fingerprint(res: dict) -> dict:
    """Outside the measured process, so its RSS is the job's own."""
    import duckdb

    from lince.core.text import sql_str

    out = res.pop("output")
    if out.endswith(".parquet"):
        return {"rows": fingerprint(duckdb.connect(), f"read_parquet({sql_str(out)})")}
    con = duckdb.connect(out, read_only=True)
    try:
        fp = {t: fingerprint(con, t) for t in (*TABLES, "kb_meta")}
        return {**fp, "versions": fingerprint(con, VERSIONS)}
    finally:
        con.close()


def free_disk_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 2**30


def run_child(argv: list[str]) -> dict:
    t0 = time.time()
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE)  # noqa: S603 (this script, fixed args)
    out = proc.stdout.read() if proc.stdout else b""
    _, status, usage = os.wait4(proc.pid, 0)
    rc = os.waitstatus_to_exitcode(status)
    res = json.loads(out) if rc == 0 else {"error": f"exit {rc}"}
    # ru_maxrss is bytes on macOS, KiB on Linux
    scale = 1 if sys.platform == "darwin" else 1024
    res["peak_rss_mb"] = round(usage.ru_maxrss * scale / 2**20)
    res["wall_s"] = round(time.time() - t0, 1)
    return res


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--work", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--memory-limit", default="5GB")
    ap.add_argument("--out")
    ap.add_argument("--lock", type=Path, default=lock_path())
    ap.add_argument("--kinds", default="stage,kb")
    ap.add_argument("--job", choices=("stage", "kb"), dest="kind")
    ap.add_argument("--parser", choices=("duckdb", "rust"))
    return ap


def main() -> None:
    args = build_parser().parse_args()
    work = Path(args.work)
    missing = [f for f in args.files if not Path(f).is_file()]
    if missing:
        sys.exit(f"not a file: {missing}")
    if args.kind:
        print(json.dumps(job(args)))
        return
    with hold(args.lock):
        runs = run_jobs(args, work)
    shutil.rmtree(work, ignore_errors=True)
    identical = {}
    for kind in dict.fromkeys(r["kind"] for r in runs):
        fps = [r.get("fingerprint") for r in runs if r["kind"] == kind]
        identical[kind] = None if None in fps else fps[0] == fps[1]
    print("identical", identical)
    commit = subprocess.run(  # noqa: S603
        ["/usr/bin/git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    result = {
        "command": " ".join(sys.argv),
        "commit": commit,
        "host": {
            "machine": platform.machine(),
            "system": platform.platform(),
            "cpus": os.cpu_count(),
        },
        "files": [{"name": Path(f).name, "bytes": Path(f).stat().st_size} for f in args.files],
        "threads": args.threads,
        "memory_limit": args.memory_limit,
        "identical": identical,
        "runs": runs,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n")


def run_jobs(args: argparse.Namespace, work: Path) -> list[dict]:
    runs = []
    for kind in args.kinds.split(","):
        for parser in ("duckdb", "rust"):
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True)
            pressure = (
                subprocess.run(  # noqa: S603
                    ["/usr/bin/memory_pressure", "-Q"], capture_output=True, text=True, check=False
                )
                .stdout.strip()
                .splitlines()[-1:]
            )
            before = {
                "load_avg": os.getloadavg(),
                "memory": pressure,
                "free_disk_gb": round(free_disk_gb(work), 1),
            }
            res = run_child(
                [
                    sys.executable,
                    __file__,
                    *args.files,
                    "--work",
                    args.work,
                    "--job",
                    kind,
                    "--parser",
                    parser,
                    "--threads",
                    str(args.threads),
                    "--memory-limit",
                    args.memory_limit,
                ]
            )
            if "output" in res:
                res["fingerprint"] = output_fingerprint(res)
            res.update(kind=kind, parser=parser, host_before=before, load_avg_after=os.getloadavg())
            print(json.dumps(res), flush=True)
            runs.append(res)
    return runs


if __name__ == "__main__":
    main()
