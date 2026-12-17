"""Seconds and peak RSS of the fine-type build on a synthetic ``types`` table: tuples vs streaming.

    uv run python bench/type_build.py --rows 1000000,10000000,36000000 \
        --out bench/results/type_build.json

``--builds rows-old,rows-new`` measures ``fine_type_rows`` instead, with every row asked for (a
refresh touching the root class), before #230 (tuples, kept here) and streamed;
``--builds ids-old,ids-new`` the same for a refresh touching five instances, the common case.

No KB is needed: for each size a DuckDB file under ``--work`` gets a 4-ary class tree of
``--classes`` classes (each class typed by its parent, as a subclass table) and instances typed
with a class and all its ancestors (DBpedia's ``instance_types_transitive``), about 5.7 rows per
instance. One child per (size, build) runs ``old`` (the tuple-based build, kept
here) or ``new`` (``build_type_index``, which bounds DuckDB itself through ``kb.limits``).
``--duckdb-memory`` also caps every DuckDB connection of the child, for runs that predate that
bound or to bound the old build. The parent
holds the KB lock, checks ``memory_pressure`` before each child and kills a child whose RSS
passes ``--max-rss-gib`` or when free memory falls to ``--min-free-pct``; such a run is
reported as stopped. When both builds finish, their vocab.json / indptr.npy / indices.npy must be
byte-identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from worker_scale import memory_free

from kb_lock import hold, lock_path

FILES = ("vocab.json", "indptr.npy", "indices.npy")
FAMILIES = (("old", "new"), ("rows-old", "rows-new"), ("ids-old", "ids-new"))


def generate(path: Path, rows: int, classes: int) -> dict:
    from lince.kb.store import KnowledgeBase

    kb = KnowledgeBase(path, read_only=False)
    try:
        c = kb.con
        c.execute("SET memory_limit = '2GB'")
        n = max(1, rows // 5)
        c.execute("INSERT INTO entities SELECT i, 'http://x/e' || i FROM range(?) t(i)", [n])
        c.execute(
            "INSERT INTO entities SELECT ? + j, 'http://x/c' || j FROM range(?) t(j)", [n, classes]
        )
        c.execute(
            "INSERT INTO types SELECT ? + j, 'http://x/c' || ((j - 1) // 4) FROM range(1, ?) t(j)",
            [n, classes],
        )
        # leaf class j of instance i, then its ancestor s steps up: (j - (4^s - 1) / 3) // 4^s
        first_leaf = classes // 4
        c.execute(
            """
            INSERT INTO types
            SELECT i, 'http://x/c' || ((j - (pow(4, s)::BIGINT - 1) // 3) // pow(4, s)::BIGINT)
            FROM (SELECT i, ? + (hash(i) % (? - ?))::BIGINT AS j FROM range(?) t(i)), range(8) u(s)
            WHERE j >= (pow(4, s)::BIGINT - 1) // 3
            """,
            [first_leaf, classes, first_leaf, n],
        )
        got = c.execute("SELECT count(*) FROM types").fetchall()[0][0]
    finally:
        kb.close()
    return {"instances": n, "classes": classes, "types_rows": int(got)}


def old_build(kb, out: Path) -> None:
    """The tuple-based ``build_type_index`` (size 1500, min_count 2, max_frac 0.6, hops 4)."""
    import numpy as np

    from lince.artefacts.types import ancestor_closure, build_vocab

    all_rows = (
        kb.con.cursor()
        .execute("SELECT t.entity, e.uri, t.type FROM types t JOIN entities e ON e.id = t.entity")
        .fetchall()
    )
    parents: dict[str, list[str]] = {}
    for _, uri, typ in all_rows:
        parents.setdefault(uri, []).append(typ)
    class_uris = {typ for _, _, typ in all_rows}
    rows = [(e, typ) for e, uri, typ in all_rows if uri not in class_uris]
    closure = ancestor_closure(parents, class_uris, 4)
    vocab, indptr, indices = build_vocab(
        rows, closure, kb.n_entities(), 1500, 2, 0.6, generic=frozenset()
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps(vocab))
    np.save(out / "indptr.npy", indptr)
    np.save(out / "indices.npy", indices)


def old_rows(kb, vocab: list[str], ids: list[int]) -> tuple[dict[int, list[int]], bool]:
    """``fine_type_rows`` before #230 (hops 4): every row fetched as a tuple."""
    from lince.artefacts.types import ancestor_closure

    cur = kb.con.cursor()
    classes = {r[0] for r in cur.execute("SELECT DISTINCT type FROM types").fetchall()}
    parents: dict[str, list[str]] = {}
    for uri, typ in cur.execute(
        "SELECT e.uri, t.type FROM types t JOIN entities e ON e.id = t.entity "
        "WHERE e.uri IN (SELECT DISTINCT type FROM types)"
    ).fetchall():
        parents.setdefault(uri, []).append(typ)
    closure = ancestor_closure(parents, classes, 4)
    got = cur.execute(
        "SELECT uri FROM entities WHERE id IN (SELECT unnest(?::INTEGER[]))", [ids]
    ).fetchall()
    where, complete = "", True
    if not any(u in classes for (u,) in got):
        where = f"AND t.entity IN ({', '.join(str(int(i)) for i in ids) or 'NULL'})"
        complete = False
    ix = {c: i for i, c in enumerate(vocab)}
    out: dict[int, set[int]] = {}
    for e, typ in cur.execute(
        "SELECT t.entity, t.type FROM types t JOIN entities e ON e.id = t.entity "  # noqa: S608 (integer ids)
        f"WHERE e.uri NOT IN (SELECT DISTINCT type FROM types) {where}"
    ).fetchall():
        out.setdefault(e, set()).update(ix[c] for c in closure.get(typ, {typ}) if c in ix)
    return {e: sorted(s) for e, s in out.items() if s}, complete


def rows_build(kb, out: Path, build: str) -> None:
    """Fine-type rows as a refresh asks for them, written as a CSR over all classes. ``rows-*``
    touch the root class, so every row comes back; ``ids-*`` touch five instances. ``*-old`` is
    the tuple version, ``*-new`` ``fine_type_rows``."""
    import numpy as np

    from lince.artefacts.types import fine_type_rows

    cur = kb.con.cursor()
    vocab = sorted(r[0] for r in cur.execute("SELECT DISTINCT type FROM types").fetchall())
    n = kb.n_entities()
    if build.startswith("rows-"):
        ids = [cur.execute("SELECT id FROM entities WHERE uri = 'http://x/c0'").fetchall()[0][0]]
    else:
        ids = [1, n // 5, n // 3, n // 2, n - len(vocab) - 1]
    csr = None
    if build.endswith("-old"):
        rows, complete = old_rows(kb, vocab, ids)
        assert complete is build.startswith("rows-")
    else:
        rows, csr = fine_type_rows(kb, vocab, 4, ids)
        assert (csr is not None) is build.startswith("rows-")
    if csr is not None:
        indptr, indices = csr
    else:
        sizes = np.zeros(n + 1, dtype=np.int64)
        for e, r in rows.items():
            sizes[e] = len(r)
        indptr = np.zeros(n + 2, dtype=np.int64)
        np.cumsum(sizes, out=indptr[1:])
        indices = np.fromiter((i for e in sorted(rows) for i in rows[e]), np.int16, int(indptr[-1]))
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps(vocab))
    np.save(out / "indptr.npy", indptr)
    np.save(out / "indices.npy", indices)


def child(db: Path, build: str, out: Path, duckdb_memory: str | None) -> None:
    import duckdb

    from lince.artefacts.build import build_type_index
    from lince.kb.store import KnowledgeBase

    connect = duckdb.connect

    def bounded(*args, config=None, **kwargs):
        return connect(*args, config={"memory_limit": duckdb_memory} | (config or {}), **kwargs)

    if duckdb_memory:
        duckdb.connect = bounded
    kb = KnowledgeBase(db, read_only=True)
    t = time.perf_counter()
    try:
        if build == "old":
            old_build(kb, out)
        elif build in ("rows-old", "rows-new", "ids-old", "ids-new"):
            rows_build(kb, out, build)
        else:
            build_type_index(kb, out)
    finally:
        kb.close()
    seconds = time.perf_counter() - t
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
    print(json.dumps({"seconds": round(seconds, 2), "peak_rss_gib": round(peak / 2**30, 3)}))


def rss_gib(pid: int) -> float:
    out = subprocess.run(  # noqa: S603 (fixed ps query)
        ["/bin/ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, check=False
    ).stdout.strip()
    return int(out) / 2**20 if out else 0.0


def run_guarded(cmd: list[str], max_rss_gib: float, min_free: int) -> dict:
    free = memory_free()
    if free < 2 * min_free:
        raise RuntimeError(f"preflight: only {free}% free memory, need {2 * min_free}%")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)  # noqa: S603 (own script)
    seen = {"max_rss_gib": 0.0, "min_free_pct": free}
    stopped: list[str] = []

    def watch() -> None:
        while proc.poll() is None:
            seen["max_rss_gib"] = max(seen["max_rss_gib"], rss_gib(proc.pid))
            seen["min_free_pct"] = min(seen["min_free_pct"], memory_free())
            if seen["max_rss_gib"] > max_rss_gib:
                stopped.append(f"RSS passed {max_rss_gib} GiB")
            elif seen["min_free_pct"] <= min_free:
                stopped.append(f"free memory fell to {seen['min_free_pct']}%")
            if stopped:
                proc.kill()
                return
            time.sleep(0.5)

    t = time.perf_counter()
    w = threading.Thread(target=watch, daemon=True)
    w.start()
    out, _ = proc.communicate()
    w.join()
    wall = round(time.perf_counter() - t, 2)
    if stopped:
        return {"stopped": stopped[0], "wall_s": wall, **seen}
    if proc.returncode != 0:
        raise RuntimeError(f"child exited {proc.returncode}")
    return {**json.loads(out.strip().splitlines()[-1]), **seen}


def digest(d: Path) -> str:
    h = hashlib.sha256()
    for f in FILES:
        h.update((d / f).read_bytes())
    return h.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", default="1000000,10000000,36000000")
    ap.add_argument("--classes", type=int, default=760)
    ap.add_argument("--builds", default="old,new")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--work", type=Path, default=Path(".tmp/type_build"))
    ap.add_argument("--lock", type=Path, default=lock_path(), help="shared KB lock")
    ap.add_argument("--duckdb-memory", default=None, help="cap every connection, e.g. 3GB")
    ap.add_argument("--max-rss-gib", type=float, default=6.0)
    ap.add_argument("--min-free-pct", type=int, default=15)
    ap.add_argument("--child", nargs=3, metavar=("DB", "BUILD", "OUT"), help=argparse.SUPPRESS)
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    if args.child:
        db, build, out = args.child
        child(Path(db), build, Path(out), args.duckdb_memory)
        return
    if args.out is None:
        ap.error("--out is required")
    report: dict = {
        "duckdb_memory": args.duckdb_memory,
        "max_rss_gib": args.max_rss_gib,
        "runs": [],
    }
    with hold(args.lock):
        for rows in map(int, args.rows.split(",")):
            work = args.work / str(rows)
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True)
            db = work / "kb.duckdb"
            t = time.perf_counter()
            size = generate(db, rows, args.classes) | {
                "generate_s": round(time.perf_counter() - t, 1)
            }
            results = {}
            for build in args.builds.split(","):
                cmd = [sys.executable, __file__]
                cmd += ["--duckdb-memory", args.duckdb_memory] if args.duckdb_memory else []
                cmd += ["--child", str(db), build, str(work / build)]
                results[build] = run_guarded(cmd, args.max_rss_gib, args.min_free_pct)
                print(rows, build, results[build], flush=True)
            done = [b for b in results if "stopped" not in results[b]]
            sha = {b: digest(work / b) for b in done}
            run = {"requested_rows": rows, **size, "builds": results, "sha256": sha}
            pairs = [[sha[b] for b in fam if b in sha] for fam in FAMILIES]
            pairs = [p for p in pairs if len(p) > 1]
            run["identical"] = all(len(set(p)) == 1 for p in pairs) if pairs else None
            report["runs"].append(run)
            args.out.write_text(json.dumps(report, indent=1) + "\n")
            shutil.rmtree(work)
    bad = [r["requested_rows"] for r in report["runs"] if r["identical"] is False]
    assert not bad, f"old and new builds differ at {bad}"


if __name__ == "__main__":
    main()
