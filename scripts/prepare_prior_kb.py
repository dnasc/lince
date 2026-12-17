"""A copy of the Wikidata5M KB with another mention prior p(e|m), for issue #8.

    uv run python -I scripts/prepare_prior_kb.py none .tmp/prior_kb/wd5m.duckdb
    uv run python -I scripts/prepare_prior_kb.py alias .tmp/prior_kb/wd5m.duckdb
    uv run python -I scripts/prepare_prior_kb.py alias+train .tmp/prior_kb/wd5m.duckdb
    uv run python -I scripts/prepare_prior_kb.py file .tmp/prior_kb/wd5m.duckdb --pem P.parquet

``none`` drops the ``pem`` table. ``alias`` replaces ReFinED's prior with the alias term of
``lince prior`` (``lince.project.prior``): every label and alias of an entity gets
``0.1 * (1 + log1p(in_degree))``, summed per normalised key. ``alias+train`` adds one count per
linked mention of AIDA train, as ``lince prior DIR train.jsonl`` would. The prior is computed in
DuckDB (a Python dict over 24M labels, as ``lince prior`` built before #187, would not fit next to the
KB); the representative surface per key is the one with the largest summed count. ``file --pem
P`` loads a prior built elsewhere, such as the Wikipedia anchor prior of
``scripts/build_wiki_prior.py`` (#215), through ``KnowledgeBase.load_pem``.

The first call copies the KB and its graph CSR (whose fingerprint leaves the prior out); later
calls reuse the copy and replace the prior. The in-memory index is rebuilt on the next load.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pyarrow as pa

from lince.corpus.aida import read_aida
from lince.kb.adapters import WIKIDATA
from lince.kb.schema import KEY_SQL
from lince.kb.store import KnowledgeBase

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/kb/wd5m.duckdb"
ALIAS_WEIGHT = 0.1


def copy_kb(dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"copying {SRC} -> {dst}", file=sys.stderr)
    shutil.copyfile(SRC, dst)
    csr = Path(f"{SRC}.csr")
    if csr.exists():
        shutil.copytree(csr, Path(f"{dst}.csr"))


def write_prior(kb: KnowledgeBase, mode: str, out: Path) -> dict:
    deg = kb.in_degree()
    con = kb.con.cursor()
    con.execute("SET memory_limit = '3GB'").fetchall()
    con.register("deg", pa.table({"entity": pa.array(range(len(deg)), pa.int32()), "deg": deg}))
    corpus = []
    if mode == "alias+train":
        corpus = [(m.surface, m.gold) for d in read_aida("train") for m in d.mentions if m.gold]
    con.register(
        "corpus",
        pa.table(
            {"surface": [s for s, _ in corpus], "uri": [u for _, u in corpus]},
            schema=pa.schema([("surface", pa.string()), ("uri", pa.string())]),
        ),
    )
    con.execute(f"""
        COPY (
          WITH alias AS (
            SELECT DISTINCT l.label AS surface, l.entity FROM labels l
          ), parts AS (
            SELECT a.surface, a.entity, {ALIAS_WEIGHT} * (1 + ln(1 + d.deg)) AS n
            FROM alias a JOIN deg d USING (entity)
            UNION ALL
            SELECT c.surface, e.id AS entity, count(*) AS n
            FROM corpus c JOIN entities e ON e.uri = c.uri GROUP BY c.surface, e.id
          ), keyed AS (
            SELECT {KEY_SQL.format(col="surface")} AS key, surface, entity, n FROM parts
          ), canon AS (
            SELECT key, arg_max(surface, n) AS mention FROM (
              SELECT key, surface, sum(n) AS n FROM keyed WHERE key <> '' GROUP BY key, surface)
            GROUP BY key
          )
          SELECT canon.mention, e.uri AS qid, sum(keyed.n) AS count
          FROM keyed JOIN canon USING (key) JOIN entities e ON e.id = keyed.entity
          GROUP BY canon.mention, e.uri
        ) TO '{out.as_posix()}' (FORMAT parquet)
    """).fetchall()  # noqa: S608 (constants and a path we chose)
    return {"corpus_mentions": len(corpus)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("prior", choices=["none", "alias", "alias+train", "file"])
    ap.add_argument("kb", type=Path)
    ap.add_argument("--pem", type=Path, help="with `file`: (mention, qid URI, count) parquet")
    args = ap.parse_args()
    if (args.prior == "file") != (args.pem is not None):
        ap.error("--pem goes with the `file` prior, and only with it")
    if args.kb.resolve() == SRC.resolve():
        ap.error("refusing to change the shared KB; give a copy's path")
    copy_kb(args.kb)
    shutil.rmtree(Path(f"{args.kb}.index"), ignore_errors=True)
    kb = KnowledgeBase(args.kb, WIKIDATA)
    try:
        if args.prior == "none":
            kb.con.cursor().execute("DROP TABLE IF EXISTS pem").fetchall()
            print({"prior": "none"})
            return 0
        if args.prior == "file":
            print({**kb.load_pem(args.pem, prefix=""), "prior": f"file:{args.pem}"})
            return 0
        out = args.kb.with_suffix(f".{args.prior}.parquet")
        stats = write_prior(kb, args.prior, out)
        stats.update(kb.load_pem(out, prefix=""), prior=args.prior)
        print(stats)
    finally:
        kb.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
