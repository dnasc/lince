"""Mention prior p(e|m) from the anchor links of a Wikipedia dump, for issue #215.

    uv run python -I scripts/build_wiki_prior.py parse data/raw/enwiki-20261201 --workers 6
    uv run python -I scripts/build_wiki_prior.py build data/raw/enwiki-20261201 \
        --kb data/kb/wd5m.duckdb --out data/raw/enwiki-20261201/wiki_prior.parquet

The directory holds the three files of one dump run, checked against ``SHA1`` before use:
``pages-articles-multistream.xml.bz2``, its ``-index.txt.bz2`` and ``page_props.sql.gz``. No
other file is read: the title -> Wikidata item map is the dump's own ``page_props``, so no ReFinED,
AIDA or YAGO file enters the prior.

``parse`` decompresses the bz2 streams in parallel (the index gives their offsets) and writes, per
batch of streams, the main-namespace pages (id, title, redirect target) and the anchor counts
(surface, target title) to ``pages/`` and ``anchors/``. It loads no KB. ``build`` maps page ids to
Q-ids, follows one redirect hop, keeps the entities of ``--kb`` and writes (mention, qid, count) in
the shape ``KnowledgeBase.load_pem`` reads; it opens the KB read-only and caps DuckDB at 3 GB.
The dump files are untrusted data: they are read as bytes and parsed with regular expressions.

``parse --truncate`` cuts each parsed batch off the end of the bz2 to save disk, so the file no
longer matches its sha1: check the full files once, then pass ``--no-check`` to every truncating
run, including a resumed one.
"""

from __future__ import annotations

import argparse
import bz2
import collections
import gzip
import hashlib
import html
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DUMP = "enwiki-20261201"
SHA1 = {
    f"{DUMP}-pages-articles-multistream.xml.bz2": "e24ed048726e23a7d99d265eda29925763aa569d",
    f"{DUMP}-pages-articles-multistream-index.txt.bz2": "620da7cd7a11569f3883e763ab3e118db33a03f1",
    f"{DUMP}-page_props.sql.gz": "50aff30b6275299e96f0f04d9b97ec9ac36cd281",
}
WD = "http://www.wikidata.org/entity/"
STREAMS_PER_TASK = 200
MAX_SURFACE = 100
# Link prefixes that leave the article namespace (namespaces, their aliases, interwiki shortcuts).
SKIP_PREFIX = frozenset({
    "file", "image", "media", "category", "template", "wikipedia", "wp", "project", "help",
    "portal", "draft", "module", "user", "user talk", "talk", "special", "mediawiki", "timedtext",
    "book", "education program", "gadget", "topic", "wikt", "wiktionary", "w", "wikiquote", "q",
    "wikisource", "s", "wikinews", "n", "wikivoyage", "voy", "wikibooks", "b", "wikiversity", "v",
    "commons", "c", "meta", "m", "species", "d", "wikidata", "mw", "foundation", "wmf", "phab",
})  # fmt: skip
PAGE = re.compile(rb"<page>(.*?)</page>", re.S)
TITLE = re.compile(rb"<title>(.*?)</title>")
NS = re.compile(rb"<ns>(\d+)</ns>")
ID = re.compile(rb"<id>(\d+)</id>")
REDIRECT = re.compile(rb'<redirect title="(.*?)"\s*/>')
TEXT = re.compile(rb"<text[^>]*>(.*?)</text>", re.S)
LINK = re.compile(r"\[\[([^\[\]|]+?)(?:\|([^\[\]]*))?\]\]")
MARKUP = re.compile(r"'{2,}|<[^>]*>")
PROP = re.compile(rb"\((\d+),'wikibase_item','(Q\d+)',")

PAGE_SCHEMA = pa.schema([("id", pa.int64()), ("title", pa.string()), ("redirect", pa.string())])
ANCHOR_SCHEMA = pa.schema([("surface", pa.string()), ("target", pa.string()), ("n", pa.int64())])


def norm_title(t: str) -> str:
    """Wiki title as MediaWiki stores it: no section, underscores as spaces, first letter upper."""
    t = html.unescape(t).split("#", 1)[0].replace("_", " ")
    t = " ".join(t.split())
    return t[:1].upper() + t[1:]


def links(text: str) -> collections.Counter:
    """(surface, normalised target) of every article-namespace link in wikitext."""
    out: collections.Counter = collections.Counter()
    for m in LINK.finditer(text):
        target, label = m.group(1), m.group(2)
        if target.startswith(":"):
            continue
        prefix, sep, _ = target.partition(":")
        if sep and prefix.strip().lower() in SKIP_PREFIX:
            continue
        t = norm_title(target)
        if not t:
            continue
        surface = " ".join(MARKUP.sub("", label if label is not None else target).split())
        if not surface or len(surface) > MAX_SURFACE or "{{" in surface:
            continue
        out[surface, t] += 1
    return out


def parse_pages(xml: bytes) -> tuple[list[tuple[int, str, str | None]], collections.Counter]:
    """Main-namespace pages of a decompressed chunk and the anchor counts of their text."""
    pages, anchors = [], collections.Counter()
    for pm in PAGE.finditer(xml):
        body = pm.group(1)
        ns = NS.search(body)
        if not ns or ns.group(1) != b"0":
            continue
        title = norm_title(TITLE.search(body).group(1).decode("utf-8", "replace"))
        pid = int(ID.search(body).group(1))
        red = REDIRECT.search(body)
        if red:
            pages.append((pid, title, norm_title(red.group(1).decode("utf-8", "replace"))))
            continue
        pages.append((pid, title, None))
        tm = TEXT.search(body)
        if tm:
            anchors.update(links(html.unescape(tm.group(1).decode("utf-8", "replace"))))
    return pages, anchors


def stream_offsets(index: Path) -> list[int]:
    offs: set[int] = set()
    with bz2.open(index, "rb") as f:
        for line in f:
            offs.add(int(line.split(b":", 1)[0]))
    return sorted(offs)


def parse_task(args: tuple[str, int, int, str]) -> tuple[int, int, int]:
    xml_path, start, end, out = args
    with open(xml_path, "rb") as f:
        f.seek(start)
        raw = f.read(end - start) if end > 0 else f.read()
    dec, xml = bz2.BZ2Decompressor(), []
    while raw:
        xml.append(dec.decompress(raw))
        raw = dec.unused_data
        if raw:
            dec = bz2.BZ2Decompressor()
    pages, anchors = parse_pages(b"".join(xml))
    name = f"{start:015d}.parquet"
    write(
        pa.table(
            {
                "id": [p[0] for p in pages],
                "title": [p[1] for p in pages],
                "redirect": [p[2] for p in pages],
            },
            schema=PAGE_SCHEMA,
        ),
        Path(out) / "pages" / name,
    )
    write(
        pa.table(
            {
                "surface": [k[0] for k in anchors],
                "target": [k[1] for k in anchors],
                "n": list(anchors.values()),
            },
            schema=ANCHOR_SCHEMA,
        ),
        Path(out) / "anchors" / name,
    )
    return len(pages), len(anchors), sum(anchors.values())


def write(table: pa.Table, path: Path) -> None:
    """Atomic, so a shard that exists is complete and a resumed parse can skip its task.
    zstd: 4.1 GB of shards for the whole dump against 6.4 GB with snappy (3 sampled tasks)."""
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd", compression_level=9)
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    tmp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def done(task: tuple[str, int, int, str]) -> bool:
    return (Path(task[3]) / "anchors" / f"{task[1]:015d}.parquet").exists()


def sha1(path: Path) -> str:
    h = hashlib.sha1(usedforsecurity=False)
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def check_files(d: Path, names) -> None:
    for name in names:
        got = sha1(d / name)
        if got != SHA1[name]:
            sys.exit(f"{name}: sha1 {got}, expected {SHA1[name]}")
        print(f"{name}: sha1 ok", flush=True)


def tasks(xml: Path, offsets: list[int], out: Path, per: int) -> list[tuple[str, int, int, str]]:
    bounds = [*offsets, -1]
    return [
        (str(xml), bounds[i], bounds[min(i + per, len(offsets))], str(out))
        for i in range(0, len(offsets), per)
    ]


def parse(args) -> None:
    d = Path(args.dir)
    xml = d / f"{DUMP}-pages-articles-multistream.xml.bz2"
    index = d / f"{DUMP}-pages-articles-multistream-index.txt.bz2"
    if not args.no_check:
        check_files(d, [xml.name, index.name])
    for sub in ("pages", "anchors"):
        (d / sub).mkdir(exist_ok=True)
    t0 = time.time()
    offsets = stream_offsets(index)
    todo = tasks(xml, offsets, d, args.per_task)
    print(f"{len(offsets)} streams, {len(todo)} tasks, {time.time() - t0:.0f}s", flush=True)
    if args.plan:
        size = xml.stat().st_size
        Path(args.plan).write_text(
            "task\tstart\tend\n"
            + "".join(f"{i}\t{t[1]}\t{t[2] if t[2] > 0 else size}\n" for i, t in enumerate(todo))
        )
        if args.plan_only:
            return
    totals = [0, 0, 0]
    left = [t for t in todo if not done(t)]
    # --truncate parses from the end of the dump and cuts each parsed batch off the file, so the
    # disk frees as the shards grow (the owner's condition: the dump goes once it is parsed).
    batches = (
        [left[max(0, i - args.batch) : i] for i in range(len(left), 0, -args.batch)]
        if args.truncate
        else [left]
    )
    n = 0
    with ProcessPoolExecutor(args.workers) as ex:
        for batch in batches:
            for r in ex.map(parse_task, batch):
                n += 1
                totals = [a + b for a, b in zip(totals, r, strict=True)]
                if n % 50 == 0 or n == len(left):
                    print(
                        f"{n}/{len(left)} tasks, pages {totals[0]:,}, anchors {totals[2]:,}, "
                        f"{time.time() - t0:.0f}s",
                        flush=True,
                    )
            if args.truncate:
                missing = [t[1] for t in batch if not done(t)]
                if missing:
                    sys.exit(f"batch at {batch[0][1]}: no shard for {missing}; not truncating")
                os.truncate(xml, batch[0][1])
            free = shutil.disk_usage(d).free / 2**30
            if free < args.min_free_gib:
                sys.exit(f"free disk {free:.1f} GiB < {args.min_free_gib}; stopping (resumable)")
    stats = {
        "streams": len(offsets),
        "tasks": len(todo),
        "tasks_parsed_now": len(left),
        "pages": totals[0],
        "anchor_pairs_per_task_sum": totals[1],
        "anchors": totals[2],
        "seconds": round(time.time() - t0),
    }
    (d / "parse_stats.json").write_text(json.dumps(stats, indent=1))
    print(stats)


def page_props(path: Path, out: Path) -> int:
    ids, qids = [], []
    with gzip.open(path, "rb") as f:
        # the 2026 dumps write one row per line after the INSERT line, older ones many per line
        for line in f:
            if line.startswith(b"--"):
                continue
            for m in PROP.finditer(line):
                ids.append(int(m.group(1)))
                qids.append(m.group(2).decode())
    pq.write_table(pa.table({"id": pa.array(ids, pa.int64()), "qid": qids}), out)
    return len(ids)


def build(args) -> None:
    import duckdb

    d = Path(args.dir)
    props_name = f"{DUMP}-page_props.sql.gz"
    t0 = time.time()
    props = d / "page_props.parquet"
    # The parquet is kept and the .sql.gz deleted once checked, like the articles after parsing.
    if not props.exists():
        if not args.no_check:
            check_files(d, [props_name])
        page_props(d / props_name, props)
    n_props = pq.ParquetFile(props).metadata.num_rows
    print(f"page_props: {n_props:,} wikibase items, {time.time() - t0:.0f}s", flush=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{args.memory}'")
    con.execute(f"SET temp_directory = '{(d / 'duckdb_tmp').as_posix()}'")
    con.execute(f"ATTACH '{Path(args.kb).as_posix()}' AS kb (READ_ONLY)")
    src = {
        "pages": (d / "pages" / "*.parquet").as_posix(),
        "anchors": (d / "anchors" / "*.parquet").as_posix(),
        "props": props.as_posix(),
        "out": Path(args.out).as_posix(),
    }
    con.execute(f"""
        COPY (
          WITH pages AS (SELECT * FROM read_parquet('{src["pages"]}')),
          target AS (
            SELECT p.title, coalesce(r.id, p.id) AS id
            FROM pages p LEFT JOIN pages r ON p.redirect IS NOT NULL AND r.title = p.redirect
              AND r.redirect IS NULL
            WHERE p.redirect IS NULL OR r.id IS NOT NULL
          ),
          a AS (  -- case folded as in ReFinED's pem, so load_pem's one-surface-per-key keeps all casings
            SELECT lower(surface) AS surface, target, sum(n) AS n
            FROM read_parquet('{src["anchors"]}') GROUP BY lower(surface), target
          )
          SELECT a.surface AS mention, '{WD}' || pp.qid AS qid, sum(a.n) AS count
          FROM a JOIN target t ON t.title = a.target
            JOIN read_parquet('{src["props"]}') pp ON pp.id = t.id
            JOIN kb.entities e ON e.uri = '{WD}' || pp.qid
          GROUP BY a.surface, pp.qid
        ) TO '{src["out"]}' (FORMAT parquet, COMPRESSION zstd)
    """)  # noqa: S608 (paths and constants we chose)
    n, m, e, c = con.execute(
        f"SELECT count(*), count(DISTINCT mention), count(DISTINCT qid), sum(count) "
        f"FROM read_parquet('{src['out']}')"  # noqa: S608
    ).fetchone()
    stats = {
        "pairs": n,
        "mentions": m,
        "entities": e,
        "anchors": int(c),
        "seconds": round(time.time() - t0),
        "dump": DUMP,
        "sha1": SHA1,
    }
    (d / "build_stats.json").write_text(json.dumps(stats, indent=1))
    print(stats)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse")
    p.add_argument("dir")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--per-task", type=int, default=STREAMS_PER_TASK)
    p.add_argument("--truncate", action="store_true", help="cut parsed batches off the dump")
    p.add_argument("--batch", type=int, default=60, help="tasks per batch with --truncate")
    p.add_argument("--min-free-gib", type=float, default=12.0, help="stop below this free disk")
    p.add_argument("--plan", help="write the byte range of every task to this TSV first")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--no-check", action="store_true", help="skip the sha1 check (tests)")
    b = sub.add_parser("build")
    b.add_argument("dir")
    b.add_argument("--kb", default="data/kb/wd5m.duckdb")
    b.add_argument("--out", required=True)
    b.add_argument("--memory", default="3GB")
    b.add_argument("--no-check", action="store_true", help="skip the sha1 check (tests)")
    args = ap.parse_args()
    {"parse": parse, "build": build}[args.cmd](args)


if __name__ == "__main__":
    main()
