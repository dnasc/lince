"""Turn Wikipedia hyperlink examples (BLINK pretraining parquet) into an annotated corpus for ``lince experiment``.

    uv run --with lmdb python -I scripts/prepare_anchor_corpus.py data/raw/blink_wiki/*.parquet \
        --kb data/kb/wd5m.duckdb --wiki-lmdb .tmp/refined-data/wikipedia_data/qcode_to_wiki.lmdb \
        --sizes 18000,180000 --out .tmp/anchors

Each parquet row is one linked mention inside a window of its paragraph (left_context, mention,
right_context, linked page title). The rows are shuffled across paragraphs, so every row becomes a
one-mention document (``blink:<file>:<row>``) with no NER tag. The title is mapped to a KB entity
through the Q-id -> Wikipedia title LMDB; rows whose entity is not in the KB are skipped, and so are
mentions that do not start with an upper-case letter (AIDA links named entities only; about 25% of
the anchors are common nouns such as "orogeny"). Rows are
drawn in a seeded random order, at most ``--max-per-entity`` per entity, and each size in
``--sizes`` is written as ``anchors_<size>.jsonl.gz``; a smaller file is a prefix of a larger one.
The parquet files are untrusted data: read with pyarrow only.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import Counter
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

PREFIX = "http://www.wikidata.org/entity/"


def title_to_uri(kb: str, lmdb_path: str) -> dict[str, str]:
    """Wikipedia title -> Wikidata URI, for the entities the KB holds."""
    import lmdb

    con = duckdb.connect(kb, read_only=True)
    in_kb = {u for (u,) in con.execute("select uri from entities").fetchall()}
    con.close()
    out: dict[str, str] = {}
    env = lmdb.open(lmdb_path, readonly=True, lock=False, subdir=False)
    with env.begin() as txn:
        for k, v in txn.cursor():
            uri = PREFIX + k.decode()
            if uri in in_kb:
                out.setdefault(json.loads(v), uri)
    return out


def document(doc_id: str, meta: dict, uri: str) -> dict | None:
    """A one-mention record: left context, the mention and right context joined by single spaces."""
    left, mention, right = (meta.get(k) or "" for k in ("left_context", "mention", "right_context"))
    mention = mention.strip()
    if not mention:
        return None
    left, right = left.rstrip(), right.lstrip()
    start = len(left) + 1 if left else 0
    text = (left + " " if left else "") + mention + (" " + right if right else "")
    span = {"start": start, "end": start + len(mention), "surface": mention, "entity": uri}
    return {"id": doc_id, "text": text, "mentions": [span]}


def named(mention: str | None) -> bool:
    return bool(mention) and mention.strip()[:1].isupper()


def choose(
    titles: list[list[str]], mentions: list[list], tm: dict[str, str], n: int, cap: int, seed: int
) -> list:
    """(file index, row) of up to ``n`` named-entity rows with a KB entity, in a seeded random order, at most ``cap`` per entity."""
    rows = [
        (f, r)
        for f, ts in enumerate(titles)
        for r, t in enumerate(ts)
        if t in tm and named(mentions[f][r])
    ]
    random.Random(seed).shuffle(rows)  # noqa: S311 (sampling, not secrets)
    seen: Counter = Counter()
    out = []
    for f, r in rows:
        uri = tm[titles[f][r]]
        if seen[uri] >= cap:
            continue
        seen[uri] += 1
        out.append((f, r))
        if len(out) == n:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet", nargs="+")
    ap.add_argument("--kb", default="data/kb/wd5m.duckdb")
    ap.add_argument("--wiki-lmdb", required=True)
    ap.add_argument("--sizes", default="18000,180000")
    ap.add_argument("--max-per-entity", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=".tmp/anchors")
    args = ap.parse_args()
    sizes = sorted(int(x) for x in args.sizes.split(","))
    tm = title_to_uri(args.kb, args.wiki_lmdb)
    print(f"titles mapped to KB entities: {len(tm):,}", flush=True)
    files = [Path(p) for p in args.parquet]
    titles = [pq.read_table(p, columns=["label_title"]).column(0).to_pylist() for p in files]
    mentions = [pq.read_table(p, columns=["meta.mention"]).column(0).to_pylist() for p in files]
    picked = choose(titles, mentions, tm, sizes[-1], args.max_per_entity, args.seed)
    print(f"rows {sum(map(len, titles)):,}, picked {len(picked):,}", flush=True)
    want: dict[int, set[int]] = {}
    for f, r in picked:
        want.setdefault(f, set()).add(r)
    docs: dict[tuple[int, int], dict] = {}
    for f, rows in want.items():
        metas = pq.read_table(files[f], columns=["meta"]).column(0).to_pylist()
        for r in rows:
            d = document(f"blink:{files[f].stem}:{r}", metas[r], tm[titles[f][r]])
            if d is not None:
                docs[(f, r)] = d
    ordered = [docs[k] for k in picked if k in docs]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {"rows": sum(map(len, titles)), "mapped_titles": len(tm), "picked": len(picked)}
    for n in sizes:
        part = ordered[:n]
        with gzip.open(out / f"anchors_{n}.jsonl.gz", "wt", encoding="utf-8") as fh:
            for d in part:
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")
        ents = Counter(d["mentions"][0]["entity"] for d in part)
        stats[str(n)] = {"documents": len(part), "entities": len(ents), "top": ents.most_common(5)}
    (out / "anchors_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
