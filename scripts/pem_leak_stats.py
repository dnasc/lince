"""Does ReFinED's pem contain the AIDA CoNLL annotations? (#159, docs/decisions.md 2026-12-15).

    uv run --with unidecode python -I scripts/pem_leak_stats.py [train testa testb reuters128]

Reads the raw ``data/kb/pem.parquet`` (ReFinED's normalised mention, qid, p), no KB. Per corpus,
over mentions whose gold QID occurs in pem and whose surface is ASCII, keyed by ReFinED's
``normalize_surface_form``: R gold is a candidate, T gold has the highest p, S the key's only
candidate is the gold, C contradicting miss (key and gold QID both in pem, gold not a candidate
of the key). ReFinED adds AIDA means pair by pair, so annotations added to it would make C ~0.
Writes 20 random testb C cases to ``.tmp/pem_leak_misses.tsv``.
"""

from __future__ import annotations

import random
import sys
from collections import defaultdict
from pathlib import Path

import duckdb
from unidecode import unidecode

from lince.features.cache import load_docs

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT.parent.parent if ROOT.parent.name == ".worktrees" else ROOT
PEM = MAIN / "data/kb/pem.parquet"
CORPUS = MAIN / "data/corpus"
WD = "http://www.wikidata.org/entity/"


def normalize(s: str) -> str:
    """ReFinED ``normalize_surface_form`` (resource_management/loaders.py), remove_the=True."""
    s = s.lower()
    s = s[4:] if s[:4] == "the " else s
    return (
        unidecode(s)
        .replace(".", "")
        .strip(" ")
        .replace('"', "")
        .replace("'s", "")
        .replace("'", "")
        .replace("`", "")
    )


def main(names: list[str]) -> None:
    rows = {}
    for name in names:
        out = []
        for d in load_docs(name, str(CORPUS)):
            for m in d.mentions:
                if m.gold and m.gold.startswith(WD) and m.surface.isascii():
                    out.append((d.id, m.surface, normalize(m.surface), m.gold[len(WD) :]))
        rows[name] = out
    keys = sorted({r[2] for out in rows.values() for r in out})
    golds = sorted({r[3] for out in rows.values() for r in out})
    c = duckdb.connect()
    c.execute("SET memory_limit='3GB'")
    c.execute("CREATE TABLE k(mention VARCHAR)")
    c.executemany("INSERT INTO k VALUES (?)", [(k,) for k in keys])
    c.execute("CREATE TABLE g(qid VARCHAR)")
    c.executemany("INSERT INTO g VALUES (?)", [(q,) for q in golds])
    src = f"read_parquet('{PEM.as_posix()}')"
    cands: dict[str, dict[str, float]] = defaultdict(dict)
    for mention, qid, p in c.execute(
        f"SELECT p.mention, p.qid, p.p FROM {src} p JOIN k USING (mention)"  # noqa: S608 (constant path)
    ).fetchall():
        cands[mention][qid] = p
    known = {
        q
        for (q,) in c.execute(f"SELECT DISTINCT p.qid FROM {src} p JOIN g USING (qid)").fetchall()  # noqa: S608
    }
    print("corpus\tn\tR%\tT%\tS%\tC%\tC\tkey_absent%")
    misses = []
    for name, out in rows.items():
        n = r = t = s = cm = absent = 0
        for doc, surface, key, gold in out:
            if gold not in known:
                continue
            n += 1
            cs = cands.get(key)
            if not cs:
                absent += 1
                continue
            if gold in cs:
                r += 1
                t += cs[gold] >= max(cs.values())
                s += len(cs) == 1
            else:
                cm += 1
                if name == "testb":
                    top = sorted(cs.items(), key=lambda kv: -kv[1])[:3]
                    misses.append((doc, surface, key, gold, top))
        pct = [f"{100 * x / max(n, 1):.2f}" for x in (r, t, s, cm)]
        print(f"{name}\t{n}\t" + "\t".join(pct) + f"\t{cm}\t{100 * absent / max(n, 1):.2f}")
    random.Random(0).shuffle(misses)  # noqa: S311 (sampling, not secrets)
    path = ROOT / ".tmp/pem_leak_misses.tsv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for doc, surface, key, gold, top in misses[:20]:
            fh.write(f"{doc}\t{surface}\t{key}\t{gold}\t{top}\n")
    print(f"testb contradicting misses: {len(misses)}; 20 sampled to {path}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["train", "testa", "testb", "reuters128"])
