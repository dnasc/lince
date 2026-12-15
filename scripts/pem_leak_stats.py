"""Does ReFinED's pem contain the AIDA CoNLL annotations? (#159, docs/decisions.md 2026-12-15).

    uv run --with unidecode python -I scripts/pem_leak_stats.py [train testa testb reuters128]

Reads the raw ``data/kb/pem.parquet`` (ReFinED's normalised mention, qid, p), no KB. Per corpus,
over mentions whose gold QID occurs in pem and whose surface is ASCII, keyed by ReFinED's
``normalize_surface_form``: R gold is a candidate, T gold has the highest p, S the key's only
candidate is the gold, C contradicting miss (key and gold QID both in pem, gold not a candidate
of the key). The published pem.lmdb keeps the top 30 candidates per key, so an added AIDA-means
pair (+1) can be cut on a capped key: C says nothing there (C_capped). The second table (rule v2,
issue #159) keeps uncapped keys, where it cannot: C, and golds held by one source (count 1,
recovered from p, on a key with >= 2 candidates), as a CoNLL-only pair would be. Writes 20 random
testb C cases to ``.tmp/pem_leak_misses.tsv`` and every testa/testb single-source gold (with the
key's top candidate, its count and the key's total) to ``.tmp/pem_leak_single_source.tsv``.
"""

from __future__ import annotations

import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import duckdb
import pyarrow.parquet as pq
from unidecode import unidecode

from lince.features.cache import load_docs

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT.parent.parent if ROOT.parent.name == ".worktrees" else ROOT
PEM = MAIN / "data/kb/pem.parquet"
CORPUS = MAIN / "data/corpus"
WD = "http://www.wikidata.org/entity/"
CAP = 30  # the published pem.lmdb keeps the top 30 candidates per key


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
    print("corpus\tn\tR%\tT%\tS%\tC%\tC\tC_capped\tkey_absent%")
    misses = []
    for name, out in rows.items():
        n = r = t = s = cm = cm_cap = absent = 0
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
                cm_cap += len(cs) >= CAP
                if name == "testb":
                    top = sorted(cs.items(), key=lambda kv: -kv[1])[:3]
                    misses.append((doc, surface, key, gold, top))
        pct = [f"{100 * x / max(n, 1):.2f}" for x in (r, t, s, cm)]
        print(
            f"{name}\t{n}\t" + "\t".join(pct) + f"\t{cm}\t{cm_cap}\t{100 * absent / max(n, 1):.2f}"
        )
    random.Random(0).shuffle(misses)  # noqa: S311 (sampling, not secrets)
    tmp = ROOT / ".tmp"
    tmp.mkdir(exist_ok=True)
    with (tmp / "pem_leak_misses.tsv").open("w", encoding="utf-8") as fh:
        for doc, surface, key, gold, top in misses[:20]:
            fh.write(f"{doc}\t{surface}\t{key}\t{gold}\t{top}\n")
    open_keys(rows, cands, known, tmp / "pem_leak_single_source.tsv")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    f = k / n
    d = 1 + z * z / n
    c = (f + z * z / (2 * n)) / d
    h = z * math.sqrt(f * (1 - f) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def counts(ps: dict[str, float]) -> dict[str, int] | None:
    """Integer link counts behind one uncapped key's normalised p, or None if none up to 1e6.

    Recovered up to a common factor: the smallest total that makes every count an integer. Exact
    when the true smallest count is 1; otherwise counts come out divided by a common factor, which
    can only add false count-1 golds, never hide one."""
    lo = min(ps.values())
    for c_min in range(1, 200):
        total = c_min / lo
        if total > 1e6:
            return None
        cs = {q: p * total for q, p in ps.items()}
        if all(abs(v - round(v)) < 1e-6 for v in cs.values()):
            return {q: round(v) for q, v in cs.items()}
    return None


def open_keys(rows, cands, known, out_path: Path) -> None:
    """Rule v2 (#159): keys under the 30-candidate cap, where an added AIDA-means pair cannot be cut."""
    titles = aida_titles()
    print("open keys\tcorpus\tn\tC\tC%\tC 95% CI\tsingle-source gold\t%\tno counts")
    listed = []
    for name, out in rows.items():
        n = cm = single = unresolved = 0
        for doc, surface, key, gold in out:
            cs = cands.get(key)
            if gold not in known or not cs or len(cs) >= CAP:
                continue
            n += 1
            if gold not in cs:
                cm += 1
                continue
            ct = counts(cs)
            if ct is None:
                unresolved += 1
                continue
            if len(ct) >= 2 and ct[gold] == 1:
                single += 1
                if name in ("testa", "testb"):
                    top = max(ct, key=lambda q: ct[q])
                    total = sum(ct.values())
                    listed.append(
                        (name, doc, surface, key, gold, titles.get(gold, "?"), top, ct[top], total)
                    )
        lo, hi = wilson(cm, n)
        print(
            f"\t{name}\t{n}\t{cm}\t{100 * cm / max(n, 1):.2f}\t{100 * lo:.2f}-{100 * hi:.2f}"
            f"\t{single}\t{100 * single / max(n, 1):.2f}\t{unresolved}"
        )
    with out_path.open("w", encoding="utf-8") as fh:
        for row in listed:
            fh.write("\t".join(map(str, row)) + "\n")
    print(f"M3: {len(listed)} testa+testb single-source golds in {out_path}")


def aida_titles() -> dict[str, str]:
    out = {}
    for f in (CORPUS / "aida").glob("*.parquet"):
        for d in pq.read_table(f, columns=["entities"]).column("entities").to_pylist():
            for e in d:
                if e["qid"]:
                    out[f"Q{e['qid']}"] = e["title"]
    return out


if __name__ == "__main__":
    main(sys.argv[1:] or ["train", "testa", "testb", "reuters128"])
