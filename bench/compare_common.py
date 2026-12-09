"""Shared helpers for bench/compare_*.py: AIDA testb gold, in-KB subset, scoring (D2KB, mentions given)."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, "src")
from lince.aida import read_aida


def load_docs():
    return read_aida("testb")


def in_kb_uris(docs, kb="data/kb/wd5m.duckdb", cache=".tmp/cmp/in_kb.json") -> set[str]:
    """Gold URIs present in the KB. Cached in JSON so isolated venvs (old duckdb) need not open the KB;
    regenerate with the project env: uv run --no-sync python bench/compare_common.py"""
    import json

    if os.path.exists(cache):
        return set(json.load(open(cache)))
    import duckdb

    con = duckdb.connect(kb, read_only=True)
    gold = {m.gold for d in docs for m in d.mentions if m.gold}
    # table/column names discovered at runtime
    [r[0] for r in con.execute("show tables").fetchall()]
    ent = "entities"
    cols = [r[0] for r in con.execute(f"describe {ent}").fetchall()]
    col = "uri" if "uri" in cols else cols[0]
    qids = [u.rsplit("/", 1)[1] for u in gold]
    got = {
        r[0]
        for r in con.execute(
            f"select {col} from {ent} where {col} in (select 'http://www.wikidata.org/entity/' || unnest(?))",
            [qids],
        ).fetchall()
    }
    return got


def score(docs, pred: dict, in_kb: set[str]) -> dict:
    """pred: (doc_id, start, end) -> predicted wikidata URI or None."""
    n_all = c_all = n_kb = c_kb = 0
    for d in docs:
        for m in d.mentions:
            if not m.gold:
                continue
            ok = pred.get((d.id, m.start, m.end)) == m.gold
            n_all += 1
            c_all += ok
            if m.gold in in_kb:
                n_kb += 1
                c_kb += ok
    return {
        "mentions_all": n_all,
        "accuracy_all_mentions": round(c_all / n_all, 4),
        "mentions_in_kb": n_kb,
        "accuracy_in_kb": round(c_kb / n_kb, 4),
    }


def load_avg():
    return os.getloadavg()


if __name__ == "__main__":
    import json

    k = in_kb_uris(load_docs(), cache="/nonexistent")
    os.makedirs(".tmp/cmp", exist_ok=True)
    json.dump(sorted(k), open(".tmp/cmp/in_kb.json", "w"))
    print(len(k))
