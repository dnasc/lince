"""Compare stale SQL token counts with a fresh build after synthetic alias deltas."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from pathlib import Path

from lince.core.text import sql_tokens
from lince.kb.schema import ALT
from lince.kb.store import KnowledgeBase

PREDICATE = "http://www.w3.org/2004/02/skos/core#altLabel"


def letters(n: int) -> str:
    a, b = divmod(n, 26)
    return chr(97 + a) + chr(97 + b)


def line(n: int, name: str) -> str:
    return f'<http://dbpedia.org/resource/E{n:05}> <{PREDICATE}> "{name}" .\n'


def counts(kb: KnowledgeBase) -> dict:
    return dict(kb.con.execute("SELECT token, df FROM token_df").fetchall())


def answers(kb: KnowledgeBase, queries: list[str]) -> list:
    found = kb.search_tokens(queries, ALT, limit=10_000)
    uris = kb.uris(e for rows in found for e, _ in rows)
    return [sorted((uris[e], label) for e, label in rows) for rows in found]


def compare(root: Path, active: str, kb: KnowledgeBase, queries: list[str]) -> dict:
    path = root / "fresh.nt"
    path.write_text(active, encoding="utf-8")
    fresh = KnowledgeBase(":memory:")
    try:
        fresh.ingest([path])
        snapshot, actual = counts(kb), counts(fresh)
        assert answers(kb, queries) == (truth := answers(fresh, queries))
    finally:
        fresh.close()
    ratios = []
    extra = []
    stale_misses = 0
    for q, expected in zip(queries, truth, strict=True):
        tokens = sorted(set(sql_tokens(q)))
        stale = actual.get(min(tokens, key=lambda t: snapshot.get(t, 0)), 0)
        optimal = min(actual.get(t, 0) for t in tokens)
        if optimal:
            ratios.append(stale / optimal)
        extra.append(stale - optimal)
        stale_misses += bool(expected) and any(t not in snapshot for t in tokens)
    return {
        "queries": len(queries),
        "hit_queries_dropped_by_old_plan": stale_misses,
        "changed_tokens": sum(
            snapshot.get(t, 0) != actual.get(t, 0) for t in snapshot.keys() | actual.keys()
        ),
        "posting_ratio_median": statistics.median(ratios),
        "posting_ratio_max": max(ratios),
        "max_extra_postings": max(extra),
        "result_differences_after_fix": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        bulk = [line(i, f"city group{letters(i % 20)}") for i in range(2400)]
        initial = root / "base.nt"
        initial.write_text("".join(bulk), encoding="utf-8")
        kb = KnowledgeBase(root / "live.duckdb")
        results = {}
        try:
            kb.ingest([initial])
            added = []
            queries = ["groupaa groupab", *(f"city group{letters(i)}" for i in range(20))]
            for n in range(1, 21):
                token = f"new{letters(n)}"
                rows = [line(3000 + 80 * n + i, f"city groupaa {token}") for i in range(80)]
                add, remove = root / "add.nt", root / "remove.nt"
                add.write_text("".join(rows), encoding="utf-8")
                remove.write_text("".join(bulk[50 * (n - 1) : 50 * n]), encoding="utf-8")
                kb.apply_delta([add], [remove])
                added.extend(rows)
                queries += [f"city {token}", f"groupaa {token}"]
                if n in (1, 5, 10, 20):
                    results[n] = compare(root, "".join(bulk[50 * n :] + added), kb, queries)
        finally:
            kb.close()
    output = json.dumps(results, indent=2) + "\n"
    if args.json:
        args.json.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
