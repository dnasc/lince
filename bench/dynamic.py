"""Dynamic KB benchmark: deltas on the full Wikidata5M graph.

Copies the KB, then: apply a delta (remove N edges, add N edges, add new
entities with labels), query with the delta, compact, query again, and compare
global PageRank cold vs warm-started.

    uv run python bench/dynamic.py data/kb/wd5m.duckdb --n 10000
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from kb_lock import hold, lock_path
from lince.corpus.nif import read_nif
from lince.graph.csr import global_pagerank
from lince.kb.adapters import WD, WDT, WIKIDATA
from lince.kb.store import LABEL, RDFS_LABEL, KnowledgeBase
from lince.ranking.disambiguate import Disambiguator, Settings


def lat(dis, docs, graph=None):
    out = []
    for d in docs:
        t = time.perf_counter()
        dis.run(d, graph)
        out.append((time.perf_counter() - t) * 1e3)
    return {
        "p50": round(float(np.percentile(out, 50)), 1),
        "p90": round(float(np.percentile(out, 90)), 1),
    }


def bfs_ms(dis, docs, graph):
    """Graph stage only (BFS + ranking), which is what the delta affects."""
    out = []
    for d in docs:
        _, tr = dis.run(d, graph)
        out.append(tr.ms_graph + tr.ms_rank)
    return round(float(np.percentile(out, 50)), 2)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", type=Path, default=lock_path(), help="KB lock, held for the run")
    ap.add_argument("kb")
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--corpus", default="data/corpus/reuters128.ttl")
    ap.add_argument("--out", default=".lince-cache/dynamic_wd5m.json")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    with hold(args.lock):
        measure(args)


def measure(args) -> None:
    work = Path(".lince-cache/dyn")
    work.mkdir(parents=True, exist_ok=True)
    db = work / "kb.duckdb"
    t = time.time()
    shutil.copy(args.kb, db)
    res: dict = {"copy_s": round(time.time() - t, 1), "n": args.n}

    kb = KnowledgeBase(db, WIKIDATA)
    t = time.time()
    g0 = kb.graph
    res["csr_build_s"] = round(time.time() - t, 2)
    res["base_edges"] = g0.n_edges()
    rng = np.random.default_rng(0)

    # ----- build the delta as N-Triples -------------------------------------------------------
    rem_rows = kb.con.execute(f"""
        SELECT es.uri, p.uri, eo.uri FROM (SELECT * FROM edges USING SAMPLE {args.n} ROWS (reservoir, 7)) e
        JOIN entities es ON es.id = e.src JOIN entities eo ON eo.id = e.dst
        JOIN predicates p ON p.id = e.pred""").fetchall()
    n_ent = kb.n_entities()
    pairs = rng.integers(0, n_ent, size=(args.n, 2))
    uris = kb.uris(pairs.ravel().tolist())
    add_lines = [f"<{uris[int(a)]}> <{WDT}P9999> <{uris[int(b)]}> ." for a, b in pairs]
    new_ents = [f"{WD}QNEW{i}" for i in range(1000)]
    for i, e in enumerate(new_ents):  # new entities, labelled and linked into the graph
        add_lines.append(f'<{e}> <{RDFS_LABEL}> "Novel Entity {i}"@en .')
        add_lines.append(f"<{e}> <{WDT}P9999> <{uris[int(pairs[i, 0])]}> .")
    (work / "removed.nt").write_text("".join(f"<{s}> <{p}> <{o}> .\n" for s, p, o in rem_rows))
    (work / "added.nt").write_text("\n".join(add_lines) + "\n")

    docs = read_nif(args.corpus)
    dis = Disambiguator(kb, Settings(fuzzy_kind=LABEL, common_entities=True))
    dis.run(docs[0])  # warm caches
    res["query_base"] = lat(dis, docs)
    res["graph_stage_ms_base"] = bfs_ms(dis, docs, kb.graph)

    t = time.time()
    info = kb.apply_delta(added=[work / "added.nt"], removed=[work / "removed.nt"], note="bench")
    res["apply_delta_s"] = round(time.time() - t, 2)
    res["apply_delta"] = info
    g1 = kb.graph

    # correctness spot checks
    ids = kb.ids([r[0] for r in rem_rows[:200]] + [r[2] for r in rem_rows[:200]] + new_ents[:5])
    still = kb.con.execute("SELECT count(*) FROM edges").fetchone()[0]
    res["edges_table_after"] = still
    res["graph_edges_after"] = g1.n_edges()
    removed_gone = sum(
        not g1.has_edge(ids[s], ids[o])
        for s, _, o in rem_rows[:200]
        if not kb.con.execute(
            "SELECT 1 FROM edges WHERE src=? AND dst=?", [ids[s], ids[o]]
        ).fetchone()
    )
    res["removed_edges_checked_gone"] = removed_gone
    res["new_entity_found"] = kb.search_exact(["Novel Entity 3"], LABEL)[0] != []
    res["old_snapshot_unchanged"] = g0.n_edges() == res["base_edges"]

    res["query_with_delta"] = lat(dis, docs)
    res["graph_stage_ms_delta"] = bfs_ms(dis, docs, kb.graph)

    t = time.time()
    res["compact"] = kb.compact()
    res["compact_wall_s"] = round(time.time() - t, 2)
    res["query_after_compact"] = lat(dis, docs)
    res["graph_stage_ms_compact"] = bfs_ms(dis, docs, kb.graph)

    # ----- global PageRank (popularity prior) ------------------------------------------------
    t = time.time()
    pr0, it0 = global_pagerank(g0, tol=1e-6)
    res["pagerank_cold_base"] = {"s": round(time.time() - t, 2), "iterations": it0}
    start = np.concatenate([pr0, np.full(g1.n - g0.n, pr0.mean())])
    t = time.time()
    _, it_cold = global_pagerank(g1, tol=1e-6)
    res["pagerank_cold_delta"] = {"s": round(time.time() - t, 2), "iterations": it_cold}
    t = time.time()
    _, it_warm = global_pagerank(g1, tol=1e-6, start=start)
    res["pagerank_warm_delta"] = {"s": round(time.time() - t, 2), "iterations": it_warm}

    print(json.dumps(res, indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    kb.close()


if __name__ == "__main__":
    main()
