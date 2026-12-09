"""Spike: Rust (PyO3) hot-path kernels vs Python on AIDA testb, equivalence + thread scaling.

Build:  uv run --no-sync --with maturin maturin build --release -m rust/lince_core/Cargo.toml -o .tmp/wheels
        uv pip install --reinstall .tmp/wheels/lince_core-*.whl
Run:    uv run --no-sync python bench/rust_spike.py [--limit N]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lince_core as rc
import numpy as np

from lince.adapters import WIKIDATA
from lince.aida import read_aida
from lince.dense import DenseIndex
from lince.disambiguate import Disambiguator, Settings
from lince.graph import bfs_subgraph, build_csr
from lince.kb import LABEL, KnowledgeBase
from lince.memindex import duck_hash
from lince.text import tokens

REPEATS = 3
K = 10


def timeit(fn, reps=REPEATS):
    best = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        best.append(time.perf_counter() - t)
    return min(best)


def per_doc(fn, items, reps=REPEATS):
    """Per item: min over reps; then mean/p50 across items (ms)."""
    ts = np.full(len(items), np.inf)
    for _ in range(reps):
        for i, it in enumerate(items):
            t = time.perf_counter()
            fn(it)
            ts[i] = min(ts[i], time.perf_counter() - t)
    ts *= 1e3
    return {"mean_ms": float(ts.mean()), "p50_ms": float(np.median(ts))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="bench/results/rust_spike.json")
    a = ap.parse_args()

    kb = KnowledgeBase("data/kb/wd5m.duckdb", WIKIDATA, read_only=True)
    kb.load_index()
    idx = kb.index
    dense = DenseIndex.load("data/kb/dense/potion-base-8M")
    s = Settings(
        algorithm="hits", prior_k=30, max_out_degree=200, fuzzy_kind=LABEL, common_entities=True
    )
    dis = Disambiguator(kb, s)
    docs = read_aida("testb")
    if a.limit:
        docs = docs[: a.limit]
    g = kb.graph
    assert not g.deleted and not g.add
    ip, ix = g.base.indptr, g.base.indices

    t = time.perf_counter()
    seeds = [np.array(dis._candidates(d)[1], dtype=np.int64) for d in docs]
    print(
        f"candidates for {len(docs)} docs: {time.perf_counter() - t:.1f}s; mean seeds {np.mean([len(x) for x in seeds]):.0f}"
    )

    res: dict = {
        "n_docs": len(docs),
        "repeats": REPEATS,
        "load_avg_note": "shared machine; min over repeats",
    }

    # ---------------- BFS ----------------
    def py_bfs(sd):
        return bfs_subgraph(g, sd, s.max_depth, s.max_out_degree)

    def rs_bfs(sd):
        return rc.bfs_subgraph(ip, ix, sd, s.max_depth, s.max_out_degree)

    bad = 0
    for sd in seeds:
        p, r = py_bfs(sd), rs_bfs(sd)
        ok = (
            np.array_equal(p.nodes, r[0])
            and np.array_equal(p.level, r[1])
            and (build_csr(r[2], r[3], len(r[0])) != p.adj).nnz == 0
        )
        bad += not ok
    res["bfs"] = {
        "equivalent_docs": len(seeds) - bad,
        "mismatch_docs": bad,
        "python": per_doc(py_bfs, seeds),
        "rust": per_doc(rs_bfs, seeds),
        "mean_nodes": float(np.mean([len(py_bfs(x).nodes) for x in seeds])),
    }

    # thread scaling (wall time for all docs)
    scal = {}
    for name, fn in (("python", py_bfs), ("rust", rs_bfs)):
        scal[name] = {}
        for nt in (1, 2, 4):

            def run():
                with ThreadPoolExecutor(nt) as ex:
                    list(ex.map(fn, seeds))

            scal[name][nt] = timeit(run) * 1e3
    res["bfs_thread_scaling_wall_ms"] = scal

    # ---------------- postings_and ----------------
    queries = []  # (token slots, kind) from mention surfaces
    for d in docs:
        for m in d.mentions:
            ts = sorted(set(tokens(m.surface)))
            if ts:
                queries.append(ts)
    th = {
        t: h
        for t, h in zip(
            sorted({t for q in queries for t in q}),
            duck_hash(sorted({t for q in queries for t in q})).tolist(),
        )
    }

    def slots(ts):
        out = []
        for t in ts:
            h = np.uint64(th[t])
            i = int(np.searchsorted(idx.tok_hash, h))
            out.append(i if i < len(idx.tok_hash) and idx.tok_hash[i] == h else -1)
        return out

    qs = [(q, slots(q), kind) for q in queries for kind in (LABEL,)]

    def py_pa(it):
        return idx.entities_with_tokens(" ".join(it[0]), it[2])

    def rs_pa(it):
        return rc.postings_and(idx.tok_ptr, idx.tok_lid, it[1], idx.l_kind, it[2], idx.l_entity)

    bad = sum(not np.array_equal(py_pa(q), rs_pa(q)) for q in qs)
    nonempty = sum(len(rs_pa(q)) > 0 for q in qs)

    # python timing includes tokenisation+hash+searchsorted, rust only the AND (slots precomputed): report both
    def py_core(it):  # python AND core only, slots precomputed
        lists = sorted(
            (
                idx.tok_lid[idx.tok_ptr[i] : idx.tok_ptr[i + 1]]
                if i >= 0
                else np.empty(0, np.int32)
                for i in it[1]
            ),
            key=len,
        )
        lids = lists[0]
        for o in lists[1:]:
            if not len(lids):
                break
            lids = lids[np.isin(lids, o, assume_unique=True)]
        lids = lids[idx.l_kind[lids] == it[2]]
        return np.unique(idx.l_entity[lids].astype(np.int64))

    bad_core = sum(not np.array_equal(py_core(q), rs_pa(q)) for q in qs)
    # per-document aggregation: all queries in a document
    by_doc = []
    k0 = 0
    for d in docs:
        n = sum(1 for m in d.mentions if sorted(set(tokens(m.surface))))
        by_doc.append(qs[k0 : k0 + n])
        k0 += n
    res["postings_and"] = {
        "n_queries": len(qs),
        "nonempty": nonempty,
        "mismatch_vs_entities_with_tokens": bad,
        "mismatch_vs_python_core": bad_core,
        "per_doc_python_full": per_doc(lambda b: [py_pa(q) for q in b], by_doc),
        "per_doc_python_core": per_doc(lambda b: [py_core(q) for q in b], by_doc),
        "per_doc_rust": per_doc(lambda b: [rs_pa(q) for q in b], by_doc),
    }

    # ---------------- dense_topk ----------------
    rng = np.random.default_rng(0)
    work = []
    for sd in seeds:
        if len(sd) == 0:
            continue
        q = dense.vectors[sd[0]].astype(np.float32)
        q = q + rng.normal(0, 0.05, q.shape).astype(np.float32)
        q /= np.linalg.norm(q) + 1e-9
        work.append((sd, q, rng.random(len(sd), dtype=np.float32) * 0.1))

    def py_dk(w):
        sd, q, b = w
        sc = dense.similarity(q, sd) + b
        o = np.argsort(-sc, kind="stable")[:K]
        return sd[o], sc[o]

    def rs_dk(w):
        return rc.dense_topk(dense.vectors, w[0], w[1], w[2], K)

    id_bad = sc_err = 0.0
    for w in work:
        (pi, ps), (ri, rs_) = py_dk(w), rs_dk(w)
        id_bad += not np.array_equal(pi, ri)
        sc_err = max(sc_err, float(np.abs(ps - rs_).max()))
    res["dense_topk"] = {
        "n_docs": len(work),
        "id_mismatch_docs": int(id_bad),
        "max_abs_score_err": sc_err,
        "python": per_doc(py_dk, work),
        "rust": per_doc(rs_dk, work),
    }

    for k in ("bfs", "postings_and", "dense_topk"):
        print(k, json.dumps(res[k], indent=1))
    print("scaling", json.dumps(scal, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
