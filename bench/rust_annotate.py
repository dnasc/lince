"""Rust Engine.annotate on AIDA testb: accuracy and docs/s per thread count.

uv run --no-sync python bench/rust_annotate.py --model data/kb/ranker_team_yeti.cbm --threads 1,2,4,8
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from lince.adapters import WIKIDATA
from lince.aida import read_aida
from lince.kb import KnowledgeBase
from lince.rust_engine import annotate_args, make_engine


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/kb/ranker_team_yeti.cbm")
    ap.add_argument("--prune-model", default="data/kb/prune_potion.cbm")
    ap.add_argument("--threads", default="1,2,4,8")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    kb = KnowledgeBase("data/kb/wd5m.duckdb", WIKIDATA, read_only=True)
    kb.load_index()
    eng = make_engine(
        kb,
        dense_path="data/kb/dense/potion-base-8M",
        model_dir="data/raw/models/potion-base-8M",
        kge_path="data/kb/kge/fastrp64",
        model_path=args.model,
        prune_model_path=args.prune_model,
        prior_k=30,
        dense_k=10,
        dense_pool=5000,
        dense_pop=0.05,
        dense_gate=0.9,
        context_chars=150,
        prune_k=10,
        max_out_degree=200,
    )
    docs = read_aida("testb")
    work = [annotate_args(d) for d in docs]
    in_kb = set(kb.ids({m.gold for d in docs for m in d.mentions if m.gold}))
    n = ok = 0
    for d, (text, ments) in zip(docs, work):
        for m, (u, _) in zip(d.mentions, eng.annotate_uris(text, ments)):
            if m.gold and m.gold in in_kb:
                n += 1
                ok += u == m.gold
    for w in work:  # warm-up: page in the mapped indexes before timing
        eng.annotate(*w)
    out = {"model": args.model, "mentions_in_kb": n, "accuracy": round(ok / n, 4), "levels": []}
    print(json.dumps(out), flush=True)
    for nt in [int(x) for x in args.threads.split(",")]:
        best = float("inf")
        load = os.getloadavg()
        for _ in range(args.repeats):
            t = time.perf_counter()
            with ThreadPoolExecutor(nt) as ex:
                list(ex.map(lambda w: eng.annotate(*w), work))
            best = min(best, time.perf_counter() - t)
        row = {
            "threads": nt,
            "docs_per_s": round(len(docs) / best, 1),
            "ms_per_doc": round(best / len(docs) * 1e3, 2),
            "load_before": [round(x, 2) for x in load],
        }
        out["levels"].append(row)
        print(json.dumps(row), flush=True)
    out["cpus"] = os.cpu_count()
    out["load_after"] = [round(x, 2) for x in os.getloadavg()]
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
