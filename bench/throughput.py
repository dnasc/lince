"""In-process throughput of the full pipeline on AIDA testb with N threads (one Disambiguator).

uv run --no-sync python bench/throughput.py --threads 1,4   [LINCE_NO_RUST=1 for pure Python]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

from lince.adapters import WIKIDATA
from lince.aida import read_aida
from lince.disambiguate import Disambiguator, Settings
from lince.kb import LABEL, KnowledgeBase
from lince.memindex import _RUST

BEST = Settings(
    algorithm="ranker",
    prior_k=30,
    max_out_degree=200,
    fuzzy_kind=LABEL,
    common_entities=True,
    dense_path="data/kb/dense/potion-base-8M",
    dense_k=10,
    dense_pool=5000,
    kge_path="data/kb/kge/fastrp64",
    prune_model_path="data/kb/prune_potion.cbm",
    prune_k=10,
    graph_mode="fast",
    model_path="data/kb/ranker_p10_fast.cbm",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", default="1,4")
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()
    kb = KnowledgeBase("data/kb/wd5m.duckdb", WIKIDATA, read_only=True)
    kb.load_index()
    docs = read_aida("testb")
    out = {"rust": _RUST is not None, "docs": len(docs), "levels": []}
    for n in [int(x) for x in args.threads.split(",")]:
        best = float("inf")
        for _ in range(args.repeats):
            dis = Disambiguator(kb, BEST)  # fresh memo caches: no cross-run cache hits
            dis.warm()
            t = time.perf_counter()
            with ThreadPoolExecutor(n) as ex:
                list(ex.map(dis.run, docs))
            best = min(best, time.perf_counter() - t)
        row = {
            "threads": n,
            "docs_per_s": round(len(docs) / best, 1),
            "ms_per_doc": round(best / len(docs) * 1e3, 1),
        }
        out["levels"].append(row)
        print(json.dumps(row), flush=True)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
