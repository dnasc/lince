"""Cheap reranker on top of a dumped first-pass ranker (bench/train_cross_encoder.py dump --ranker ...).

    uv run --no-sync python bench/combo_rerank.py --cache-dir .tmp/combo/rerank --model data/kb/rerank/minilm6b \
        --backend torch-mps --tag minilm6b --json bench/results/combo/rerank_minilm6b.json

CE logits for the top-k candidates of every in-KB mention (window 160, candidate 140 chars, 96 tokens);
(t, w) tuned on AIDA testa ONLY, then testb / KORE50 / Reuters128 are reported once.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import train_cross_encoder as tce
from eval_rerank import SPLITS, acc, summarize, table, tune
from rerank_speed import Scorer, items_for


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", default="torch-mps")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--window", type=int, default=160)
    ap.add_argument("--cand-chars", type=int, default=140)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    tce.CACHE = Path(a.cache_dir)
    sc = None
    tabs = {}
    for key, corpus in SPLITS.items():
        data = tce.load_cache(corpus)
        cp = tce.CACHE / f"ce_{a.tag}_{key}.pkl"
        if cp.exists():
            scores = pickle.loads(cp.read_bytes())
        else:
            sc = sc or Scorer(a.model, a.backend, a.max_len)
            its = items_for(data, a.k, a.window, a.cand_chars, t=float("inf"))
            flat = [(mt, c) for _, mt, cts in its for c in cts]
            t0 = time.time()
            s = sc.score(flat)
            print(f"{key}: {len(flat)} pairs in {time.time() - t0:.0f}s", flush=True)
            scores, j = {}, 0
            for i, _, cts in its:
                scores[i] = s[j : j + len(cts)]
                j += len(cts)
            cp.write_bytes(pickle.dumps(scores))
        tabs[key] = table(data, scores, a.k)
    Ra, Ca, pa, _ = tabs["testa"]
    ts = sorted(set(np.round(np.percentile(Ra[:, 0], np.arange(5, 101, 5)), 3).tolist()))
    w, t = tune(Ra, Ca, pa, ts)
    print(f"{a.tag}: chosen on testa w={w} t={t}")
    out = {
        "tag": a.tag,
        "model": a.model,
        "backend": a.backend,
        "k": a.k,
        "window": a.window,
        "cand_chars": a.cand_chars,
        "max_len": a.max_len,
        "w": w,
        "t": t,
        "splits": {},
    }
    for key, (R, C, pos, _) in tabs.items():
        out["splits"][key] = summarize(R, C, pos, w, t)
        out["splits"][key]["oracle_topk"] = float((pos >= 0).mean())
        print(key, json.dumps({k: round(v, 4) for k, v in out["splits"][key].items()}))
    out["ranker_only_check"] = {k: round(acc(np.argmax(v[0], 1), v[2]), 4) for k, v in tabs.items()}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
