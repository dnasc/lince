"""Train a CatBoost candidate ranker on AIDA train, early-stopped on AIDA testa.

    uv run python bench/train_ranker.py data/kb/wd5m.duckdb --wikidata --prior-k 30 \
        --max-out-degree 200 --out data/kb/ranker.cbm

Rows are (mention, candidate) pairs from the same candidate generation used at
serving time; label = candidate is the gold entity. Mentions whose gold is not
among the candidates still contribute negatives. Report testb with
``bench/evaluate.py ... --algorithm ranker --prior-k 30 --max-out-degree 200 --model data/kb/ranker.cbm``
(serve with the same candidate and BFS settings the model was trained with).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier, Pool

from agdistis_ng.adapters import WIKIDATA
from agdistis_ng.aida import read_aida
from agdistis_ng.disambiguate import Disambiguator, Settings, model_card_path
from agdistis_ng.kb import ALT, LABEL, Config, KnowledgeBase


def drop_tags(docs, rate: float, seed: int = 0):
    """Hide NER tags on a fraction of documents so the model also works without a tagger."""
    rng = random.Random(seed)
    for d in docs:
        if rng.random() < rate:
            d.mentions = [dataclasses.replace(m, tag=None) for m in d.mentions]
    return docs


def build(dis: Disambiguator, kb: KnowledgeBase, split: str, tag_dropout: float = 0.0, stage: str = "full"):
    xs, ys, groups, keys = [], [], [], []
    t = time.time()
    docs = drop_tags(read_aida(split), tag_dropout)
    for di, d in enumerate(docs):
        if stage == "cheap":
            per_mention, _, priors = dis.candidates_only(d)
            pairs, x = dis.cheap_features(d, per_mention, priors)
        else:
            pairs, x = dis.features(d)
        if not pairs:
            continue
        uris = kb.uris(e for _, e in pairs)
        for (mi, e), row in zip(pairs, x):
            gold = d.mentions[mi].gold
            xs.append(row)
            ys.append(int(gold is not None and uris[e] == gold))
            groups.append(f"{d.id}:{mi}")
            keys.append((d.id, mi, gold))
    print(f"{split}: {len(docs)} docs, {len(xs):,} pairs, {sum(ys):,} positives, {time.time() - t:.0f}s",
          flush=True)
    return np.asarray(xs), np.asarray(ys), groups, keys


def mention_accuracy(model, x, y, groups) -> tuple[float, int]:
    """Argmax per mention, over mentions that have the gold among their candidates."""
    score = model.predict(x, prediction_type="RawFormulaVal")
    best: dict[str, tuple[float, int]] = {}
    has_pos: set[str] = set()
    for g, s_, y_ in zip(groups, score, y):
        if y_:
            has_pos.add(g)
        if g not in best or s_ > best[g][0]:
            best[g] = (s_, y_)
    ok = sum(best[g][1] for g in has_pos)
    return ok / max(1, len(has_pos)), len(has_pos)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kb")
    ap.add_argument("--wikidata", action="store_true")
    ap.add_argument("--prior-k", type=int, default=30)
    ap.add_argument("--partial-names-k", type=int, default=0)
    ap.add_argument("--dense", default=None, help="dense index dir (scripts/build_dense.py)")
    ap.add_argument("--dense-k", type=int, default=0)
    ap.add_argument("--dense-pool", type=int, default=50_000)
    ap.add_argument("--kge", default=None, help="graph embedding dir (scripts/build_fastrp.py)")
    ap.add_argument("--max-out-degree", type=int, default=200)
    ap.add_argument("--out", default="data/kb/ranker.cbm")
    ap.add_argument("--iterations", type=int, default=1500)
    ap.add_argument("--tag-dropout", type=float, default=0.3)
    ap.add_argument("--stage", choices=["full", "cheap"], default="full",
                    help="cheap: stage-1 pruning model over CHEAP_FEATURES (no graph step)")
    ap.add_argument("--prune-model", default=None)
    ap.add_argument("--prune-k", type=int, default=10)
    ap.add_argument("--graph-mode", choices=["bfs", "fast"], default="bfs")
    args = ap.parse_args()

    kb = KnowledgeBase(args.kb, WIKIDATA if args.wikidata else Config(), read_only=True)
    kb.load_index()
    dis = Disambiguator(kb, Settings(
        algorithm="hits", prior_k=args.prior_k, partial_names_k=args.partial_names_k,
        max_out_degree=args.max_out_degree, dense_path=args.dense, dense_k=args.dense_k, dense_pool=args.dense_pool, kge_path=args.kge,
        prune_model_path=args.prune_model, prune_k=args.prune_k, graph_mode=args.graph_mode,
        fuzzy_kind=LABEL if args.wikidata else ALT, common_entities=args.wikidata))
    xtr, ytr, _, _ = build(dis, kb, "train", args.tag_dropout, args.stage)
    xva, yva, gva, _ = build(dis, kb, "testa", args.tag_dropout, args.stage)

    model = CatBoostClassifier(iterations=args.iterations, depth=6, learning_rate=0.05,
                               loss_function="Logloss", eval_metric="AUC", random_seed=0,
                               od_type="Iter", od_wait=100, verbose=200, thread_count=8)
    feats = list(Disambiguator.CHEAP_FEATURES if args.stage == "cheap" else Disambiguator.FEATURES)
    model.fit(Pool(xtr, ytr, feature_names=feats), eval_set=Pool(xva, yva, feature_names=feats),
              use_best_model=True)
    model.save_model(args.out)
    acc_va, n_va = mention_accuracy(model, xva, yva, gva)
    imp = sorted(zip(feats, model.get_feature_importance()), key=lambda t: -t[1])
    out = {"model": args.out, "best_iteration": model.get_best_iteration(),
           "testa_accuracy_given_gold_in_candidates": round(acc_va, 4), "testa_mentions": n_va,
           "feature_importance": [(k, round(v, 1)) for k, v in imp]}
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "bench"],
                                check=False, capture_output=True, text=True).stdout.strip())
    card = {
        "features": feats,
        "stage": args.stage,
        "prune_model_sha256": hashlib.sha256(Path(args.prune_model).read_bytes()).hexdigest()
        if args.prune_model else None,
        "settings": dataclasses.asdict(dis.s),
        "kb": {"path": args.kb, "fingerprint": kb.fingerprint()},
        "dense_model": json.loads(Path(args.dense, "card.json").read_text())["model"] if args.dense else None,
        "kge": json.loads(Path(args.kge, "card.json").read_text()) if args.kge else None,
        "train": {"data": "AIDA-CoNLL train", "early_stopping": "AIDA-CoNLL testa",
                  "pairs": len(ytr), "iterations": args.iterations,
                  "tag_dropout": args.tag_dropout},
        "code": {"git": git, "dirty": dirty},
        "sha256": hashlib.sha256(Path(args.out).read_bytes()).hexdigest(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **out,
    }
    with open(model_card_path(args.out), "w") as f:
        json.dump(card, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
