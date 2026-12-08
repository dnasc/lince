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
import json
import time

import numpy as np
from catboost import CatBoostClassifier, Pool

from agdistis_ng.adapters import WIKIDATA
from agdistis_ng.aida import read_aida
from agdistis_ng.disambiguate import Disambiguator, Settings
from agdistis_ng.kb import ALT, LABEL, Config, KnowledgeBase


def build(dis: Disambiguator, kb: KnowledgeBase, split: str):
    xs, ys, groups, keys = [], [], [], []
    t = time.time()
    docs = read_aida(split)
    for di, d in enumerate(docs):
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
    ap.add_argument("--max-out-degree", type=int, default=200)
    ap.add_argument("--out", default="data/kb/ranker.cbm")
    ap.add_argument("--iterations", type=int, default=1500)
    args = ap.parse_args()

    kb = KnowledgeBase(args.kb, WIKIDATA if args.wikidata else Config(), read_only=True)
    kb.load_index()
    dis = Disambiguator(kb, Settings(
        algorithm="hits", prior_k=args.prior_k, partial_names_k=args.partial_names_k,
        max_out_degree=args.max_out_degree,
        fuzzy_kind=LABEL if args.wikidata else ALT, common_entities=args.wikidata))
    xtr, ytr, _, _ = build(dis, kb, "train")
    xva, yva, gva, _ = build(dis, kb, "testa")

    model = CatBoostClassifier(iterations=args.iterations, depth=6, learning_rate=0.05,
                               loss_function="Logloss", eval_metric="AUC", random_seed=0,
                               od_type="Iter", od_wait=100, verbose=200, thread_count=8)
    model.fit(Pool(xtr, ytr, feature_names=list(Disambiguator.FEATURES)),
              eval_set=Pool(xva, yva, feature_names=list(Disambiguator.FEATURES)), use_best_model=True)
    model.save_model(args.out)
    acc_va, n_va = mention_accuracy(model, xva, yva, gva)
    imp = sorted(zip(Disambiguator.FEATURES, model.get_feature_importance()), key=lambda t: -t[1])
    out = {"model": args.out, "best_iteration": model.get_best_iteration(),
           "testa_accuracy_given_gold_in_candidates": round(acc_va, 4), "testa_mentions": n_va,
           "feature_importance": [(k, round(v, 1)) for k, v in imp]}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
