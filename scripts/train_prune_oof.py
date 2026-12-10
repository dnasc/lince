"""Fold prune models for out-of-fold stage-1 scores on AIDA train (issue #87).

    uv run python scripts/train_prune_oof.py        # loads the KB once (cheap tables, cached)

Refits ``data/kb/prune_potion.cbm``'s recipe on 4 of 5 document folds of the cheap train table and
writes ``data/kb/prune_potion_oof/`` (``fold<k>.cbm`` + cards, ``card.json`` with ``oof_for: [train]``
and the held-out documents). An experiment variant uses it with ``prune_oof:``.

Recipe: ``bench/train_ranker.py --stage cheap`` as of commit 2597ddf, which trained the shipped
model (Logloss, depth 6, learning rate 0.05, seed 0, AUC on testa with tag dropout 0.3, od_wait 100).
The cheap train table this code extracts has 408,468 pairs, the card's 408,464, so a refit is close
to the shipped model, not equal to it. The script refits all of train with the fold recipe and exits
non-zero unless it picks the shipped model's top candidate on at least 95% of the testa mentions and
its testa top-1 is within 1 point of the shipped model's. These bounds were set after an exploratory
refit had shown 97.65% and 89.68 against 89.43: a recorded bound, not a test fixed in advance.

No per-fold selection on testa: a fold model early-stopped there would carry testa into the ranker's
training rows. Each fold fits the shipped card's tree count (``best_iteration + 1``), one scalar that
testa chose when it early-stopped the shipped model; with 4/5 of the rows the best count would be a
little lower, a difference the flat end of a 1500-tree, 0.05-rate curve hardly shows.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

from lince.core.settings import Settings
from lince.experiments.prune_oof import fit_bundle
from lince.experiments.scoring import score_accuracy_given_gold
from lince.features.cache import FeatureStore
from lince.kb.adapters import WIKIDATA
from lince.kb.store import KnowledgeBase
from lince.project.training import fit_catboost
from lince.ranking.modelcard import load_catboost, model_card_path

RECIPE = {
    "loss": "Logloss",
    "depth": 6,
    "learning_rate": 0.05,
    "seed": 0,
    "threads": 8,
    "od_wait": 100,
}
TAG_DROPOUT = 0.3
# the refit on all of train must stay this close to the shipped model on testa (fixed before the fit)
MIN_AGREEMENT = 0.95
MAX_TOP1_DIFF = 0.01


def top1_agreement(tab, a, b) -> float:
    g = np.asarray(tab.groups)
    lo = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    hi = np.r_[lo[1:], len(g)]
    return float(
        np.mean([np.argmax(a[i:j]) == np.argmax(b[i:j]) for i, j in zip(lo, hi, strict=True)])
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prune", default="data/kb/prune_potion.cbm")
    ap.add_argument("--kb", default="data/kb/wd5m.duckdb")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="data/kb/prune_potion_oof")
    args = ap.parse_args()

    pcard = json.loads(Path(model_card_path(args.prune)).read_text())
    fields = Settings.__dataclass_fields__
    s = Settings(
        **{
            k: tuple(v) if isinstance(v, list) else v
            for k, v in pcard["settings"].items()
            if k in fields
        }
    )
    s = dataclasses.replace(s, prune_model_path=None)
    kb = KnowledgeBase(args.kb, WIKIDATA, read_only=True)
    store = FeatureStore(kb)
    train = store.table(s, "train", TAG_DROPOUT, stage="cheap")
    testa = store.table(s, "testa", TAG_DROPOUT, stage="cheap")
    kb.close()
    cols = list(pcard["features"])
    xtr, xva = train.select(cols), testa.select(cols)

    trees = pcard["best_iteration"] + 1
    shipped = load_catboost(args.prune)
    es_refit = fit_catboost(
        xtr, train.y, train.groups, xva, testa.y, testa.groups, cols,
        iterations=pcard["train"]["iterations"], **RECIPE,
    )  # fmt: skip
    refit = fit_catboost(
        xtr, train.y, train.groups, xva[:0], testa.y[:0], [], cols, iterations=trees, **RECIPE
    )  # fmt: skip
    ship_va = shipped.predict(xva, prediction_type="RawFormulaVal")
    refit_va = refit.predict(xva, prediction_type="RawFormulaVal")
    check = {
        "tag_dropout": TAG_DROPOUT,
        "train_pairs": len(train.y),
        "card_train_pairs": pcard["train"]["pairs"],
        "es_refit_best_iteration": int(es_refit.get_best_iteration()),
        "card_best_iteration": pcard["best_iteration"],
        "testa_top1_given_gold_shipped": round(score_accuracy_given_gold(testa, ship_va), 4),
        "testa_top1_given_gold_refit": round(score_accuracy_given_gold(testa, refit_va), 4),
        "testa_top1_agreement_refit_shipped": round(top1_agreement(testa, ship_va, refit_va), 4),
    }
    print(json.dumps(check, indent=1), flush=True)
    if (
        check["testa_top1_agreement_refit_shipped"] < MIN_AGREEMENT
        or abs(check["testa_top1_given_gold_refit"] - check["testa_top1_given_gold_shipped"])
        > MAX_TOP1_DIFF
    ):
        sys.exit("the refit on all of train is not close to the shipped prune model")
    ship_tr = shipped.predict(xtr, prediction_type="RawFormulaVal")
    refit_tr = refit.predict(xtr, prediction_type="RawFormulaVal")
    bundle, oof = fit_bundle(
        train, args.prune, args.out, args.folds, trees, RECIPE, extra={"check": check}
    )
    check |= {
        "train_top1_given_gold_shipped": round(score_accuracy_given_gold(train, ship_tr), 4),
        "train_top1_given_gold_refit": round(score_accuracy_given_gold(train, refit_tr), 4),
        "train_top1_given_gold_oof": round(score_accuracy_given_gold(train, oof), 4),
        "train_mentions": len(set(train.groups)),
    }
    bundle["check"] = check
    (Path(args.out) / "card.json").write_text(json.dumps(bundle, indent=1))
    print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
