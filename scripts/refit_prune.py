"""Refit the shipped stage-1 prune model's recipe under other candidate settings (#274).

    uv run python -I scripts/refit_prune.py OUT.cbm --set '{"heuristic_expansion": false, ...}'

The prune model is bound to the settings that make its candidates (``heuristic_expansion``,
``coref*``): a change to them needs a refit. This takes ``--prune``'s card (default
``data/kb/prune_potion.cbm``), replaces the ``--set`` settings, extracts the cheap AIDA train and
testa tables, and fits ``scripts/train_prune_oof.py``'s recipe with early stopping on testa, as
the shipped model was fitted. The card copies the parent's and records the new settings, the
testa top-1 over mentions with the gold among the candidates, and the parent's on its own table.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import time
from pathlib import Path

from lince.core.settings import Settings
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


def _sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--set", required=True, help="JSON object of settings to replace")
    ap.add_argument("--prune", default="data/kb/prune_potion.cbm")
    ap.add_argument("--kb", default="data/kb/wd5m.duckdb")
    args = ap.parse_args()

    pcard = json.loads(Path(model_card_path(args.prune)).read_text())
    changes = json.loads(args.set)
    stored = {**pcard["settings"], **changes}
    fields = Settings.__dataclass_fields__
    s = Settings(
        **{k: tuple(v) if isinstance(v, list) else v for k, v in stored.items() if k in fields}
    )
    s = dataclasses.replace(s, prune_model_path=None)
    parent_s = Settings(
        **{
            k: tuple(v) if isinstance(v, list) else v
            for k, v in pcard["settings"].items()
            if k in fields
        }
    )
    kb = KnowledgeBase(args.kb, WIKIDATA, read_only=True)
    store = FeatureStore(kb)
    train = store.table(s, "train", TAG_DROPOUT, stage="cheap")
    testa = store.table(s, "testa", TAG_DROPOUT, stage="cheap")
    parent_testa = store.table(parent_s, "testa", TAG_DROPOUT, stage="cheap")
    kb.close()
    cols = list(pcard["features"])
    t = time.time()
    model = fit_catboost(
        train.select(cols), train.y, train.groups, testa.select(cols), testa.y, testa.groups,
        cols, iterations=pcard["train"]["iterations"], **RECIPE,
    )  # fmt: skip
    fit_s = time.time() - t
    model.save_model(args.out)
    refit = model.predict(testa.select(cols), prediction_type="RawFormulaVal")
    parent = load_catboost(args.prune).predict(
        parent_testa.select(cols), prediction_type="RawFormulaVal"
    )
    card = {
        **pcard,
        "settings": stored,
        "parent": {"model": args.prune, "sha256": _sha256(args.prune), "changed": changes},
        "train": {**pcard["train"], "pairs": len(train.y), "recipe": RECIPE},
        "code": {"script": "scripts/refit_prune.py"},
        "model": args.out,
        "best_iteration": int(model.get_best_iteration()),
        "testa_accuracy_given_gold_in_candidates": round(
            score_accuracy_given_gold(testa, refit), 4
        ),
        "parent_testa_accuracy_given_gold_in_candidates": round(
            score_accuracy_given_gold(parent_testa, parent), 4
        ),
        "testa_mentions": len(set(testa.groups)),
        "fit_s": round(fit_s, 1),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sha256": _sha256(args.out),
    }
    if s.coref_model_path:
        card["pair_model_sha256"] = _sha256(s.coref_model_path)
    card.pop("feature_importance", None)
    Path(model_card_path(args.out)).write_text(json.dumps(card, indent=1))
    print(
        json.dumps(
            {k: v for k, v in card.items() if k not in ("features", "settings", "kge")}, indent=1
        )
    )


if __name__ == "__main__":
    main()
