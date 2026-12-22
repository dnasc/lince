"""The pairwise mention coreference model of a project (``train.coref``), fit by ``lince train``.

Rows are the mention pairs of each document (``index.coref.pair_features``), positive when both
mentions carry the same gold entity. The top-prior feature reads the KB's prior, held out like the
ranker's rows (``_Trainer.rows``). The link threshold is the dev F1 maximum of direct links, the
rule #272 chose ``coref_threshold`` by.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from lince.core.document import Document
from lince.index.coref import PAIR_FEATURES, link_probability, pair_features
from lince.kb.store import KnowledgeBase
from lince.ranking.disambiguate import Settings

if TYPE_CHECKING:
    from lince.project.training import _Trainer

PAIR_PARAMS = {
    "iterations": 1000,
    "depth": 6,
    "learning_rate": 0.1,
    "od_type": "Iter",
    "od_wait": 50,
}
THRESHOLDS = (0.5, *(round(t, 2) for t in np.arange(0.05, 0.96, 0.05)))


def pair_rows(kb: KnowledgeBase, docs: list[Document]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    x: list[list[float]] = []
    y: list[int] = []
    for d in docs:
        ms = d.mentions
        if len(ms) < 2:
            continue
        top = [r[0][0] if r else -1 for r in kb.prior([m.surface for m in ms], k=1)]
        pairs, feats = pair_features(ms, top)
        x.extend(feats)
        y.extend(int(bool(ms[i].gold) and ms[i].gold == ms[j].gold) for i, j in pairs)
    return np.asarray(x, dtype=float).reshape(-1, len(PAIR_FEATURES)), np.asarray(y), [""] * len(y)


def scores(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    tp = int((pred & (y == 1)).sum())
    p, r = tp / max(1, int(pred.sum())), tp / max(1, int(y.sum()))
    return {"P": p, "R": r, "F1": 2 * p * r / max(1e-9, p + r)}


def best_threshold(prob: np.ndarray, y: np.ndarray) -> tuple[float, dict[str, float]]:
    """The first threshold of ``THRESHOLDS`` with the highest F1 (0.5 wins ties)."""
    best = max(THRESHOLDS, key=lambda t: (scores(prob >= t, y)["F1"], -THRESHOLDS.index(t)))
    return best, scores(prob >= best, y)


def fit_pair(rows, seed: int, threads: int):
    """(model, threshold, dev scores); None when train or dev has no coreferent pair."""
    from catboost import CatBoostClassifier

    (xtr, ytr, _), (xva, yva, _) = rows
    if not (ytr.sum() and yva.sum() and (ytr == 0).any()):
        return None
    model = CatBoostClassifier(
        **PAIR_PARAMS,
        random_seed=seed,
        thread_count=threads,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(xtr, ytr, eval_set=(xva, yva), use_best_model=True)
    t, dev = best_threshold(np.asarray(link_probability(model, xva)), yva)
    return model, t, dev


def fit_project_pair(t: _Trainer, base: Settings) -> Settings:
    """The pairwise coreference model (``train.coref``): ``base`` with its links on, in place
    of the AGDISTIS rewrite, or ``base`` when no two training mentions share an entity."""
    manifest = t.project.manifest
    rows = t.rows(lambda docs: pair_rows(t.kb, docs), t.corpora.train)
    fitted = fit_pair(rows, t.cfg.seed, t.cfg.threads)
    if fitted is None:
        manifest.drop_model("pair")
        t.log("pair model: skipped (no two training or dev mentions share an entity)")
        return base
    model, threshold, dev = fitted
    card = t.write(
        model,
        "pair.cbm",
        {
            "features": list(PAIR_FEATURES),
            "stage": "pair",
            "threshold": threshold,
            "train": {**t.stats_common, "pairs": len(rows[0][1])},
            "dev": {k: round(v, 4) for k, v in dev.items()},
            "best_iteration": model.get_best_iteration(),
        },
    )
    manifest.record_model(
        "pair", f"models/{t.bundle}/pair.cbm", card["sha256"], round(dev["F1"], 4)
    )
    t.card_common["pair_model_sha256"] = card["sha256"]
    t.report["pair"] = {"dev": card["dev"], "threshold": threshold, "pairs": len(rows[0][1])}
    t.log(f"pair model: dev F1 {dev['F1']:.3f} at threshold {threshold}")
    return dataclasses.replace(
        base,
        heuristic_expansion=False,
        coref=True,
        coref_links="model",
        coref_model_path=str(t.models_dir / "pair.cbm"),
        coref_threshold=threshold,
    )
