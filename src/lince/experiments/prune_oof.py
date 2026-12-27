"""Out-of-fold stage-1 scores for the training split of the stage1 ranker group (#87).

The prune model was fitted on the ranker's training split, so on those rows its score is in-sample.
``fit_bundle`` refits it on K-1 document folds of the cheap train table and saves one model per fold.
``oof_table`` builds the ranker's train table document by document from the extraction made with
the fold model that never saw the document. Both the stage-1 columns and the ``prune_k`` cut come
from that model, as both come from the full model for an unseen document at serving time.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from lince.experiments.second_stage import doc_folds
from lince.features.cache import Table, sha1_hex
from lince.ranking.modelcard import model_card_path
from lince.ranking.prune import OOF_BUNDLE_CARD, oof_bundle_card


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fold_card(pcard: dict, parent: str, path: Path, fold: int, folds: int, train: dict) -> dict:
    """A fold model's card: the parent's features and settings, so ``load_prune_model`` accepts it."""
    keep = ("features", "stage", "settings", "kb", "dense_model", "kge")
    return {
        **{k: pcard.get(k) for k in keep},
        "prune_model_sha256": None,
        "parent_sha256": _sha256(parent),
        "fold": fold,
        "folds": folds,
        "train": train,
        "sha256": _sha256(path),
    }


def fit_bundle(
    train: Table,
    parent: str,
    out_dir: str | Path,
    folds: int,
    iterations: int,
    params: dict,
    split: str = "train",
    extra: dict | None = None,
) -> tuple[dict, np.ndarray]:
    """Fit ``parent``'s recipe (``params`` of ``fit_catboost``, ``iterations`` trees, no early stopping)
    on each ``folds - 1`` of the document folds of ``train`` (``second_stage.doc_folds``). Writes
    ``fold<k>.cbm`` with a card that copies the parent's features and settings, and the bundle card.
    Returns the bundle card and the out-of-fold scores of ``train``."""
    from lince.project.training import fit_catboost

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pcard = json.loads(Path(model_card_path(parent)).read_text())
    cols = list(pcard["features"])
    x, y, groups = train.select(cols), train.y, np.asarray(train.groups)
    fold = doc_folds(train, folds)
    doc_ids = [train.keys[lo][0] for lo, _, _ in train.segs]
    oof = np.zeros(len(y))
    models = []
    for f in range(folds):
        keep = fold != f
        model = fit_catboost(
            x[keep], y[keep], list(groups[keep]), x[:0], y[:0], [], cols,
            iterations=iterations, **params,
        )  # fmt: skip
        oof[~keep] = model.predict(x[~keep], prediction_type="RawFormulaVal")
        path = out / f"fold{f}.cbm"
        model.save_model(str(path))
        train_info = {"data": f"{split} without fold {f}", "pairs": int(keep.sum()),
                      "iterations": iterations, "early_stopping": None, **params}  # fmt: skip
        card = _fold_card(pcard, parent, path, f, folds, train_info)
        Path(model_card_path(str(path))).write_text(json.dumps(card, indent=1))
        models.append(path.name)
    bundle = {
        "parent": parent,
        "parent_sha256": _sha256(parent),
        "oof_for": [split],
        "folds": folds,
        "fold_scheme": "documents dealt round-robin in table order (experiments.second_stage.doc_folds)",
        "iterations": iterations,
        "params": params,
        "models": models,
        "models_sha256": {m: _sha256(out / m) for m in models},
        "tag_dropout": train.meta.get("key", {}).get("tag_dropout"),
        "held_out": [doc_ids[f::folds] for f in range(folds)],
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **(extra or {}),
    }
    (out / OOF_BUNDLE_CARD).write_text(json.dumps(bundle, indent=1))
    return bundle, oof


def _bundle_for(bundle: str, split: str, tag_dropout: float) -> dict:
    card = oof_bundle_card(bundle)
    if split not in card["oof_for"]:
        raise ValueError(f"prune_oof {bundle} is out-of-fold for {card['oof_for']}, not {split!r}")
    if card.get("tag_dropout") != tag_dropout:
        raise ValueError(
            f"prune_oof {bundle} was fitted on tag dropout {card.get('tag_dropout')}, the {split} "
            f"table asks for {tag_dropout}"
        )
    return card


def oof_table(store, s, split: str, tag_dropout: float, bundle: str, cache: bool = True) -> Table:
    """The table of ``split`` whose rows for each document come from the extraction with the fold
    model that held the document out (``s.prune_model_path`` replaced by it)."""
    card = _bundle_for(bundle, split, tag_dropout)
    fold_of = {d: f for f, docs in enumerate(card["held_out"]) for d in docs}
    blocks: dict = {}
    order: list = []
    first: Table | None = None
    keys = []
    for f, name in enumerate(card["models"]):
        t = store.table(
            dataclasses.replace(s, prune_model_path=str(Path(bundle) / name)),
            split, tag_dropout, cache=cache,
        )  # fmt: skip
        docs = [t.keys[lo][0] for lo, _, _ in t.segs]
        if first is None:
            first, order = t, docs
        elif docs != order or t.columns != first.columns:
            raise ValueError(f"fold {f} table of {split} has other documents or columns")
        missing = sorted(set(docs) - set(fold_of))
        if missing:
            raise ValueError(f"documents in no fold of {bundle}: {missing[:5]}")
        for lo, hi, pairs in t.segs:
            d = t.keys[lo][0]
            if fold_of[d] == f:  # copies: a view would keep the whole fold table alive
                blocks[d] = (
                    t.X[lo:hi].copy(),
                    t.y[lo:hi].copy(),
                    t.groups[lo:hi],
                    t.keys[lo:hi],
                    pairs,
                )
        keys.append(t.meta["key"])
    if first is None:
        raise ValueError(f"prune_oof {bundle} lists no fold models")
    xs, ys, groups, rows, segs = [], [], [], [], []
    n = 0
    for d in order:
        x, y, g, k, pairs = blocks[d]
        xs.append(x)
        ys.append(y)
        groups += g
        rows += k
        segs.append((n, n + len(y), pairs))
        n += len(y)
    meta = {
        **first.meta,
        "key": {"prune_oof": sha1_hex(json.dumps(card, sort_keys=True))[:16], "folds": keys},
    }
    return Table(
        np.concatenate(xs) if xs else first.X[:0],
        np.concatenate(ys) if ys else first.y[:0],
        groups, rows, segs, first.columns, first.n_inkb, first.n_mentions, meta,
    )  # fmt: skip
