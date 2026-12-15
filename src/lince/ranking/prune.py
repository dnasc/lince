"""Stage-1 pruning: a model over the cheap columns keeps the best ``prune_k`` candidates per mention
before the graph step."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

from lince.core.settings import Settings
from lince.ranking.modelcard import check_model_card, load_catboost, model_card_path

OOF_BUNDLE_CARD = "card.json"

# stage 1 runs before the graph step: graph settings don't bind it
PRUNE_UNBOUND_SETTINGS = (
    "graph_mode",
    "prune_k",
    "prune_min",
    "prune_max",
    "max_depth",
    "max_out_degree",
    "coref",
    "coref_k",
    "team_path",
    "type_path",
    "doc_context",
    "graph_extra",
    "mw_k",
    "mw_hub_cap",
    "ppr_iters",
    "ppr_alpha",
    "tcoh_path",
    "gnn_path",
    "cbd_path",
)


def load_prune_model(settings: Settings, features: tuple[str, ...]):
    check_model_card(
        settings.prune_model_path,
        features,
        dataclasses.replace(settings, prune_model_path=None, gnn_path=None),
        ignore=PRUNE_UNBOUND_SETTINGS,
    )
    return load_catboost(settings.prune_model_path)


def needs_pruning(settings: Settings, per_mention: list[list[int]]) -> bool:
    return bool(settings.prune_model_path) and any(len(c) > settings.prune_k for c in per_mention)


def _allocate(
    ranked: list[list[tuple[float, int, int]]], base: int, low: int, high: int
) -> list[set[int]]:
    """Reserve a floor, then spend the fixed-width budget by distance to each mention's leader."""
    kept = [{e for _, _, e in rows[:low]} for rows in ranked]
    remaining = sum(min(len(rows), base) for rows in ranked) - sum(map(len, kept))
    surplus = sorted(
        (score - rows[0][0], mi, order, e)
        for mi, rows in enumerate(ranked)
        for score, order, e in rows[low:high]
    )
    for _, mi, _, e in surplus[:remaining]:
        kept[mi].add(e)
    return kept


def keep_best(
    settings: Settings,
    per_mention: list[list[int]],
    seeds: list[int],
    pairs: list[tuple[int, int]],
    score,
    coref: dict | None,
) -> tuple[list[list[int]], list[int]]:
    """Select candidates by stage-1 score, with a fixed width or document budget."""
    by_m: dict[int, list[tuple[float, int, int]]] = {}
    for k, ((mi, e), sc) in enumerate(zip(pairs, score, strict=True)):
        by_m.setdefault(mi, []).append((-sc, k, e))
    ranked = [sorted(by_m.get(mi, [])) for mi in range(len(per_mention))]
    if settings.prune_max is not None:
        kept = _allocate(ranked, settings.prune_k, settings.prune_min, settings.prune_max)
    else:
        kept = [{e for _, _, e in rows[: settings.prune_k]} for rows in ranked]
        if coref is not None:
            for mi, (_j, _, info) in coref.items():
                kept[mi].update(e for e in per_mention[mi] if info.get(e, 999) < settings.coref_k)
    keep = {e for c in kept for e in c}
    # keep the original insertion order of candidates and seeds
    kept = [[e for e in c if e in k_] for c, k_ in zip(per_mention, kept, strict=True)]
    return kept, [e for e in seeds if e in keep]


def oof_bundle_card(bundle: str) -> dict:
    """The card of a bundle of fold prune models (``scripts/train_prune_oof.py``); refuses a fold model
    whose bytes are not the ones the card recorded."""
    path = Path(bundle) / OOF_BUNDLE_CARD
    if not path.exists():
        raise ValueError(f"{path} missing: build the bundle with scripts/train_prune_oof.py")
    card = json.loads(path.read_text())
    shas = card.get("models_sha256", {})
    for name in card.get("models", []):
        model = Path(bundle) / name
        sha = hashlib.sha256(model.read_bytes()).hexdigest() if model.exists() else None
        if sha is None or shas.get(name) != sha:
            raise ValueError(f"{model}: missing or not the fold model {path} recorded")
    return card


def check_stage1_training(
    settings: Settings,
    train_split: str,
    allow_in_sample: bool = False,
    prune_oof: str | None = None,
) -> None:
    """Refuse to train a ranker on the stage1 columns when the prune model's scores are in-sample on
    the training split (#87). The card that declares the splits its scores are out-of-fold for, in
    ``oof_for`` (split names as the experiment's ``splits.train`` gives them), is the prune model's,
    or with ``prune_oof`` the card of the fold bundle, which must be fitted for that prune model.
    Serving a model that has the columns is not checked."""
    if not settings.stage1_score or allow_in_sample:
        return
    card = {}
    if prune_oof:
        card = oof_bundle_card(prune_oof)
        parent = settings.prune_model_path
        sha = hashlib.sha256(Path(parent).read_bytes()).hexdigest() if parent else None
        if card.get("parent_sha256") != sha:
            raise ValueError(
                f"prune_oof {prune_oof} was fitted for another prune model than {parent}"
            )
    elif settings.prune_model_path and Path(model_card_path(settings.prune_model_path)).exists():
        card = json.loads(Path(model_card_path(settings.prune_model_path)).read_text())
    if train_split not in card.get("oof_for", []):
        raise ValueError(
            f"stage1_score: the prune model's card does not list {train_split!r} in oof_for, so its "
            "scores may be in-sample on the ranker's training rows (#87; the group cost about 2 "
            "testb points in docs/spikes/2026-12-10-prune-s1.md). Train with a bundle of fold "
            "models (prune_oof, scripts/train_prune_oof.py) that declares that split."
        )
