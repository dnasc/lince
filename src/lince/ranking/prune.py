"""Stage-1 pruning: a model over the cheap columns keeps the best ``prune_k`` candidates per mention
before the graph step."""

from __future__ import annotations

import dataclasses

from lince.core.settings import Settings
from lince.ranking.modelcard import check_model_card, load_catboost

# stage 1 runs before the graph step: graph settings don't bind it
PRUNE_UNBOUND_SETTINGS = (
    "graph_mode",
    "prune_k",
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


def keep_best(
    settings: Settings,
    per_mention: list[list[int]],
    seeds: list[int],
    pairs: list[tuple[int, int]],
    score,
    coref: dict | None,
) -> tuple[list[list[int]], list[int]]:
    """Keep the ``prune_k`` best candidates per mention by the stage-1 ``score`` of each pair."""
    by_m: dict[int, list[tuple[float, int, int]]] = {}
    for k, ((mi, e), sc) in enumerate(zip(pairs, score, strict=True)):
        by_m.setdefault(mi, []).append((-sc, k, e))
    kept = [
        [e for _, _, e in sorted(by_m.get(mi, []))[: settings.prune_k]]
        for mi in range(len(per_mention))
    ]
    if coref is not None:  # stage 1 knows nothing about coreference: borrowed candidates survive it
        for mi, (_j, _, info) in coref.items():
            kept[mi] += [
                e
                for e in per_mention[mi]
                if info.get(e, 999) < settings.coref_k and e not in kept[mi]
            ]
    keep = {e for c in kept for e in c}
    # keep the original insertion order of candidates and seeds
    kept = [[e for e in c if e in set(k_)] for c, k_ in zip(per_mention, kept, strict=True)]
    return kept, [e for e in seeds if e in keep]
