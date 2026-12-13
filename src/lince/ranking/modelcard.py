"""Model cards: the sidecar JSON that binds a CatBoost model to its feature columns and settings."""

from __future__ import annotations

import json
from pathlib import Path

from lince.core.settings import Settings

# settings that change the candidate set or the graph features a ranker was trained on
MODEL_BOUND_SETTINGS = (
    "max_depth",
    "max_out_degree",
    "prior_k",
    "partial_names_k",
    "search_limit",
    "threshold_trigram",
    "heuristic_expansion",
    "fuzzy_kind",
    "common_entities",
    "dense_k",
    "context_chars",
    "dense_pool",
    "dense_pop",
    "dense_gate",
    "prune_k",
    "prune_min",
    "prune_max",
    "graph_mode",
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


def model_card_path(model_path: str) -> str:
    return model_path + ".json"


def serving_settings(card_path: str) -> Settings:
    """Serve a standalone ranker with the settings recorded in its model card."""
    path = Path(card_path)
    model = path.with_suffix("")
    if path.suffix != ".json" or not model.is_file():
        raise ValueError(f"{path}: expected a model sidecar next to its ranker file")
    try:
        stored = json.loads(path.read_text())["settings"]
        settings = {
            key: tuple(value) if isinstance(value, list) else value
            for key, value in stored.items()
            if key in Settings.__dataclass_fields__
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{path}: invalid ranker card ({exc})") from exc
    return Settings(**{**settings, "algorithm": "ranker", "model_path": str(model)})


def _artefact_card(path: str | None) -> dict:
    return json.loads((Path(path) / "card.json").read_text()) if path else {}


def check_team_rule(card: dict, team_path: str | None) -> bool:
    """Validate a managed team's rule, which allows its directory to move with the project."""
    team = card.get("team") or {}
    if not team.get("managed"):
        return False
    if not team_path or team["rule"] != _artefact_card(team_path).get("rule"):
        raise ValueError("team flag rule differs from training")
    return True


def check_model_card(
    model_path: str, features: tuple[str, ...], settings: Settings, ignore: tuple[str, ...] = ()
) -> dict:
    """Refuse a model whose sidecar card does not match the serving features and settings."""
    card_file = Path(model_card_path(model_path))
    if not card_file.exists():
        raise ValueError(
            f"{card_file} missing: retrain with bench/train_ranker.py (it writes the card)"
        )
    card = json.loads(card_file.read_text())
    if tuple(card["features"]) != tuple(features):
        raise ValueError(
            f"model {model_path} was trained on features {card['features']}, "
            f"this code computes {list(features)}"
        )
    fields, old = Settings.__dataclass_fields__, card["settings"]  # old cards lack newer flags
    was = {k: old.get(k, fields[k].default) for k in MODEL_BOUND_SETTINGS}
    was = {k: tuple(v) if isinstance(v, list) else v for k, v in was.items()}  # JSON lists
    if "team_path" not in ignore and check_team_rule(card, settings.team_path):
        ignore = (*ignore, "team_path")
    diff = {
        k: (was[k], getattr(settings, k))
        for k in MODEL_BOUND_SETTINGS
        if k not in ignore and was[k] != getattr(settings, k)
    }
    if diff:
        raise ValueError(f"settings differ from training (card, now): {diff}")
    if card.get("prune_model_sha256") or settings.prune_model_path:
        import hashlib

        now = (
            hashlib.sha256(Path(settings.prune_model_path).read_bytes()).hexdigest()
            if settings.prune_model_path
            else None
        )
        if card.get("prune_model_sha256") != now:
            raise ValueError("stage-1 pruning model differs from the one used in training")
    if bool(card.get("kge")) != bool(settings.kge_path):
        raise ValueError(
            f"model trained {'with' if card.get('kge') else 'without'} graph embeddings (kge_path)"
        )
    if card.get("gnn") or settings.gnn_path:
        now = _artefact_card(settings.gnn_path).get("tower_sha256")
        if (card.get("gnn") or {}).get("tower_sha256") != now:
            raise ValueError("gnn embedding / context tower differs from training")
    if card.get("dense_model") or settings.dense_path:
        now = _artefact_card(settings.dense_path)["model"] if settings.dense_path else None
        if card.get("dense_model") != now:
            raise ValueError(
                f"dense encoder differs from training (card {card.get('dense_model')}, now {now})"
            )
    return card


def load_catboost(path: str):
    from catboost import CatBoost

    cb = CatBoost()
    cb.load_model(path)
    return cb


def load_ranker(settings: Settings, features: tuple[str, ...]):
    if not settings.model_path:
        raise ValueError("algorithm 'ranker' needs Settings.model_path")
    check_model_card(settings.model_path, features, settings)
    return load_catboost(settings.model_path)


def load_second_ranker(settings: Settings, features: tuple[str, ...]):
    import hashlib

    if not settings.model2_path:
        raise ValueError("second_pass needs Settings.model2_path")
    card = check_model_card(settings.model2_path, features, settings)
    sha = hashlib.sha256(Path(settings.model_path).read_bytes()).hexdigest()
    if card.get("first_model_sha256") != sha:
        raise ValueError("second-pass model was trained on another first-pass model")
    return load_catboost(settings.model2_path)
