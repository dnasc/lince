"""Model cards: the sidecar JSON that binds a CatBoost model to its feature columns and settings."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from lince.core.settings import BFS_REMOVED, Settings
from lince.features.registry import LEAVES

log = logging.getLogger(__name__)

# settings that change the candidate set or the graph features a ranker was trained on
MODEL_BOUND_SETTINGS = (
    "max_depth",
    "max_out_degree",
    "prior_k",
    "partial_names_k",
    "acronym",
    "stem_fallback",
    "search_limit",
    "threshold_trigram",
    "heuristic_expansion",
    "affix_clean",
    "label_preprocess",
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
    "coref_links",
    "coref_model_path",
    "coref_threshold",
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


# the columns a "bfs" card took from the local subgraph that #281 removed
_BFS_COLUMNS = frozenset(LEAVES["csr_coherence"].columns + LEAVES["hits"].columns)


def bfs_exempt(path: Path | str, card: dict) -> bool:
    """True for a "bfs" card that uses no graph column (a stage-1 card), which serves unchanged;
    raises for any other "bfs" card. A card without graph_mode predates it, when "bfs" was the
    default."""
    if card.get("settings", {}).get("graph_mode", "bfs") != "bfs":
        return False
    if _BFS_COLUMNS & set(card.get("features", ())):
        raise ValueError(f"{path}: {BFS_REMOVED}")
    return True


def model_card_path(model_path: str) -> str:
    return model_path + ".json"


PATH_SETTINGS = (
    "model_path",
    "model2_path",
    "dense_path",
    "kge_path",
    "gnn_path",
    "prune_model_path",
    "team_path",
    "type_path",
    "graph_dir",
    "tcoh_path",
    "cbd_path",
)


def _used_paths(stored: dict) -> list[str]:
    """Relative artefact paths the card's settings read (``model_path`` is the card's sibling)."""
    keys = [
        "dense_path",
        "kge_path",
        "gnn_path",
        "prune_model_path",
        "team_path",
        "type_path",
        "cbd_path",
    ]
    if stored.get("second_pass"):
        keys.append("model2_path")
    extra = set(stored.get("graph_extra") or ())
    if extra - {"tc"}:
        keys.append("graph_dir")
    if "tc" in extra:
        keys.append("tcoh_path")
    return [v for k in keys if isinstance(v := stored.get(k), str) and not Path(v).is_absolute()]


def card_root(card_file: Path, stored: dict) -> Path | None:
    """The directory the card's relative artefact paths were written against, or None.

    Training runs from the repository root, so ``data/kb/x.cbm.json`` names ``data/kb/dense/...``:
    the root is the nearest of the card's directory and its parents that holds every one of them.
    """
    here = card_file.resolve().parent
    rel = _used_paths(stored)
    return next((d for d in (here, *here.parents) if all((d / p).exists() for p in rel)), None)


# roots given with --card-root: the prune card and check_model_card resolve against them too
_GIVEN_ROOTS: set[Path] = set()


def serving_settings(card_path: str, root: str | None = None) -> Settings:
    return serving_card(card_path, root)[0]


def serving_card(card_path: str, root: str | None = None) -> tuple[Settings, Path]:
    """The settings recorded in a standalone ranker's model card, and the directory its
    relative artefact paths resolve against: ``root`` when given, else ``card_root``, never the
    working directory."""
    path = Path(card_path).absolute()
    model = path.with_suffix("")
    if path.suffix != ".json" or not model.is_file():
        raise ValueError(f"{path}: expected a model sidecar next to its ranker file")
    try:
        card = json.loads(path.read_text())
        stored = card["settings"]
        unknown = sorted(set(stored) - set(Settings.__dataclass_fields__))
        settings = {k: tuple(v) if isinstance(v, list) else v for k, v in stored.items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{path}: invalid ranker card ({exc})") from exc
    if bfs_exempt(path, card):
        settings.pop("graph_mode", None)
    if unknown:
        raise ValueError(f"{path}: settings unknown to this version of lince: {unknown}")
    if root is not None:
        base = Path(root).absolute()
        missing = [p for p in _used_paths(stored) if not (base / p).exists()]
        if missing:
            raise ValueError(f"{path}: artefacts {missing} are not under --card-root {base}")
        _GIVEN_ROOTS.add(base)
    else:
        found = card_root(path, stored)
        if found is None:
            raise ValueError(
                f"{path}: artefacts {_used_paths(stored)} are not under the card's directory "
                "or any of its parents (--card-root names another directory)"
            )
        base = found
    log.info("%s: artefact paths resolve against %s", path, base)
    for k in PATH_SETTINGS:
        if isinstance(value := settings.get(k), str):
            settings[k] = str(base / value)
    return Settings(**{**settings, "algorithm": "ranker", "model_path": str(model)}), base


def check_card_kb(card_path: str, fingerprint: dict, allow_mismatch: bool = False) -> None:
    """Refuse a KB other than the one the card was trained on (``kb.fingerprint``).

    Deltas raise the version and change the counts; a re-ingest restarts at version 0. So a
    higher version is the training KB plus deltas, and a lower one, or the same one with other
    counts, is another KB."""
    kb = json.loads(Path(card_path).read_text()).get("kb")
    if kb is not None and not isinstance(kb, dict):
        raise ValueError(f"{card_path}: invalid ranker card (kb is not an object)")
    want = (kb or {}).get("fingerprint")
    why = ""
    if not isinstance(want, dict):
        why = f"{card_path}: the card records no KB fingerprint"
    else:
        was, now = want.get("version", 0), fingerprint.get("version", 0)
        diff = {
            k: (v, fingerprint.get(k))
            for k, v in want.items()
            if k != "version" and fingerprint.get(k) != v
        }
        if now < was:
            why = f"{card_path}: KB version {now} is older than the card's {was}"
        elif now == was and diff:
            why = f"{card_path}: KB differs from training at version {now} (card, now): {diff}"
        elif now > was:
            log.warning(
                "%s: KB at version %s, card trained at %s: serving with the deltas since training",
                card_path,
                now,
                was,
            )
    if why and not allow_mismatch:
        raise ValueError(f"{why}; pass --allow-kb-mismatch to serve it anyway")
    if why:
        log.warning("%s (served anyway: --allow-kb-mismatch)", why)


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


def _same(key: str, was, now, roots: list[Path]) -> bool:
    """Card paths are relative to its root, serving paths to the working directory."""
    if (
        was == now
        or key not in PATH_SETTINGS
        or not (isinstance(was, str) and isinstance(now, str))
    ):
        return was == now
    return any((root / was).resolve() == Path(now).resolve() for root in roots)


def _sha256(path: str | None) -> str | None:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None


def _check_pair(card: dict, settings: Settings, ignore: tuple[str, ...]) -> tuple[str, ...]:
    """A bundle's pair model moves with the project, so its hash binds, not its path."""
    if not card.get("pair_model_sha256"):
        return ignore
    if _sha256(settings.coref_model_path) != card["pair_model_sha256"]:
        raise ValueError("pairwise coreference model differs from the one used in training")
    return (*ignore, "coref_model_path")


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
    if bfs_exempt(card_file, card):
        ignore = (*ignore, "graph_mode")
    if tuple(card["features"]) != tuple(features):
        raise ValueError(
            f"model {model_path} was trained on features {card['features']}, "
            f"this code computes {list(features)}"
        )
    fields, old = Settings.__dataclass_fields__, card["settings"]  # old cards lack newer flags
    was = {k: old.get(k, fields[k].default) for k in MODEL_BOUND_SETTINGS}
    was = {k: tuple(v) if isinstance(v, list) else v for k, v in was.items()}  # JSON lists
    ignore = _check_pair(card, settings, ignore)
    if "team_path" not in ignore and check_team_rule(card, settings.team_path):
        ignore = (*ignore, "team_path")
    found = card_root(card_file, old)
    roots = [*_GIVEN_ROOTS, *([found] if found else []), Path.cwd()]
    diff = {
        k: (was[k], getattr(settings, k))
        for k in MODEL_BOUND_SETTINGS
        if k not in ignore and not _same(k, was[k], getattr(settings, k), roots)
    }
    if diff:
        raise ValueError(f"settings differ from training (card, now): {diff}")
    if card.get("prune_model_sha256") != _sha256(settings.prune_model_path):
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
