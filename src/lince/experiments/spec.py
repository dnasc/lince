"""An experiment file resolved: the base ``Settings`` and one ``Variant`` per change, with the
feature columns and the extraction group of each (``runner`` has the YAML schema)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from lince.core.configmodel import describe
from lince.experiments.config import BaseSpec, CatBoostParams, ExperimentConfig, Splits, VariantSpec
from lince.features import cache as featcache
from lince.features.registry import SECOND_COLUMNS, feature_columns, switch_off, switch_on
from lince.ranking.disambiguate import Settings, model_card_path


class ExperimentError(ValueError):
    pass


@dataclass
class Variant:
    name: str
    settings: Settings  # drop_features expresses the column selection
    ops: tuple[str, ...] = ()
    loss: str | None = None
    catboost: dict = field(default_factory=dict)
    columns: tuple[str, ...] = ()
    noop_of: str | None = (
        None  # name of the variant it duplicates (e.g. "-coref" when coref is off)
    )
    extraction: str = ""  # id of the extraction group (candidate-shaping settings)
    second: tuple[
        str, ...
    ] = ()  # SECOND_COLUMNS the second-stage model adds (empty: no second stage)
    prune_oof: str | None = None  # bundle of fold prune models for the train split's table
    extra_train: tuple[str, ...] = ()  # corpora appended to the train table for this variant only


@dataclass
class Experiment:
    name: str
    path: Path
    config_hash: str
    kb: str | None
    project: str | None
    wikidata: bool
    base: Settings
    variants: list[Variant]
    seeds: list[int]
    splits: Splits
    catboost: CatBoostParams
    tag_dropout: float
    description: str | None = None
    second_folds: int = 5


def _tuple(v: Any) -> Any:
    return tuple(_tuple(x) for x in v) if isinstance(v, list) else v


def base_settings(base: BaseSpec, project: str | None = None):
    """``Settings`` of the experiment's base: model card, project profile, or plain field values."""
    import dataclasses as dc

    d: dict = {}
    if base.card is not None:
        card = json.loads(Path(model_card_path(base.card)).read_text())["settings"]
        d.update({k: v for k, v in card.items() if k in Settings.__dataclass_fields__})
    d.update(base.settings)
    if project and base.card is None:
        from lince.project.project import Project

        s = Project.open(project).settings(base.profile)
        s = dc.replace(s, **{k: _tuple(v) for k, v in d.items()})
    else:
        s = Settings(**{k: _tuple(v) for k, v in d.items()})
    # features are extracted with the plain "hits" pipeline; the model is what the experiment trains
    return dc.replace(s, algorithm="hits", model_path=None, model2_path=None, second_pass=False)


def apply_ops(s, ops, artefacts: dict | None = None):
    for op in ops:
        if op[:1] == "-":
            s = switch_off(s, op[1:])
        elif op[:1] == "+":
            s = switch_on(s, op[1:], artefacts)
        else:
            raise ExperimentError(f"change {op!r} must start with + or -")
    return s


def extraction_id(s) -> str:
    """Identity of everything in ``Settings`` except the sliceable groups and non-feature fields."""
    d = featcache.extraction_settings(s)
    return featcache.sha1_hex(json.dumps(d, sort_keys=True, default=str))[:10]


def _parse_variant(item: VariantSpec, base, artefacts) -> Variant:
    ops = item.op_list()
    name = item.name or " ".join(ops)
    if not name:
        raise ExperimentError(f"variant {item!r} has no name and no change")
    s = base
    try:
        if item.settings:
            s = dataclasses.replace(s, **{k: _tuple(v) for k, v in item.settings.items()})
        s = apply_ops(s, ops, artefacts)
        s.validate_pruning_coref()
    except ValueError as exc:
        raise ExperimentError(f"variant {name!r}: {exc}") from exc
    if item.prune_oof and not s.prune_model_path:
        raise ExperimentError(f"variant {name!r}: prune_oof needs prune_model_path")
    if item.extra_train and item.second_pass:
        raise ExperimentError(f"variant {name!r}: extra_train cannot be combined with second_pass")
    oof = f"+oof:{item.prune_oof}" if item.prune_oof else ""
    return Variant(
        name,
        s,
        ops,
        item.loss,
        item.catboost.model_dump(exclude_none=True),
        feature_columns(s),
        extraction=extraction_id(s) + oof,
        second=_parse_second(item.second_pass, name),
        prune_oof=item.prune_oof,
        extra_train=item.extra_train,
    )


def _parse_second(spec, name: str) -> tuple[str, ...]:
    """``second_pass: true`` (all SECOND_COLUMNS) or a list of them; empty when absent or false."""
    if not spec:
        return ()
    cols = SECOND_COLUMNS if spec is True else tuple(spec)
    bad = sorted(set(cols) - set(SECOND_COLUMNS))
    if bad:
        raise ExperimentError(f"variant {name!r}: unknown second-pass columns {bad}")
    return tuple(c for c in SECOND_COLUMNS if c in cols)


def parse_experiment(raw: dict, path: str | Path = "<memory>") -> Experiment:
    try:
        cfg = ExperimentConfig.model_validate(raw)
    except ValidationError as exc:
        raise ExperimentError(describe(exc, str(path))) from exc
    try:
        base = base_settings(cfg.base, cfg.project)
        base.validate_pruning_coref()
    except ValueError as exc:
        raise ExperimentError(f"{path}: base: {exc}") from exc
    variants = [
        Variant("base", base, (), None, {}, feature_columns(base), extraction=extraction_id(base))
    ]
    for item in cfg.variants:
        v = _parse_variant(item, base, cfg.base.artefacts)
        if any(v.name == o.name for o in variants):
            raise ExperimentError(f"duplicate variant name {v.name!r}")
        variants.append(v)
    for v in variants[
        1:
    ]:  # a variant identical to base (switching off a group that is off) is not run
        if (
            v.columns == variants[0].columns
            and v.extraction == variants[0].extraction
            and not v.loss
            and not v.catboost
            and not v.second
            and not v.extra_train
        ):
            v.noop_of = "base"
    canonical = json.dumps(raw, sort_keys=True, default=str)
    return Experiment(
        cfg.name,
        Path(path),
        hashlib.sha256(canonical.encode()).hexdigest()[:16],
        cfg.kb,
        cfg.project,
        cfg.wikidata,
        base,
        variants,
        list(cfg.seeds),
        cfg.splits,
        cfg.catboost,
        cfg.tag_dropout,
        cfg.description,
        cfg.second_folds,
    )


def load_experiment(path: str | Path) -> Experiment:
    import yaml

    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ExperimentError(f"{path}: expected a YAML mapping")
    return parse_experiment(raw, path)
