"""The experiment config (``lince experiment FILE.yaml``): typed, validated at load.

Schema and meaning of each key: ``docs/experiments.md`` and the ``experiments.runner`` docstring.
Defaults are the values a key takes when the file leaves it out (or sets it to null).
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, get_type_hints

from pydantic import AfterValidator, BeforeValidator, TypeAdapter, ValidationError, model_validator

from lince.core.configmodel import Int, Number, StrictModel
from lince.core.settings import Settings

_SETTING_TYPES = {name: TypeAdapter(typ) for name, typ in get_type_hints(Settings).items()}
_PRUNE_WIDTHS = {"prune_min", "prune_k", "prune_max"}


def _check_settings(d: dict[str, Any]) -> dict[str, Any]:
    """Field names and value types of ``Settings`` overrides; the values themselves are kept as given."""
    bad = sorted(set(d) - _SETTING_TYPES.keys())
    if bad:
        raise ValueError(f"unknown Settings fields: {bad}")
    for name, value in d.items():
        try:
            _SETTING_TYPES[name].validate_python(value, strict=name in _PRUNE_WIDTHS)
        except ValidationError as exc:
            raise ValueError(f"Settings field {name!r}: {exc.errors()[0]['msg']}") from None
    return d


SettingsOverrides = Annotated[dict[str, Any], AfterValidator(_check_settings)]
Names = Annotated[tuple[str, ...], BeforeValidator(lambda v: [v] if isinstance(v, str) else v)]


class _Spec(StrictModel):
    @model_validator(mode="before")
    @classmethod
    def _null_is_default(cls, data: Any) -> Any:
        """``key:`` with no value means the field's default."""
        if not isinstance(data, dict):
            return data
        fields = cls.model_fields
        return {
            k: v
            for k, v in data.items()
            if v is not None or (k in fields and fields[k].default is None)
        }


class CatBoostParams(_Spec):
    iterations: Int = 1500
    depth: Int = 6
    learning_rate: Number = 0.05
    loss: str = "YetiRank"
    od_wait: Int = 100
    threads: Int = 8


class CatBoostOverrides(_Spec):
    iterations: Int | None = None
    depth: Int | None = None
    learning_rate: Number | None = None
    loss: str | None = None
    od_wait: Int | None = None
    threads: Int | None = None


class Splits(_Spec):
    train: str = "train"
    select: str = "testa"
    report: Names = ("testb", "kore50", "reuters128")


class BaseSpec(_Spec):
    card: str | None = None  # inherit Settings from a model card
    profile: Literal["classic", "fast", "quality"] = "fast"  # with ``project:`` and no card
    settings: SettingsOverrides = {}
    artefacts: dict[str, str] = {}  # where "+group" finds its artefact (features/registry.py)


class VariantSpec(_Spec):
    name: str | None = None
    change: str | tuple[str, ...] | None = None  # "+a -b" or a list of ops
    ops: str | tuple[str, ...] | None = None  # older spelling of ``change``
    settings: SettingsOverrides = {}
    loss: str | None = None
    catboost: CatBoostOverrides = CatBoostOverrides()
    second_pass: bool | tuple[str, ...] = False
    prune_oof: str | None = (
        None  # fold prune models for the train split (scripts/train_prune_oof.py)
    )
    extra_train: Names = ()  # corpora whose rows are appended to the train split's (issue #4)

    @model_validator(mode="before")
    @classmethod
    def _from_change(cls, data: Any) -> Any:
        if isinstance(data, str):
            return {"change": data}
        if not isinstance(data, dict):
            raise ValueError(f"variant {data!r}: expected a string or a mapping")  # noqa: TRY004 (pydantic wants ValueError)
        return data

    def op_list(self) -> tuple[str, ...]:
        change = self.change if self.change is not None else (self.ops or "")
        return tuple(change.replace(",", " ").split() if isinstance(change, str) else change)


class ExperimentConfig(_Spec):
    name: str  # results go to experiments/<name>/
    description: str | None = None
    kb: str | None = None
    project: str | None = None  # a directory made by `lince build`, instead of kb
    wikidata: bool = False
    base: BaseSpec = BaseSpec()
    variants: tuple[VariantSpec, ...] = ()
    seeds: tuple[Int, ...] = (0,)
    splits: Splits = Splits()
    catboost: CatBoostParams = CatBoostParams()
    tag_dropout: Number = 0.3
    second_folds: Int = 5
