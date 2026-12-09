"""The experiment config (``lince experiment FILE.yaml``): typed, validated at load.

Schema and meaning of each key: ``docs/experiments.md`` and the ``experiments.runner`` docstring.
Defaults are the values a key takes when the file leaves it out (or sets it to null).
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BeforeValidator, TypeAdapter, ValidationError, model_validator

from lince.core.configmodel import StrictModel
from lince.core.settings import Settings

_SETTINGS = TypeAdapter(Settings)


def _check_settings(d: dict[str, Any]) -> dict[str, Any]:
    """Field names and value types of ``Settings`` overrides; the values themselves are kept as given."""
    bad = sorted(set(d) - set(Settings.__dataclass_fields__))
    if bad:
        raise ValueError(f"unknown Settings fields: {bad}")
    try:
        _SETTINGS.validate_python(d)
    except ValidationError as exc:
        e = exc.errors()[0]
        raise ValueError(f"Settings field {e['loc'][0]!r}: {e['msg']}") from None
    return d


SettingsOverrides = Annotated[dict[str, Any], AfterValidator(_check_settings)]
Names = Annotated[tuple[str, ...], BeforeValidator(lambda v: [v] if isinstance(v, str) else v)]


class _Spec(StrictModel):
    @model_validator(mode="before")
    @classmethod
    def _null_is_default(cls, data: Any) -> Any:
        """``key:`` with no value means the default, as the untyped reader's ``raw.get(k) or {}`` did."""
        if not isinstance(data, dict):
            return data
        fields = cls.model_fields
        return {
            k: v
            for k, v in data.items()
            if v is not None or (k in fields and fields[k].default is None)
        }


class CatBoostParams(_Spec):
    iterations: int = 1500
    depth: int = 6
    learning_rate: float = 0.05
    loss: str = "YetiRank"
    od_wait: int = 100
    threads: int = 8


class CatBoostOverrides(_Spec):
    iterations: int | None = None
    depth: int | None = None
    learning_rate: float | None = None
    loss: str | None = None
    od_wait: int | None = None
    threads: int | None = None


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
    seeds: tuple[int, ...] = (0,)
    splits: Splits = Splits()
    catboost: CatBoostParams = CatBoostParams()
    tag_dropout: float = 0.3
    second_folds: int = 5
