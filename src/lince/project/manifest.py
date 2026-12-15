"""``manifest.json``: what a project directory holds, written by one method per step.

``lince build`` records the KB, each artefact and the alias-only prior; ``lince prior`` the prior;
``lince train`` the models; ``lince refresh`` (and the online refresher) the KB version the
artefacts describe.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from lince.core.configmodel import describe


class ManifestError(ValueError):
    pass


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class _Entry(BaseModel):
    # Keys this version does not know are kept, so opening and saving a project written by a newer
    # version does not lose them; a manifest is a record, not input to validate strictly.
    model_config = ConfigDict(extra="allow")


class KbEntry(_Entry):
    path: str = "kb/kb.duckdb"
    params: dict[str, Any] = {}
    stats: dict[str, Any] = {}
    fingerprint: dict[str, Any] = {}
    built: str | None = None
    seconds: float | None = None


class ArtefactEntry(_Entry):
    path: str
    params: dict[str, Any] = {}
    kb: dict[str, Any] | None = None
    summary: str = ""
    built: str | None = None
    rows: int | None = None
    model: str | None = None
    dim: int | None = None
    counts: dict[str, int] | None = None
    vocab: int | None = None


class PriorEntry(_Entry):
    sources: list[dict[str, Any]] = []
    alias_weight: float | None = None
    stats: dict[str, Any] = {}
    summary: str | None = None
    corpus_sha256: str | None = None
    kb: dict[str, Any] | None = None
    built: str | None = None


class ModelEntry(_Entry):
    path: str
    sha256: str
    card: str | None = None
    dev_accuracy: float | None = None
    features: int | None = None
    trained: str | None = None


class RefreshEntry(_Entry):
    version: int | None = None
    mode: str = "build"
    full_version: int | None = None
    stale_fraction: float = 0.0
    full_recommended: bool = False
    full_required: str = ""


def _dump(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", exclude_unset=True)
    if isinstance(value, dict):
        return {k: _dump(v) for k, v in value.items()}
    return value


class Manifest(BaseModel):
    """Written keys follow the field order below, whatever order the steps ran in."""

    model_config = ConfigDict(extra="allow", validate_by_name=True)

    schema_version: int | None = Field(
        default=None, validation_alias="schema", serialization_alias="schema"
    )
    lince: str | None = None
    created: str | None = None
    updated: str | None = None
    config: dict[str, Any] = {}
    config_hash: str | None = None
    kb: KbEntry | None = None
    artefacts: dict[str, ArtefactEntry] = {}
    prior: PriorEntry | None = None
    refresh: RefreshEntry | None = None
    models: dict[str, ModelEntry] = {}

    @field_validator("kb", "prior", "refresh", mode="before")
    @classmethod
    def _empty_is_absent(cls, v: Any) -> Any:
        return v or None

    @classmethod
    def read(cls, path: Path) -> Manifest:
        """A manifest written by any earlier version: missing keys take their defaults."""
        try:
            return cls.model_validate(json.loads(path.read_text()))
        except ValidationError as exc:
            raise ManifestError(describe(exc, str(path))) from exc

    def as_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, field in type(self).model_fields.items():
            value = getattr(self, name)
            if value is not None:
                out[field.serialization_alias or name] = _dump(value)
        out.update(self.model_extra or {})
        return out

    def write(self, root: Path) -> None:
        tmp = root / "manifest.json.tmp"
        tmp.write_text(json.dumps(self.as_json(), indent=1, ensure_ascii=False))
        tmp.replace(root / "manifest.json")

    def built_version(self) -> int:
        """KB version the artefacts were last built or refreshed for, by their fingerprints."""
        return min(
            (a.kb.get("version", 0) for a in self.artefacts.values() if a.kb),
            default=0,
        )

    def touch(self) -> None:
        self.updated = now()

    def start_build(self, lince_version: str) -> None:
        if self.created is None:
            self.created = now()
        self.lince = lince_version

    def stamp_config(self, config: dict[str, Any], config_hash: str, schema: int) -> None:
        self.schema_version, self.config, self.config_hash = schema, config, config_hash

    def record_kb(self, params: dict, stats: dict, fingerprint: dict, seconds: float) -> None:
        self.kb = KbEntry(
            path="kb/kb.duckdb",
            params=params,
            stats=stats,
            fingerprint=fingerprint,
            built=now(),
            seconds=seconds,
        )

    def record_artefact(
        self, name: str, path: str, params: dict, kb: dict | None, summary: str, **extra: Any
    ) -> None:
        self.artefacts[name] = ArtefactEntry(
            path=path, params=params, kb=kb, summary=summary, built=now(), **extra
        )

    def record_full_build(self) -> None:
        """The KB version the artefacts were built for, from which ``stale_fraction`` counts."""
        at = self.built_version()
        self.refresh = RefreshEntry(version=at, mode="build", full_version=at)

    def invalidate(self) -> None:
        """Forget everything keyed by the entity ids of a KB that is being rebuilt."""
        self.kb, self.prior, self.refresh = None, None, None
        self.artefacts, self.models = {}, {}

    def record_alias_prior(self, alias_weight: float, stats: dict, kb: dict) -> None:
        self.prior = PriorEntry(
            sources=[],
            alias_weight=alias_weight,
            stats=stats,
            summary=f"aliases only: {stats['pairs']} pairs",
            corpus_sha256=None,
            kb=kb,
        )

    def record_prior(
        self, sources: list[dict], alias_weight: float, stats: dict, kb: dict, summary: str
    ) -> PriorEntry:
        self.prior = PriorEntry(
            sources=sources,
            alias_weight=alias_weight,
            stats=stats,
            kb=kb,
            summary=summary,
            built=now(),
        )
        return self.prior

    def prior_sources(self) -> list[dict]:
        return self.prior.sources if self.prior else []

    def record_model(
        self, name: str, path: str, sha256: str, dev_accuracy: float, **extra: Any
    ) -> None:
        self.models[name] = ModelEntry(
            path=path, sha256=sha256, card=f"{path}.json", dev_accuracy=dev_accuracy, **extra
        )

    def drop_model(self, name: str) -> None:
        self.models.pop(name, None)

    def record_refresh(
        self,
        fingerprint: dict,
        version: int,
        mode: str,
        full_version: int,
        stale_fraction: float,
        full_recommended: bool,
    ) -> RefreshEntry:
        for a in self.artefacts.values():
            a.kb = fingerprint
        self.refresh = RefreshEntry(
            version=version,
            mode=mode,
            full_version=full_version,
            stale_fraction=stale_fraction,
            full_recommended=full_recommended,
        )
        return self.refresh

    def record_refused(self, reason: str) -> None:
        """An online refresh was refused until ``lince refresh --full`` (``lince info``)."""
        if self.refresh is None:
            self.refresh = RefreshEntry()
        self.refresh.full_recommended = True
        self.refresh.full_required = reason
