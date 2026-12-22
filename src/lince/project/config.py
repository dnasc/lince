"""The project config (``lince build config.yaml``): typed, validated at load.

Field defaults are the values a key takes when the file leaves it out; ``docs/own-kg.md`` section 3 is
the reference. The resolved config (prefixes merged, CURIEs expanded) is what the manifest stores,
as ``model_dump(mode="json")``.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import warnings
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError, ValidationInfo, field_validator, model_validator

from lince.core.configmodel import Int, Number, StrictModel, describe
from lince.core.settings import Settings
from lince.kb.schema import RDF_TYPE, RDFS_LABEL, SKOS_ALT

PREFIXES = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "dct": "http://purl.org/dc/terms/",
    "dc": "http://purl.org/dc/elements/1.1/",
    "schema": "http://schema.org/",
    "foaf": "http://xmlns.com/foaf/0.1/",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
}

ARTEFACTS = ("descriptions", "dense", "coarse_types", "fine_types", "fastrp", "graph_aux", "team")

COARSE_TAGS = ("PER", "ORG", "LOC", "MISC")
Uris = tuple[str, ...]


class ConfigError(ValueError):
    pass


class KbSource(StrictModel):
    source: Literal["ntriples", "sql"] = "ntriples"  # ntriples also reads .ttl and friends (rdflib)
    files: tuple[str, ...] = ()  # paths or globs, relative to the config file
    sql: str | None = None  # SELECT s, p, o, is_lit [, lang]: runs in DuckDB (see ``setup``)
    setup: tuple[str, ...] = ()  # DuckDB statements run first (INSTALL/ATTACH ...) for source sql
    entity_namespace: str = "http://dbpedia.org/resource/"
    relation_namespace: str = "http://dbpedia.org/ontology/"
    # the label of each redirect / disambiguation page is also an alias of its target (DBpedia dumps)
    alt_labels_from_redirects: bool = False


class Predicates(StrictModel):
    label: Uris = (RDFS_LABEL,)  # main name: exact match
    alias: Uris = (SKOS_ALT,)  # alternative names: fuzzy match
    description: Uris = ()  # free text for dense vectors; not part of the graph
    type: Uris = (RDF_TYPE,)  # instance-of: rdf:type, P31, ...
    subclass: Uris = ()  # subclass-of: stored as type facts, not graph edges
    redirect: Uris = ()
    disambiguation: Uris = ()
    exclude: Uris = ()  # dropped entirely

    @field_validator("label")
    @classmethod
    def _one_label(cls, v: Uris) -> Uris:
        if not v:
            raise ValueError("needs at least one predicate")
        return v


class Encoder(StrictModel):
    model: str = "minishlab/potion-base-8M"
    max_seq: Int = 128

    @model_validator(mode="before")
    @classmethod
    def _from_name(cls, data: Any) -> Any:
        return {"model": data} if isinstance(data, str) else data


class Artefacts(StrictModel):
    descriptions: bool = True
    dense: bool = True
    coarse_types: bool = True
    fine_types: bool = True
    fastrp: bool = True
    graph_aux: bool = True
    team: bool = False


class FineTypes(StrictModel):
    size: Int = 1500
    min_count: Int = 2
    max_frac: Number = 0.6
    hops: Int = 4


class FastRP(StrictModel):
    dim: Int = 128
    weights: tuple[Number, ...] = (1, 1, 0.5)
    seed: Int = 0


class PriorConfig(StrictModel):
    alias_weight: Number = 0.1


class TrainConfig(StrictModel):
    prior_k: Int = 30
    max_out_degree: Int | None = 200
    prune_k: Int = 10
    prune_min: Int = 5
    prune_max: Int | None = None
    prune: Literal[True, False, "auto"] = "auto"
    iterations: Int = 500
    loss: str = "YetiRank"
    depth: Int = 6
    learning_rate: Number = 0.05
    tag_dropout: Number = 0.3
    dense_k: Int = 0
    # above 1 the gate never closes: lince prior's alias term gives p = 1 to any key one entity
    # carries, and with config D's 0.9 testa fell from 82.19 to 70.82 on that prior (#175)
    dense_gate: Number = 1.01
    use: tuple[Literal["dense", "kge"], ...] = ("dense", "kge")
    prior_folds: Int = 3
    # the pairwise coreference model links mentions in place of the AGDISTIS rewrite (#272, #274)
    coref: bool = False
    threads: Int = 4
    seed: Int = 0

    @model_validator(mode="after")
    def _adaptive_prune(self):
        Settings(
            prune_k=self.prune_k,
            prune_min=self.prune_min,
            prune_max=self.prune_max,
            coref=self.coref,
        )
        if self.prune_max is not None and self.prune is False:
            raise ValueError("adaptive pruning needs a stage-1 model")
        return self


class QualityProfile(StrictModel):
    cross_encoder: str | None = None
    threshold: Number = 0.0
    weight: Number = 1.0
    k: Int = 5
    window: Int = 300


class Profiles(StrictModel):
    quality: QualityProfile = QualityProfile()


class ProjectConfig(StrictModel):
    name: str = "project"
    output: str = "project"  # relative to the config file
    language: str | None = None  # keep literals tagged with this language (or untagged); None = all
    prefixes: dict[str, str] = Field(default_factory=dict, validate_default=True)
    kb: KbSource = KbSource()
    predicates: Predicates = Predicates()
    encoder: Encoder = Encoder()
    artefacts: Artefacts = Artefacts()
    coarse_types: dict[str, Uris] = {}  # PER / ORG / LOC / MISC -> classes; first match wins
    fine_types: FineTypes = FineTypes()
    fastrp: FastRP = FastRP()
    prior: PriorConfig = PriorConfig()
    train: TrainConfig = TrainConfig()
    profiles: Profiles = Profiles()

    @field_validator("prefixes")
    @classmethod
    def _builtin_prefixes(cls, v: dict[str, str]) -> dict[str, str]:
        return {**PREFIXES, **v}

    @field_validator("predicates", "coarse_types", mode="before")
    @classmethod
    def _expand_curies(cls, v: Any, info: ValidationInfo) -> Any:
        if not isinstance(v, dict):
            return v
        prefixes = info.data.get("prefixes", PREFIXES)
        return {
            k: [_expand(t, prefixes) for t in ([ts] if isinstance(ts, str) else ts)]
            if isinstance(ts, str | list | tuple)
            else ts
            for k, ts in v.items()
        }

    @field_validator("coarse_types")
    @classmethod
    def _coarse_tags(cls, v: dict[str, Uris]) -> dict[str, Uris]:
        bad = sorted(set(v) - set(COARSE_TAGS))
        if bad:
            raise ValueError(f"tags must be {'/'.join(COARSE_TAGS)}, got {bad}")
        return v

    @model_validator(mode="after")
    def _kb_has_input(self) -> ProjectConfig:
        if self.kb.source == "ntriples" and not self.kb.files:
            raise ValueError("kb.files is empty")
        if self.kb.source == "sql" and not self.kb.sql:
            raise ValueError("kb.sql is empty")
        return self

    def as_json(self) -> dict:
        return self.model_dump(mode="json")

    @classmethod
    def from_stored(cls, stored: dict, source: str) -> ProjectConfig:
        """The resolved config of a built project. Unknown keys are dropped with a warning and
        numbers are coerced: a project built by an earlier version still opens; ``build`` is strict."""
        data = copy.deepcopy(stored)
        try:
            return cls.model_validate(data, context={"stored": True})
        except ValidationError as exc:
            extra = [e["loc"] for e in exc.errors() if e["type"] == "extra_forbidden"]
            if len(extra) < exc.error_count():
                raise ConfigError(describe(exc, source)) from exc
        for loc in extra:
            parent = functools.reduce(lambda d, k: d[k], loc[:-1], data)
            del parent[loc[-1]]
        warnings.warn(
            f"{source}: ignoring keys this version does not know: "
            + ", ".join(sorted(".".join(map(str, loc)) for loc in extra)),
            stacklevel=2,
        )
        return cls.model_validate(data, context={"stored": True})


def _expand(term: Any, prefixes: dict[str, str]) -> Any:
    if not isinstance(term, str) or "://" in term or term.startswith("urn:"):
        return term
    pre, sep, local = term.partition(":")
    if sep and pre in prefixes:
        return prefixes[pre] + local
    raise ValueError(
        f"cannot expand {term!r}: use a full IRI or a prefix declared in `prefixes` "
        f"(built in: {', '.join(sorted(PREFIXES))})"
    )


def resolve_config(raw: dict | None, source: str = "<config>") -> ProjectConfig:
    """Defaults + validation + prefix expansion; ``ConfigError`` names each bad key and ``source``."""
    try:
        return ProjectConfig.model_validate(raw or {})
    except ValidationError as exc:
        raise ConfigError(describe(exc, source)) from exc


def load_config(path: str | Path) -> tuple[ProjectConfig, Path]:
    """Read a YAML (or JSON) config; returns (resolved config, directory it lives in)."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"{path}: no such file")
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        raw = json.loads(text)
    else:
        import yaml

        raw = yaml.safe_load(text)
    if raw is not None and not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    return resolve_config(raw, str(path)), path.resolve().parent


def config_hash(cfg: ProjectConfig) -> str:
    c = cfg.model_dump(mode="json", exclude={"output", "name"})
    if c["train"]["prune_max"] is None:
        del c["train"]["prune_min"], c["train"]["prune_max"]
    if not cfg.artefacts.team:
        del c["artefacts"]["team"]
    if c["train"]["dense_gate"] == TrainConfig.model_fields["dense_gate"].default:
        del c["train"]["dense_gate"]
    if not c["train"]["coref"]:
        del c["train"]["coref"]
    if not cfg.kb.alt_labels_from_redirects:
        del c["kb"]["alt_labels_from_redirects"]
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()
