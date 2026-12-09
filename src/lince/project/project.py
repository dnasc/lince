"""Declarative projects: one config file -> a directory with every artefact and a manifest.

    lince build config.yaml        # KB, descriptions, dense vectors, types, FastRP, graph aux
    lince prior  DIR corpus.jsonl  # p(e|m) from aliases + an annotated corpus
    lince train  DIR train.jsonl --dev dev.jsonl
    lince disambiguate --project DIR --profile fast "<entity>Santos</entity> ..."

Layout of a project directory::

    manifest.json   versions, fingerprints, config hash, one entry per artefact / model
    config.json     the resolved config
    kb/             kb.duckdb (+ .csr/ and .index/ caches)
    work/           triples.parquet (normalised source triples), converted N-Triples
    descriptions.parquet, dense/, kge/, graph/, types/, prior/, models/

See ``docs/own-kg.md`` for the config reference.
"""

from __future__ import annotations

import dataclasses
import glob
import hashlib
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from lince.artefacts.refresh import stale_fraction
from lince.core.text import sql_str
from lince.kb.schema import ALT, DISAMB, RDF_TYPE, RDFS_LABEL, REDIRECT, SKOS_ALT, Config
from lince.kb.store import KnowledgeBase

SCHEMA_VERSION = 1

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

ARTEFACTS = ("descriptions", "dense", "coarse_types", "fine_types", "fastrp", "graph_aux")

DEFAULTS: dict = {
    "name": "project",
    "output": "project",  # relative to the config file
    "language": None,  # keep labels / descriptions tagged with this language (or untagged); None = all
    "prefixes": {},
    "kb": {
        "source": "ntriples",  # "ntriples" (also .ttl and friends via rdflib) or "sql"
        "files": [],  # paths or globs, relative to the config file
        "sql": None,  # SELECT s, p, o, is_lit [, lang]: runs in DuckDB (see ``setup``)
        "setup": [],  # DuckDB statements run first (INSTALL/ATTACH ...) for source "sql"
        "entity_namespace": "http://dbpedia.org/resource/",
        "relation_namespace": "http://dbpedia.org/ontology/",
    },
    "predicates": {
        "label": [RDFS_LABEL],  # main name: exact match
        "alias": [SKOS_ALT],  # alternative names: fuzzy match
        "description": [],  # free text for dense vectors; not part of the graph
        "type": [RDF_TYPE],  # instance-of: rdf:type, P31, ...
        "subclass": [],  # subclass-of: rdfs:subClassOf, P279, ... (stored as type facts, not graph edges)
        "redirect": [],
        "disambiguation": [],
        "exclude": [],  # dropped entirely
    },
    "encoder": {"model": "minishlab/potion-base-8M", "max_seq": 128},
    "artefacts": dict.fromkeys(ARTEFACTS, True),
    "coarse_types": {},  # PER / ORG / LOC / MISC -> [class URIs]
    "fine_types": {"size": 1500, "min_count": 2, "max_frac": 0.6, "hops": 4},
    "fastrp": {"dim": 128, "weights": [1, 1, 0.5], "seed": 0},
    "prior": {"alias_weight": 0.1},
    "train": {
        "prior_k": 30,
        "max_out_degree": 200,
        "prune_k": 10,
        "prune": "auto",
        "iterations": 500,
        "loss": "YetiRank",
        "depth": 6,
        "learning_rate": 0.05,
        "tag_dropout": 0.3,
        "dense_k": 0,
        "use": ["dense", "kge"],
        "prior_folds": 3,
        "threads": 4,
        "seed": 0,
    },
    "profiles": {
        "quality": {"cross_encoder": None, "threshold": 0.0, "weight": 1.0, "k": 5, "window": 300}
    },
}


class ConfigError(ValueError):
    pass


class ProjectError(RuntimeError):
    """A project is missing an artefact a profile needs (the message says what to run)."""


# ----- config ---------------------------------------------------------------------------------
def _merge(base: dict, over: dict, path: str = "") -> dict:
    out = dict(base)
    for k, v in over.items():
        if k not in base:
            raise ConfigError(f"unknown config key {path}{k!r}; known: {sorted(base)}")
        if (
            isinstance(base[k], dict)
            and isinstance(v, dict)
            and k not in ("prefixes", "coarse_types", "profiles")
        ):
            out[k] = _merge(base[k], v, f"{path}{k}.")
        else:
            out[k] = v
    return out


def _expand(term: str, prefixes: dict[str, str]) -> str:
    if "://" in term or term.startswith("urn:"):
        return term
    pre, sep, local = term.partition(":")
    if sep and pre in prefixes:
        return prefixes[pre] + local
    raise ConfigError(
        f"cannot expand {term!r}: use a full IRI or a prefix declared in `prefixes` "
        f"(built in: {', '.join(sorted(PREFIXES))})"
    )


def resolve_config(raw: dict) -> dict:
    """Defaults + validation + prefix expansion. Returns a plain JSON-able dict."""
    cfg = _merge(DEFAULTS, raw or {})
    prefixes = {**PREFIXES, **cfg["prefixes"]}
    cfg["prefixes"] = prefixes
    for k, v in cfg["predicates"].items():
        cfg["predicates"][k] = [_expand(t, prefixes) for t in ([v] if isinstance(v, str) else v)]
    cfg["coarse_types"] = {
        t: [_expand(c, prefixes) for c in cs] for t, cs in cfg["coarse_types"].items()
    }
    kb = cfg["kb"]
    if kb["source"] not in ("ntriples", "sql"):
        raise ConfigError("kb.source must be 'ntriples' or 'sql'")
    if kb["source"] == "ntriples" and not kb["files"]:
        raise ConfigError("kb.files is empty")
    if kb["source"] == "sql" and not kb["sql"]:
        raise ConfigError("kb.sql is empty")
    if isinstance(cfg["encoder"], str):
        cfg["encoder"] = {"model": cfg["encoder"], "max_seq": 128}
    if not cfg["predicates"]["label"]:
        raise ConfigError("predicates.label needs at least one predicate")
    if cfg["train"]["prune"] not in (True, False, "auto"):
        raise ConfigError("train.prune must be true, false or auto")
    return cfg


def load_config(path: str | Path) -> tuple[dict, Path]:
    """Read a YAML (or JSON) config; returns (resolved config, directory it lives in)."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        raw = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                "YAML configs need PyYAML (`pip install pyyaml`); or use a .json config"
            ) from exc
        raw = yaml.safe_load(text)
    return resolve_config(raw), path.resolve().parent


def config_hash(cfg: dict) -> str:
    c = {k: v for k, v in cfg.items() if k not in ("output", "name")}
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _file_id(path: Path) -> dict:
    st = path.stat()
    out = {"path": str(path), "bytes": st.st_size}
    if st.st_size <= 256 << 20:
        from lince.artefacts.build import sha256_file

        out["sha256"] = sha256_file(path)
    else:
        out["mtime"] = int(st.st_mtime)
    return out


def _q(values) -> str:
    return ", ".join(sql_str(v) for v in values) or "''"


def _lang_ok(lang: str | None) -> str:
    """SQL predicate keeping literals in ``lang`` (or a regional variant) and untagged ones."""
    if not lang:
        return "TRUE"
    tag = lang.lower()
    return (
        f"(lang IS NULL OR lower(lang) = {sql_str(tag)} OR lower(lang) LIKE {sql_str(tag + '-%')})"
    )


def core_fingerprint(kb: KnowledgeBase) -> dict:
    """KB fingerprint without the prior size: derived artefacts do not depend on ``pem``."""
    return {k: v for k, v in kb.fingerprint().items() if k != "pem"}


# ----- project ---------------------------------------------------------------------------------
@dataclass
class Step:
    name: str
    status: str  # built | skipped | disabled | unavailable
    seconds: float = 0.0
    detail: str = ""


class Project:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        mf = self.root / "manifest.json"
        if not mf.exists():
            raise ProjectError(
                f"{self.root} has no manifest.json: run `lince build <config.yaml>` first"
            )
        self.manifest: dict = json.loads(mf.read_text())
        self.config: dict = self.manifest["config"]

    @classmethod
    def open(cls, root: str | Path) -> Project:
        return cls(root)

    # paths
    @property
    def kb_path(self) -> Path:
        return self.root / "kb" / "kb.duckdb"

    def path(self, name: str) -> Path:
        return {
            "dense": self.root / "dense",
            "kge": self.root / "kge",
            "gnn": self.root / "gnn",
            "graph": self.root / "graph",
            "types": self.root / "types",
            "descriptions": self.root / "descriptions.parquet",
            "models": self.root / "models",
            "prior": self.root / "prior",
        }[name]

    def save(self) -> None:
        self.manifest["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        tmp = self.root / "manifest.json.tmp"
        tmp.write_text(json.dumps(self.manifest, indent=1, ensure_ascii=False))
        tmp.replace(self.root / "manifest.json")

    # KB access
    def kb_config(self) -> Config:
        kb = self.config["kb"]
        return Config(
            node_type=kb["entity_namespace"],
            edge_type=kb["relation_namespace"],
            description_predicates=tuple(self.config["predicates"]["description"]),
        )

    def kb(
        self,
        read_only: bool = True,
        load_index: bool = True,
        mmap: bool = False,
        lock_timeout: float = 0.0,
    ) -> KnowledgeBase:
        kb = KnowledgeBase(
            self.kb_path, self.kb_config(), read_only=read_only, lock_timeout=lock_timeout
        )
        if load_index:
            kb.load_index(mmap=mmap)
        return kb

    # ----- artefact bookkeeping ----------------------------------------------------------------
    def has(self, name: str) -> bool:
        a = self.manifest.get("artefacts", {}).get(name)
        return bool(a) and (self.root / a["path"].split("#")[0]).exists()

    def has_model(self, name: str) -> bool:
        m = self.manifest.get("models", {}).get(name)
        return bool(m) and (self.root / m["path"]).exists()

    def has_prior(self) -> bool:
        return bool(self.manifest.get("prior"))

    # ----- profiles ----------------------------------------------------------------------------
    def missing(self, profile: str) -> list[str]:
        """Human-readable list of what ``profile`` still needs (empty = ready)."""
        if profile not in PROFILE_NAMES:
            raise ProjectError(
                f"unknown profile {profile!r}; choose one of {', '.join(PROFILE_NAMES)}"
            )
        out = []
        if not self.kb_path.exists():
            out.append("kb (lince build)")
        if profile in ("fast", "quality"):
            if not self.has_prior():
                out.append("prior (lince prior DIR corpus.jsonl)")
            if not self.has_model("ranker"):
                out.append("ranker model (lince train DIR train.jsonl --dev dev.jsonl)")
            else:
                card = self.model_card("ranker")
                if card.get("dense_model") and not self.has("dense"):
                    out.append("dense vectors the ranker was trained with (rebuild: lince build)")
                if card.get("kge") and not self.has("fastrp"):
                    out.append("FastRP vectors the ranker was trained with (rebuild: lince build)")
        return out

    def model_card(self, name: str) -> dict:
        from lince.ranking.disambiguate import model_card_path

        return json.loads(
            Path(
                model_card_path(str(self.root / self.manifest["models"][name]["path"]))
            ).read_text()
        )

    def settings(self, profile: str = "fast", **overrides):
        """``Settings`` for a profile. ``overrides`` replace individual fields (explicit flags win)."""
        from lince.ranking.disambiguate import MODEL_BOUND_SETTINGS, Settings

        miss = self.missing(profile)
        if miss:
            raise ProjectError(f"profile {profile!r} needs: " + "; ".join(miss))
        base = {
            "fuzzy_kind": ALT,
            "common_entities": True,
        }  # labels exact, aliases fuzzy; no DBpedia whitelist
        if profile == "classic":
            s = Settings(**base, algorithm="hits")
        else:
            card = self.model_card("ranker")
            bound = {
                k: (tuple(v) if isinstance(v, list) else v)
                for k, v in card["settings"].items()
                if k in MODEL_BOUND_SETTINGS
            }
            kw = {
                **base,
                **bound,
                "algorithm": "ranker",
                "model_path": str(self.root / self.manifest["models"]["ranker"]["path"]),
            }
            if card.get("prune_model_sha256"):
                kw["prune_model_path"] = str(self.root / self.manifest["models"]["prune"]["path"])
            if card.get("dense_model"):
                kw["dense_path"] = str(self.path("dense"))
            if card.get("kge"):
                kw["kge_path"] = str(self.path("kge"))
            if set(kw.get("graph_extra", ())) & {"pr", "mw", "ppr"}:
                kw["graph_dir"] = str(self.path("graph"))
            s = Settings(**kw)
        return dataclasses.replace(s, **overrides) if overrides else s

    def disambiguator(self, kb: KnowledgeBase, profile: str = "fast", scorer=None, **overrides):
        """A ``Disambiguator`` for the profile (``quality`` adds the cross-encoder when configured)."""
        from lince.ranking.disambiguate import Disambiguator

        settings = self.settings(profile, **overrides)
        self.check_static(kb, settings)
        dis = Disambiguator(kb, settings)
        if profile == "quality":
            q = self.config["profiles"].get("quality", {})
            if scorer is not None or q.get("cross_encoder"):
                return RerankingDisambiguator(dis, self, scorer or _load_cross_encoder(q), q)
            import warnings

            warnings.warn(
                "profile 'quality' without profiles.quality.cross_encoder behaves like 'fast'",
                stacklevel=2,
            )
        return dis

    def check_static(self, kb: KnowledgeBase, settings) -> None:
        """Static artefacts are rows per entity id: new entities (deltas) need ``lince refresh``."""
        need = kb.n_entities()  # entity ids are 0..need-1
        for label, path in (("dense", settings.dense_path), ("kge", settings.kge_path)):
            if path:
                import numpy as np

                rows = np.load(Path(path) / "vectors.npy", mmap_mode="r").shape[0]
                if rows < need:
                    raise ProjectError(
                        f"the KB has {need} entities but the {label} vectors cover {rows}: "
                        f"run `lince refresh {self.root}` after a delta"
                    )

    def refresher(self, threshold: float | None = None):
        """The ``apply_delta(refresher=...)`` hook that refreshes this project's artefacts per delta."""
        from lince.artefacts.refresh import FULL_THRESHOLD, Refresher

        return Refresher(self.root, FULL_THRESHOLD if threshold is None else threshold)

    def record_refresh(self, kb: KnowledgeBase, version: int, mode: str, threshold: float) -> dict:
        """Manifest entry for a refresh: the version the artefacts now describe and how stale they are."""
        old = self.manifest.get("refresh", {})
        full_version = version if mode == "full" else old.get("full_version", 0)
        frac = 0.0 if mode == "full" else stale_fraction(kb, full_version, kb.n_entities())
        meta = {
            "version": version,
            "mode": mode,
            "full_version": full_version,
            "stale_fraction": round(frac, 6),
            "full_recommended": frac > threshold,
        }
        fp = core_fingerprint(kb)
        for a in self.manifest.get("artefacts", {}).values():
            a["kb"] = fp
        self.manifest["refresh"] = meta
        self.save()
        return meta

    def refresh(
        self,
        kb: KnowledgeBase | None = None,
        compact: bool = False,
        full: bool = False,
        threshold: float | None = None,
        log=print,
    ) -> dict:
        """Bring the derived artefacts in line with a KB that changed by deltas.

        Incremental by default: only the entities the deltas since the last refresh touched
        (``artefacts.refresh.refresh_rows``). It becomes a full rebuild of dense, FastRP, graph aux and the
        types when ``full`` is set, when a delta predates the touched-entity log, or when the
        entities touched since the last full build exceed ``threshold`` (5% by default) of the
        KB. The prior is rebuilt from the recorded corpora either way. Learned models are not
        retrained: a full rebuild changes FastRP vectors, so retrain the ranker after one.
        """
        from lince.artefacts.refresh import FULL_THRESHOLD, refresh_rows

        threshold = FULL_THRESHOLD if threshold is None else threshold
        own = kb is None
        kb = kb or self.kb(read_only=False, load_index=False)
        out: dict = {}
        try:
            if compact:
                out["compact"] = kb.compact()
            from lince.index.dense import _INDEXES

            _INDEXES.clear()
            head = kb.con.execute("SELECT coalesce(max(version), 0) FROM versions").fetchall()[0][0]
            n = kb.n_entities()
            last = self.manifest.get("refresh", {}).get("version")
            if last is None:
                last = self.built_version()
            seen = {
                r[0]
                for r in kb.con.execute(
                    "SELECT DISTINCT version FROM delta_touched WHERE version > ?", [last]
                ).fetchall()
            }
            logged = set(range(last + 1, head + 1)) <= seen
            frac = stale_fraction(kb, self.manifest.get("refresh", {}).get("full_version", 0), n)
            if not full and logged and head == last:
                out["mode"] = "current"
            elif full or not logged or frac > threshold:
                out["mode"] = "full"
                out["reason"] = (
                    "requested"
                    if full
                    else "delta predates the touched log"
                    if not logged
                    else f"{frac:.1%} of entities touched"
                )
                out.update(self._rebuild_derived(kb))
            else:
                touched = [
                    r[0]
                    for r in kb.con.execute(
                        "SELECT DISTINCT entity FROM delta_touched WHERE version > ? AND entity >= 0 ORDER BY 1",
                        [last],
                    ).fetchall()
                ]
                out["mode"] = "incremental"
                out["touched"] = len(touched)
                _patch, info = refresh_rows(self, kb, head, n, touched)
                out["artefacts"] = info
            if out["mode"] != "current":
                meta = self.record_refresh(kb, head, out["mode"], threshold)
                out["stale_fraction"] = meta["stale_fraction"]
                out["full_recommended"] = meta["full_recommended"]
                kb.record_refresh(head, {k: out[k] for k in ("mode", "artefacts") if k in out})
            srcs = [
                x["path"]
                for x in self.manifest.get("prior", {}).get("sources", [])
                if Path(x["path"]).exists()
            ]
        finally:
            if own:
                kb.close()
        from lince.project.training import build_prior

        if self.has_prior() and out["mode"] != "current":
            out["prior"] = build_prior(self, srcs)["summary"]
        log(f"refresh: {out}")
        return out

    def _rebuild_derived(self, kb: KnowledgeBase) -> dict:
        """Rebuild dense, FastRP, graph aux and the type artefacts from the KB as it is now."""
        from lince.artefacts.build import (
            build_coarse_types,
            build_dense,
            build_fastrp,
            build_graph_aux,
            build_type_index,
            fold_descriptions,
        )

        out: dict = {"artefacts": {}}
        info = out["artefacts"]
        kb.compact()
        desc = self.path("descriptions")
        if desc.exists() or kb.con.execute("SELECT count(*) FROM descriptions").fetchall()[0][0]:
            info["descriptions"] = fold_descriptions(kb, desc)
        if self.path("dense").joinpath("vectors.npy").exists() and desc.exists():
            enc = self.config["encoder"]
            card = build_dense(
                kb, desc, self.path("dense"), enc["model"], "uri", max_seq=enc["max_seq"]
            )
            info["dense"] = card["with_description"]
        if self.path("kge").joinpath("vectors.npy").exists():
            fr = self.config["fastrp"]
            info["kge"] = build_fastrp(
                kb, self.path("kge"), fr["dim"], fr["weights"], seed=fr["seed"]
            )["with_edges"]
        if self.path("graph").joinpath("pagerank.npy").exists():
            build_graph_aux(kb.path, self.path("graph"))
            info["pagerank"] = "recomputed"
        if self.manifest.get("artefacts", {}).get("coarse_types") and self.config["coarse_types"]:
            info["coarse_types"] = build_coarse_types(kb, self.config["coarse_types"])
        if self.path("types").joinpath("vocab.json").exists():
            info["fine_types"] = build_type_index(
                kb, self.path("types"), **self.config["fine_types"]
            )["vocab"]
        if self.path("gnn").joinpath("vectors.npy").exists():
            info["gnn"] = "kept: retrain with scripts/train_gnn.py (needs the SIGN inputs)"
        return out

    def built_version(self) -> int:
        """KB version the artefacts were last built or refreshed for, by their fingerprints."""
        return min(
            (
                (a.get("kb") or {}).get("version", 0)
                for a in self.manifest.get("artefacts", {}).values()
                if a.get("kb")
            ),
            default=0,
        )

    def kb_version(self) -> int | None:
        """Newest KB version: the delta log's HEAD, else the version log (None while a writer holds the file)."""
        head = Path(str(self.kb_path) + ".deltas") / "HEAD"
        try:
            return int(head.read_text())
        except (OSError, ValueError):
            pass
        import duckdb

        try:
            con = duckdb.connect(str(self.kb_path), read_only=True)
        except duckdb.Error:
            return None
        try:
            return int(
                con.execute("SELECT coalesce(max(version), 0) FROM versions").fetchall()[0][0]
            )
        finally:
            con.close()

    def derived_status(self) -> dict:
        """Whether the derived artefacts describe the KB version in use, and how approximate they are."""
        meta = self.manifest.get("refresh", {})
        built = self.built_version()
        at = meta.get("version", built)
        head = self.kb_version()
        return {
            "kb_version": head,
            "artefacts_version": at,
            "current": None if head is None else head == at,
            "mode": meta.get("mode", "build"),
            "stale_fraction": meta.get("stale_fraction", 0.0),
            "full_recommended": meta.get("full_recommended", False),
        }

    def describe(self) -> dict:
        """Manifest summary and readiness of every profile (``lince info``)."""
        return {
            "root": str(self.root),
            "name": self.config["name"],
            "config_hash": self.manifest["config_hash"],
            "created": self.manifest.get("created"),
            "kb": self.manifest.get("kb", {}).get("stats"),
            "artefacts": {
                k: v.get("summary", "") for k, v in self.manifest.get("artefacts", {}).items()
            },
            "prior": self.manifest.get("prior", {}).get("summary"),
            "derived": self.derived_status(),
            "models": {
                k: {"path": v["path"], "sha256": v["sha256"][:12]}
                for k, v in self.manifest.get("models", {}).items()
            },
            "profiles": {
                p: ("ready" if not self.missing(p) else self.missing(p)) for p in PROFILE_NAMES
            },
        }


PROFILE_NAMES = ("classic", "fast", "quality")


# ----- cross-encoder reranking (profile "quality") ----------------------------------------------
def _load_cross_encoder(q: dict):
    from lince.ranking.rerank import CrossEncoder

    return CrossEncoder(q["cross_encoder"])


class RerankingDisambiguator:
    """``Disambiguator`` + a cross-encoder over the uncertain mentions.

    A mention is uncertain when the ranker's top score is below ``threshold``. For those, the top
    ``k`` candidates are scored as (mention in context) x (label: description) and the choice is
    ``argmax(ranker + weight * ce)`` (``rerank.rerank_choice``). ``scorer.score(pairs)`` returns logits.
    """

    def __init__(self, dis, project: Project, scorer, params: dict):
        self.dis, self.project, self.scorer = dis, project, scorer
        self.threshold = float(params.get("threshold", 0.0))
        self.weight = float(params.get("weight", 1.0))
        self.k = int(params.get("k", 5))
        self.window = int(params.get("window", 300))
        self.s = dis.s
        self.kb = dis.kb

    def warm(self) -> None:
        self.dis.warm()

    def _texts(self, uris: list[str]) -> dict[str, str]:
        from lince.ranking.rerank import candidate_text

        cur = self.kb.con.cursor()
        main = dict(
            cur.execute(
                "SELECT e.uri, arg_min(l.label, length(l.label)) FROM labels l JOIN entities e ON e.id = l.entity "
                "WHERE l.kind = 0 AND e.uri IN (SELECT unnest(?::VARCHAR[])) GROUP BY e.uri",
                [uris],
            ).fetchall()
        )
        desc: dict[str, str] = {}
        p = self.project.path("descriptions")
        if p.exists():
            desc = dict(
                cur.execute(
                    f"SELECT uri, text FROM read_parquet({sql_str(p.as_posix())}) WHERE uri IN (SELECT unnest(?::VARCHAR[]))",  # noqa: S608 (constants and sql_str literals)
                    [uris],
                ).fetchall()
            )
        return {u: candidate_text(main.get(u), desc.get(u)) for u in uris}

    def run(self, doc, graph=None):
        from lince.ranking.rerank import mention_text, rerank_choice

        results, trace = self.dis.run(doc, graph)
        todo = [
            (i, r)
            for i, r in enumerate(results)
            if len(r.candidates) > 1 and r.candidates[0][1] < self.threshold
        ]
        if not todo:
            return results, trace
        top = {i: r.candidates[: self.k] for i, r in todo}
        texts = self._texts(sorted({u for c in top.values() for u, _ in c}))
        for i, r in todo:
            m = r.mention
            q = mention_text(doc.text, m.start, m.end, self.window)
            ce = self.scorer.score([(q, texts[u]) for u, _ in top[i]])
            j = rerank_choice([s for _, s in top[i]], ce, self.weight, self.threshold)
            if j:
                r.candidates = [top[i][j]] + [c for k, c in enumerate(r.candidates) if k != j]
                r.uri, r.score = r.candidates[0]
        return results, trace


# ----- build -----------------------------------------------------------------------------------
def _expand_files(patterns: list[str], base: Path) -> list[Path]:
    out: list[Path] = []
    for pat in patterns:
        p = pat if Path(pat).is_absolute() else str(base / pat)
        hits = sorted(glob.glob(p, recursive=True))
        if not hits:
            raise ConfigError(f"kb.files: nothing matches {pat!r} (looked in {base})")
        out += [Path(h) for h in hits]
    return out


def _to_ntriples(files: list[Path], work: Path) -> list[Path]:
    """N-Triples pass through; Turtle and other RDF syntaxes are converted with rdflib (small KGs)."""
    out = []
    for f in files:
        name = f.name.lower()
        if name.endswith((".nt", ".nt.gz")):
            out.append(f)
            continue
        from rdflib import Graph

        fmt = {
            ".ttl": "turtle",
            ".turtle": "turtle",
            ".n3": "n3",
            ".rdf": "xml",
            ".xml": "xml",
            ".jsonld": "json-ld",
            ".json": "json-ld",
            ".trig": "trig",
            ".nq": "nquads",
        }.get(f.suffix.lower())
        if fmt is None:
            raise ConfigError(f"{f}: unknown RDF syntax; use .nt, .ttl, .rdf, .jsonld ...")
        g = Graph()
        g.parse(str(f), format=fmt)
        dst = work / "converted" / (f.name + ".nt")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(g.serialize(format="nt11"), encoding="utf-8")
        out.append(dst)
    return out


def _mapping_sql(cfg: dict, triples: Path) -> str:
    """Source triples -> the (s, p, o, is_lit) relation the KB ingests: predicates renamed to the
    KB's canonical ones, excluded predicates and other-language labels dropped."""
    pr = cfg["predicates"]
    lang = cfg["language"]
    textual = pr["label"] + pr["alias"] + pr["description"]
    lang_ok = _lang_ok(lang)
    case = (
        f"CASE WHEN p IN ({_q(pr['label'])}) THEN '{RDFS_LABEL}' WHEN p IN ({_q(pr['alias'])}) THEN '{SKOS_ALT}' "
        f"WHEN p IN ({_q(pr['type'] + pr['subclass'])}) THEN '{RDF_TYPE}' "
        f"WHEN p IN ({_q(pr['redirect'])}) THEN '{REDIRECT}' WHEN p IN ({_q(pr['disambiguation'])}) THEN '{DISAMB}' "
        f"ELSE p END"
    )
    return f"""
        SELECT s, {case} AS p, o, is_lit FROM read_parquet({sql_str(triples.as_posix())})
        WHERE p NOT IN ({_q(pr["exclude"] + pr["description"])})
          AND (NOT is_lit OR p NOT IN ({_q(textual)}) OR {lang_ok})
          AND NOT (is_lit AND p NOT IN ({_q(textual)}))   -- other literals (dates, numbers) are not used
          AND NOT (NOT is_lit AND p IN ({_q(pr["label"] + pr["alias"])}))
    """  # noqa: S608 (constants and sql_str literals)


class Builder:
    def __init__(self, cfg: dict, base_dir: Path, root: Path, log=print):
        self.cfg, self.base, self.root, self.log = cfg, base_dir, root, log
        self.steps: list[Step] = []
        root.mkdir(parents=True, exist_ok=True)
        mf = root / "manifest.json"
        self.manifest = json.loads(mf.read_text()) if mf.exists() else {}

    # -- manifest helpers
    def _save(self) -> None:
        self.manifest.update(
            schema=SCHEMA_VERSION, config=self.cfg, config_hash=config_hash(self.cfg)
        )
        tmp = self.root / "manifest.json.tmp"
        tmp.write_text(json.dumps(self.manifest, indent=1, ensure_ascii=False))
        tmp.replace(self.root / "manifest.json")
        (self.root / "config.json").write_text(json.dumps(self.cfg, indent=1, ensure_ascii=False))

    def _fresh(self, name: str, params: dict, kb_fp: dict | None) -> bool:
        a = self.manifest.get("artefacts", {}).get(name)
        return bool(
            a
            and a.get("params") == params
            and (kb_fp is None or a.get("kb") == kb_fp)
            and (self.root / a["path"].split("#")[0]).exists()
        )

    def _record(
        self, name: str, path: str, params: dict, kb_fp: dict | None, summary: str, **extra
    ) -> None:
        self.manifest.setdefault("artefacts", {})[name] = {
            "path": path,
            "params": params,
            "kb": kb_fp,
            "summary": summary,
            "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            **extra,
        }
        self._save()

    # -- steps
    def run(self, force: bool = False, only: list[str] | None = None) -> list[Step]:
        kb = self._kb(force)
        try:
            fp = core_fingerprint(kb)
            for name in ARTEFACTS:
                wanted = self.cfg["artefacts"].get(name, True) and (
                    only is None or name in only or (name == "descriptions" and "dense" in only)
                )
                if not wanted:
                    self.steps.append(Step(name, "disabled"))
                    continue
                t0 = time.time()
                try:
                    status, detail = getattr(self, f"_{name}")(kb, fp, force)
                except _UnavailableError as exc:
                    status, detail = "unavailable", str(exc)
                self.steps.append(Step(name, status, round(time.time() - t0, 1), detail))
                self.log(f"[{name}] {status}{': ' + detail if detail else ''}")
            if not self.manifest.get("prior"):
                self._alias_prior(kb)
        finally:
            kb.close()
        self._save()
        return self.steps

    def _kb(self, force: bool) -> KnowledgeBase:
        cfg = self.cfg
        files: list[Path] = []
        if cfg["kb"]["source"] == "ntriples":
            files = _expand_files(cfg["kb"]["files"], self.base)
        params = {
            "kb": cfg["kb"],
            "predicates": cfg["predicates"],
            "language": cfg["language"],
            "sources": [_file_id(f) for f in files],
        }
        kb_path = self.root / "kb" / "kb.duckdb"
        prev = self.manifest.get("kb")
        if prev and prev.get("params") == params and kb_path.exists() and not force:
            self.log("[kb] skipped: sources and config unchanged")
            self.steps.append(Step("kb", "skipped"))
            return KnowledgeBase(
                kb_path, Config(cfg["kb"]["entity_namespace"], cfg["kb"]["relation_namespace"])
            )
        t0 = time.time()
        if prev:  # everything derived from the old entity ids is stale
            self.log(
                "[kb] sources or config changed: rebuilding and invalidating downstream artefacts"
            )
            for d in ("kb", "dense", "kge", "graph", "types", "prior", "work"):
                shutil.rmtree(self.root / d, ignore_errors=True)
            (self.root / "descriptions.parquet").unlink(missing_ok=True)
            if (self.root / "models").exists():
                shutil.move(
                    str(self.root / "models"), str(self.root / f"models.stale-{int(time.time())}")
                )
            for k in ("artefacts", "prior", "models", "kb"):
                self.manifest.pop(k, None)
        for d in ("kb", "work"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        import duckdb

        triples = self.root / "work" / "triples.parquet"
        con = duckdb.connect()
        if cfg["kb"]["source"] == "ntriples":
            from lince.kb.adapters import ntriples_with_lang

            nts = _to_ntriples(files, self.root / "work")
            con.execute(
                f"COPY ({ntriples_with_lang(nts)}) TO {sql_str(triples.as_posix())} (FORMAT parquet)"
            )
        else:
            for stmt in cfg["kb"]["setup"]:
                con.execute(stmt)
            cols = {r[0].lower() for r in con.execute(f"DESCRIBE {cfg['kb']['sql']}").fetchall()}
            missing = {"s", "p", "o", "is_lit"} - cols
            if missing:
                raise ConfigError(
                    f"kb.sql must return columns s, p, o, is_lit [, lang]; missing {sorted(missing)}"
                )
            lang = "lang" if "lang" in cols else "NULL::VARCHAR AS lang"
            con.execute(
                f"COPY (SELECT s, p, o, CAST(is_lit AS BOOLEAN) AS is_lit, {lang} FROM ({cfg['kb']['sql']})) "  # noqa: S608 (the project's own ingest SQL)
                f"TO {sql_str(triples.as_posix())} (FORMAT parquet)"
            )
        n_src = con.execute(
            f"SELECT count(*) FROM read_parquet({sql_str(triples.as_posix())})"  # noqa: S608 (constants and sql_str literals)
        ).fetchone()[0]
        con.close()
        kb = KnowledgeBase(
            kb_path, Config(cfg["kb"]["entity_namespace"], cfg["kb"]["relation_namespace"])
        )
        stats = kb.ingest_query(_mapping_sql(cfg, triples), note=f"project build {cfg['name']}")
        kb.load_index()
        stats["source_triples"] = n_src
        if stats["entities"] == 0 or stats.get("labels", 0) == 0:
            self.log(
                "[kb] WARNING: no labels were loaded: check predicates.label and kb.entity_namespace"
            )
        self.manifest["kb"] = {
            "path": "kb/kb.duckdb",
            "params": params,
            "stats": stats,
            "fingerprint": kb.fingerprint(),
            "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "seconds": round(time.time() - t0, 1),
        }
        self._save()
        self.steps.append(Step("kb", "built", round(time.time() - t0, 1), json.dumps(stats)))
        self.log(f"[kb] built: {stats}")
        return kb

    def _descriptions(self, kb, fp, force):
        pr = self.cfg["predicates"]
        if not pr["description"]:
            raise _UnavailableError("predicates.description is empty: no text for dense vectors")
        params = {"pred": pr["description"], "language": self.cfg["language"]}
        if not force and self._fresh("descriptions", params, None):
            return "skipped", ""
        import duckdb
        import pyarrow as pa
        import pyarrow.parquet as pq

        from lince.core.text import truncate_description

        triples = (self.root / "work" / "triples.parquet").as_posix()
        lang = self.cfg["language"]
        lang_ok = _lang_ok(lang)
        order = " ".join(f"WHEN p = {sql_str(p)} THEN {i}" for i, p in enumerate(pr["description"]))
        rows = (
            duckdb.connect()
            .execute(f"""
            SELECT s, o FROM (SELECT s, o, row_number() OVER (PARTITION BY s ORDER BY CASE {order} END, length(o) DESC) r
                              FROM read_parquet({sql_str(triples)}) WHERE is_lit AND p IN ({_q(pr["description"])}) AND {lang_ok}
                                    AND length(trim(o)) > 0) WHERE r = 1""")  # noqa: S608 (constants and sql_str literals)
            .fetchall()
        )
        out = self.path("descriptions")
        pq.write_table(
            pa.table(
                {
                    "uri": [r[0] for r in rows],
                    "text": [truncate_description(r[1].strip()) for r in rows],
                }
            ),
            out,
        )
        self._record(
            "descriptions",
            "descriptions.parquet",
            params,
            None,
            f"{len(rows)} descriptions",
            rows=len(rows),
        )
        if not rows:
            raise _UnavailableError(
                "no description literals matched (check predicates.description / language)"
            )
        return "built", f"{len(rows)} entities"

    path = Project.path

    def _dense(self, kb, fp, force):
        if not (self.root / "descriptions.parquet").exists() or not self.manifest.get(
            "artefacts", {}
        ).get("descriptions", {}).get("rows"):
            raise _UnavailableError("needs descriptions")
        enc = self.cfg["encoder"]
        params = {
            "model": enc["model"],
            "max_seq": enc["max_seq"],
            "descriptions": self.manifest["artefacts"]["descriptions"]["built"],
        }
        if not force and self._fresh("dense", params, fp):
            return "skipped", ""
        from lince.artefacts.build import build_dense

        card = build_dense(
            kb,
            self.path("descriptions"),
            self.path("dense"),
            enc["model"],
            "uri",
            max_seq=enc["max_seq"],
            log=lambda m: self.log("  " + m),
        )
        self._record(
            "dense",
            "dense",
            params,
            fp,
            f"{card['with_description']} vectors, {card['model']} dim {card['dim']}",
            model=card["model"],
            dim=card["dim"],
        )
        return "built", f"{card['with_description']} vectors ({card['model']})"

    def _coarse_types(self, kb, fp, force):
        ct = self.cfg["coarse_types"]
        if not ct:
            raise _UnavailableError(
                "coarse_types is empty (map PER/ORG/LOC/MISC to class URIs to enable)"
            )
        params = {"classes": ct}
        if not force and self._fresh("coarse_types", params, fp):
            return "skipped", ""
        from lince.artefacts.build import build_coarse_types

        counts = build_coarse_types(kb, ct)
        self._record(
            "coarse_types", "kb/kb.duckdb#coarse", params, fp, json.dumps(counts), counts=counts
        )
        return "built", json.dumps(counts)

    def _fine_types(self, kb, fp, force):
        params = self.cfg["fine_types"]
        if not force and self._fresh("fine_types", params, fp):
            return "skipped", ""
        n_types = kb.con.execute("SELECT count(*) FROM types").fetchone()[0]
        if not n_types:
            raise _UnavailableError("the KB has no type facts (predicates.type)")
        from lince.artefacts.build import build_type_index

        card = build_type_index(kb, self.path("types"), **params)
        self._record(
            "fine_types",
            "types",
            params,
            fp,
            f"{card['vocab']} classes, {card['entities_with_types']} typed",
            vocab=card["vocab"],
        )
        return "built", f"{card['vocab']} classes"

    def _fastrp(self, kb, fp, force):
        params = self.cfg["fastrp"]
        if not force and self._fresh("fastrp", params, fp):
            return "skipped", ""
        from lince.artefacts.build import build_fastrp

        card = build_fastrp(
            kb, self.path("kge"), params["dim"], params["weights"], seed=params["seed"]
        )
        self._record(
            "fastrp", "kge", params, fp, f"dim {card['dim']}, {card['with_edges']} connected"
        )
        return "built", f"dim {card['dim']}"

    def _graph_aux(self, kb, fp, force):
        params = {"damping": 0.85}
        if not force and self._fresh("graph_aux", params, fp):
            return "skipped", ""
        from lince.artefacts.build import build_graph_aux

        card = build_graph_aux(kb.path, self.path("graph"))
        self._record(
            "graph_aux",
            "graph",
            params,
            fp,
            f"pagerank {card['pagerank']['iterations']} iterations",
        )
        return "built", "pagerank + reverse CSR"

    def _alias_prior(self, kb) -> None:
        from lince.project.prior import load_prior

        out = load_prior(
            kb, [], self.path("prior") / "prior.parquet", self.cfg["prior"]["alias_weight"]
        )
        self.manifest["prior"] = {
            "sources": [],
            "alias_weight": self.cfg["prior"]["alias_weight"],
            "stats": out,
            "summary": f"aliases only: {out['pairs']} pairs",
            "corpus_sha256": None,
            "kb": core_fingerprint(kb),
        }
        self.log(f"[prior] aliases only: {out['pairs']} (mention, entity) pairs")


class _UnavailableError(Exception):
    pass


def build_project(
    config_path: str | Path,
    out: str | Path | None = None,
    force: bool = False,
    only: list[str] | None = None,
    log=print,
) -> tuple[Project, list[Step]]:
    """Build every artefact the config asks for; reruns skip what is unchanged."""
    cfg, base = load_config(config_path)
    root = Path(out) if out else base / cfg["output"]
    b = Builder(cfg, base, root.resolve(), log)
    b.manifest.setdefault("created", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    try:
        from importlib.metadata import version

        b.manifest["lince"] = version("lince")
    except Exception:  # noqa: BLE001
        b.manifest["lince"] = "unknown"
    steps = b.run(force, only)
    return Project(root), steps
