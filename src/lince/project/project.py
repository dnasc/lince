"""Declarative projects: one config file -> a directory with every artefact and a manifest.

    lince build config.yaml        # KB, descriptions, dense vectors, types, FastRP, graph aux
    lince prior  DIR corpus.jsonl  # p(e|m) from aliases + an annotated corpus
    lince train  DIR train.jsonl --dev dev.jsonl
    lince disambiguate --project DIR --profile fast request.json  # {"text", "mentions"}

Layout of a project directory::

    manifest.json   versions, fingerprints, config hash, one entry per artefact / model
    config.json     the resolved config
    kb/             kb.duckdb (+ .csr/ and .index/ caches)
    work/           triples.parquet (normalised source triples), converted N-Triples
    descriptions.parquet, dense/, kge/, graph/, types/, prior/, models/

``project.builder`` makes the directory, ``project.refresh`` keeps it in line with deltas, and
``project.training`` adds the prior and the models. See ``docs/own-kg.md`` for the config
reference.
"""

from __future__ import annotations

import dataclasses
import functools
import json
from pathlib import Path

from lince.artefacts import patches
from lince.artefacts.refresh import FULL_THRESHOLD, Refresher, RefreshTarget, stale_fraction
from lince.kb.schema import ALT, Config
from lince.kb.store import KnowledgeBase
from lince.project.config import ConfigError, ProjectConfig
from lince.project.manifest import Manifest, ManifestError, RefreshEntry
from lince.project.prior import FOLD_PRIOR_MARKER, restore_full_prior
from lince.project.sources import kb_config

PROFILE_NAMES = ("classic", "fast", "quality")
ARTEFACT_DIRS = {
    "dense": "dense",
    "kge": "kge",
    "gnn": "gnn",
    "graph": "graph",
    "types": "types",
    "team": "team",
    "descriptions": "descriptions.parquet",
    "models": "models",
    "prior": "prior",
}


class ProjectError(RuntimeError):
    """A project is missing an artefact a profile needs (the message says what to run)."""


def artefact_path(root: Path, name: str) -> Path:
    return root / ARTEFACT_DIRS[name]


def core_fingerprint(kb: KnowledgeBase) -> dict:
    """KB fingerprint without the prior size: derived artefacts do not depend on ``pem``."""
    return {k: v for k, v in kb.fingerprint().items() if k != "pem"}


class Project:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        mf = self.root / "manifest.json"
        if not mf.exists():
            raise ProjectError(
                f"{self.root} has no manifest.json: run `lince build <config.yaml>` first"
            )
        try:
            self.manifest = Manifest.read(mf)
        except ManifestError as exc:
            raise ProjectError(f"the manifest does not validate: {exc}") from exc
        try:
            self.config = ProjectConfig.from_stored(self.manifest.config, str(mf))
        except ConfigError as exc:
            raise ProjectError(f"the stored config does not validate: {exc}") from exc

    @classmethod
    def open(cls, root: str | Path) -> Project:
        return cls(root)

    @property
    def kb_path(self) -> Path:
        return self.root / "kb" / "kb.duckdb"

    def path(self, name: str) -> Path:
        return artefact_path(self.root, name)

    def save(self) -> None:
        self.manifest.touch()
        self.manifest.write(self.root)

    def kb_config(self) -> Config:
        return kb_config(self.config)

    def kb(
        self,
        read_only: bool = True,
        load_index: bool = True,
        mmap: bool = False,
        lock_timeout: float = 0.0,
        *,
        restore_prior: bool = True,
    ) -> KnowledgeBase:
        kb = patches.attach(
            KnowledgeBase(
                self.kb_path, self.kb_config(), read_only=read_only, lock_timeout=lock_timeout
            )
        )
        if restore_prior and (self.path("prior") / FOLD_PRIOR_MARKER).exists():
            try:
                self._restore_prior(kb, read_only)
            except BaseException:
                kb.close()
                raise
        if load_index:
            kb.load_index(mmap=mmap)
        return kb

    def _restore_prior(self, kb: KnowledgeBase, read_only: bool) -> None:
        marker = self.path("prior") / FOLD_PRIOR_MARKER
        if read_only:
            raise ProjectError(
                f"{marker} exists: a training run stopped while a temporary fold prior was in the "
                "KB. Open the project writable (lince train or lince prior) to restore the full "
                "prior"
            )
        try:
            restore_full_prior(kb, self.path("prior"))
        except Exception as exc:
            raise ProjectError(
                f"{marker} exists and the full prior could not be restored from "
                f"{self.path('prior') / 'prior.parquet'} ({exc}); rebuild it with "
                f"lince prior {self.root} CORPUS..."
            ) from exc

    def has(self, name: str) -> bool:
        a = self.manifest.artefacts.get(name)
        return a is not None and (self.root / a.path.split("#")[0]).exists()

    def has_model(self, name: str) -> bool:
        m = self.manifest.models.get(name)
        return m is not None and (self.root / m.path).exists()

    def has_prior(self) -> bool:
        return self.manifest.prior is not None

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
                if (card.get("team") or {}).get("managed") and not self.has("team"):
                    out.append("team flags the ranker was trained with (rebuild: lince build)")
                if card.get("kge") and not self.has("fastrp"):
                    out.append("FastRP vectors the ranker was trained with (rebuild: lince build)")
        return out

    def model_card(self, name: str) -> dict:
        from lince.ranking.disambiguate import model_card_path

        return json.loads(
            Path(model_card_path(str(self.root / self.manifest.models[name].path))).read_text()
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
                "model_path": str(self.root / self.manifest.models["ranker"].path),
            }
            if card.get("prune_model_sha256"):
                kw["prune_model_path"] = str(self.root / self.manifest.models["prune"].path)
            if card.get("pair_model_sha256"):
                kw["coref_model_path"] = str(self.root / self.manifest.models["pair"].path)
            if card.get("dense_model"):
                kw["dense_path"] = str(self.path("dense"))
            if (card.get("team") or {}).get("managed"):
                kw["team_path"] = str(self.path("team"))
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
        dis.profile = profile
        if profile == "quality":
            from lince.ranking.rerank import RerankingDisambiguator, load_cross_encoder

            q = self.config.profiles.quality
            if scorer is None and q.cross_encoder:
                scorer = load_cross_encoder(q.cross_encoder)
            if scorer is not None:
                return RerankingDisambiguator(
                    dis,
                    scorer,
                    self.path("descriptions"),
                    threshold=q.threshold,
                    weight=q.weight,
                    k=q.k,
                    window=q.window,
                )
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

    def refresher(self, threshold: float | None = None) -> Refresher:
        """The ``apply_delta(refresher=...)`` hook that refreshes this project's artefacts per delta."""
        return Refresher(
            functools.partial(Project.open, self.root),
            FULL_THRESHOLD if threshold is None else threshold,
        )

    def refresh_target(self) -> RefreshTarget:
        built_coarse = "coarse_types" in self.manifest.artefacts
        return RefreshTarget(
            dense=self.path("dense"),
            kge=self.path("kge"),
            gnn=self.path("gnn"),
            graph=self.path("graph"),
            types=self.path("types"),
            descriptions=self.path("descriptions"),
            fine_type_hops=self.config.fine_types.hops,
            coarse_types=self.config.coarse_types if built_coarse else {},
            team=self.path("team") if self.has("team") else None,
        )

    def record_refresh(
        self,
        kb: KnowledgeBase,
        version: int,
        mode: str,
        threshold: float,
        frac: float | None = None,
    ) -> dict:
        """Manifest entry for a refresh: the version the artefacts now describe and how stale they are.

        ``frac``: the stale fraction at ``version`` when the caller has computed it."""
        full_version = version if mode == "full" else self.full_version()
        if mode == "full":
            frac = 0.0
        elif frac is None:
            frac = stale_fraction(kb, full_version, kb.n_entities())
        meta = self.manifest.record_refresh(
            core_fingerprint(kb),
            version=version,
            mode=mode,
            full_version=full_version,
            stale_fraction=round(frac, 6),
            full_recommended=frac > threshold,
        )
        self.save()
        return meta.model_dump(exclude_unset=True)

    def refresh(
        self,
        kb: KnowledgeBase | None = None,
        compact: bool = False,
        full: bool = False,
        threshold: float | None = None,
        log=print,
    ) -> dict:
        """Bring the derived artefacts in line with a KB that changed by deltas
        (``project.refresh.refresh_project``)."""
        from lince.project.refresh import refresh_project

        return refresh_project(self, kb, compact, full, threshold, log)

    def refresh_version(self) -> int:
        version = self.manifest.refresh.version if self.manifest.refresh else None
        return self.built_version() if version is None else version

    def record_refused(self, reason: str) -> None:
        """Note that an online refresh was refused until ``lince refresh --full`` (``lince info``)."""
        self.manifest.record_refused(reason)
        self.save()

    def full_version(self) -> int:
        """KB version of the last full build or rebuild; ``stale_fraction`` counts from it.

        Manifests written before the build recorded it fall back to the build version."""
        version = self.manifest.refresh.full_version if self.manifest.refresh else None
        return self.built_version() if version is None else version

    def built_version(self) -> int:
        return self.manifest.built_version()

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
        meta = self.manifest.refresh or RefreshEntry()
        at = self.built_version() if "version" not in meta.model_fields_set else meta.version
        head = self.kb_version()
        return {
            "kb_version": head,
            "artefacts_version": at,
            "current": None if head is None else head == at,
            "mode": meta.mode,
            "stale_fraction": meta.stale_fraction,
            "full_recommended": meta.full_recommended,
            "full_required": meta.full_required,
        }

    def describe(self) -> dict:
        """Manifest summary and readiness of every profile (``lince info``)."""
        return {
            "root": str(self.root),
            "name": self.config.name,
            "config_hash": self.manifest.config_hash,
            "created": self.manifest.created,
            "kb": self.manifest.kb.stats if self.manifest.kb else None,
            "artefacts": {k: v.summary for k, v in self.manifest.artefacts.items()},
            "prior": self.manifest.prior.summary if self.manifest.prior else None,
            "derived": self.derived_status(),
            "models": {
                k: {"path": v.path, "sha256": v.sha256[:12]}
                for k, v in self.manifest.models.items()
            },
            "profiles": {
                p: ("ready" if not self.missing(p) else self.missing(p)) for p in PROFILE_NAMES
            },
        }
