"""``lince build``: a project directory from a config file, one step per artefact.

Every step records its parameters and the KB fingerprint in the manifest; a rerun skips the steps
whose record still matches. A change of sources or KB config rebuilds the KB and drops everything
derived from the old entity ids.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from lince.kb.schema import Config
from lince.kb.store import KnowledgeBase
from lince.project.config import ARTEFACTS, ProjectConfig, config_hash, load_config
from lince.project.project import (
    Project,
    artefact_path,
    built_version,
    core_fingerprint,
    now,
    write_manifest,
)
from lince.project.sources import (
    description_literals,
    expand_files,
    file_id,
    mapping_sql,
    stage_triples,
)

SCHEMA_VERSION = 1
# what a KB rebuild invalidates: every artefact keyed by the old entity ids
_DERIVED_DIRS = ("kb", "dense", "kge", "graph", "types", "team", "prior", "work")


@dataclass
class Step:
    name: str
    status: str  # built | skipped | disabled | unavailable
    seconds: float = 0.0
    detail: str = ""


class _UnavailableError(Exception):
    pass


StepResult = tuple[str, str]


class Builder:
    def __init__(self, cfg: ProjectConfig, base_dir: Path, root: Path, log=print):
        self.cfg, self.base, self.root, self.log = cfg, base_dir, root, log
        self.steps: list[Step] = []
        root.mkdir(parents=True, exist_ok=True)
        mf = root / "manifest.json"
        self.manifest = json.loads(mf.read_text()) if mf.exists() else {}

    def path(self, name: str) -> Path:
        return artefact_path(self.root, name)

    def _save(self) -> None:
        self.manifest.update(
            schema=SCHEMA_VERSION, config=self.cfg.as_json(), config_hash=config_hash(self.cfg)
        )
        write_manifest(self.root, self.manifest)
        (self.root / "config.json").write_text(
            json.dumps(self.cfg.as_json(), indent=1, ensure_ascii=False)
        )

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
            "built": now(),
            **extra,
        }
        self._save()

    def run(self, force: bool = False, only: list[str] | None = None) -> list[Step]:
        kb = self._kb(force)
        try:
            fp = core_fingerprint(kb)
            for name in ARTEFACTS:
                wanted = getattr(self.cfg.artefacts, name) and (
                    only is None
                    or name in only
                    or (name == "descriptions" and {"dense", "team"}.intersection(only))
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
            rebuilt = only is None and all(
                s.status != "skipped" for s in self.steps if s.name not in ("kb", "descriptions")
            )
            if rebuilt or "refresh" not in self.manifest:
                self._record_full_build()
        finally:
            kb.close()
        self._save()
        return self.steps

    def _record_full_build(self) -> None:
        """The KB version the artefacts were built for, from which ``stale_fraction`` counts.

        A partial rebuild of a refreshed project keeps the older one: the artefacts it skipped
        still carry their approximations."""
        at = built_version(self.manifest)
        self.manifest["refresh"] = {"version": at, "mode": "build", "full_version": at}

    def _kb_config(self) -> Config:
        return Config(self.cfg.kb.entity_namespace, self.cfg.kb.relation_namespace)

    def _kb(self, force: bool) -> KnowledgeBase:
        cfg, src = self.cfg, self.cfg.kb
        files = expand_files(src.files, self.base) if src.source == "ntriples" else []
        params = {
            "kb": src.model_dump(mode="json"),
            "predicates": cfg.predicates.model_dump(mode="json"),
            "language": cfg.language,
            "sources": [file_id(f) for f in files],
        }
        kb_path = self.root / "kb" / "kb.duckdb"
        prev = self.manifest.get("kb")
        if prev and prev.get("params") == params and kb_path.exists() and not force:
            self.log("[kb] skipped: sources and config unchanged")
            self.steps.append(Step("kb", "skipped"))
            return KnowledgeBase(kb_path, self._kb_config())
        t0 = time.time()
        if prev:
            self._invalidate()
        for d in ("kb", "work"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        triples, n_src = stage_triples(src, files, self.root / "work")
        kb = KnowledgeBase(kb_path, self._kb_config())
        stats = kb.ingest_query(mapping_sql(cfg, triples), note=f"project build {cfg.name}")
        kb.load_index()
        stats["source_triples"] = n_src
        self._record_kb(kb, params, stats, t0)
        return kb

    def _invalidate(self) -> None:
        self.log("[kb] sources or config changed: rebuilding and invalidating downstream artefacts")
        for d in _DERIVED_DIRS:
            shutil.rmtree(self.root / d, ignore_errors=True)
        (self.root / "descriptions.parquet").unlink(missing_ok=True)
        if (self.root / "models").exists():
            shutil.move(
                str(self.root / "models"), str(self.root / f"models.stale-{int(time.time())}")
            )
        for k in ("artefacts", "prior", "models", "kb", "refresh"):
            self.manifest.pop(k, None)

    def _record_kb(self, kb: KnowledgeBase, params: dict, stats: dict, t0: float) -> None:
        if stats["entities"] == 0 or stats.get("labels", 0) == 0:
            self.log(
                "[kb] WARNING: no labels were loaded: check predicates.label and kb.entity_namespace"
            )
        self.manifest["kb"] = {
            "path": "kb/kb.duckdb",
            "params": params,
            "stats": stats,
            "fingerprint": kb.fingerprint(),
            "built": now(),
            "seconds": round(time.time() - t0, 1),
        }
        self._save()
        self.steps.append(Step("kb", "built", round(time.time() - t0, 1), json.dumps(stats)))
        self.log(f"[kb] built: {stats}")

    def _descriptions(self, kb, fp, force) -> StepResult:
        desc_preds, lang = self.cfg.predicates.description, self.cfg.language
        if not desc_preds:
            raise _UnavailableError("predicates.description is empty: no text for dense vectors")
        params = {"pred": list(desc_preds), "language": lang}
        if not force and self._fresh("descriptions", params, None):
            return "skipped", ""
        import pyarrow as pa
        import pyarrow.parquet as pq

        from lince.core.text import truncate_description

        rows = description_literals(self.root / "work" / "triples.parquet", desc_preds, lang)
        texts = [truncate_description(r[1].strip()) for r in rows]
        pq.write_table(
            pa.table({"uri": [r[0] for r in rows], "text": texts}), self.path("descriptions")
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

    def _dense(self, kb, fp, force) -> StepResult:
        built = self.manifest.get("artefacts", {}).get("descriptions", {})
        if not (self.root / "descriptions.parquet").exists() or not built.get("rows"):
            raise _UnavailableError("needs descriptions")
        enc = self.cfg.encoder
        params = {"model": enc.model, "max_seq": enc.max_seq, "descriptions": built["built"]}
        if not force and self._fresh("dense", params, fp):
            return "skipped", ""
        from lince.artefacts.build import build_dense

        card = build_dense(
            kb,
            self.path("descriptions"),
            self.path("dense"),
            enc.model,
            "uri",
            max_seq=enc.max_seq,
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

    def _team(self, kb, fp, force) -> StepResult:
        from lince.artefacts.build import TEAM_PATTERN, build_team_flags, has_descriptions

        desc = self.path("descriptions")
        base = desc if desc.exists() else None
        source = self.manifest.get("artefacts", {}).get("descriptions", {})
        params = {"rule": TEAM_PATTERN, "descriptions": source.get("built")}
        if not force and self._fresh("team", params, fp):
            return "skipped", ""
        if not (base and source.get("rows")) and not has_descriptions(kb, base):
            raise _UnavailableError("needs descriptions")
        card = build_team_flags(kb, base, self.path("team"))
        summary = f"{card['teams']} team entities"
        self._record("team", "team/flags.npy", params, fp, summary)
        return "built", summary

    def _coarse_types(self, kb, fp, force) -> StepResult:
        ct = self.cfg.coarse_types
        if not ct:
            raise _UnavailableError(
                "coarse_types is empty (map PER/ORG/LOC/MISC to class URIs to enable)"
            )
        params = {"classes": {t: list(cs) for t, cs in ct.items()}}
        if not force and self._fresh("coarse_types", params, fp):
            return "skipped", ""
        from lince.artefacts.build import build_coarse_types

        counts = build_coarse_types(kb, ct)
        self._record(
            "coarse_types", "kb/kb.duckdb#coarse", params, fp, json.dumps(counts), counts=counts
        )
        return "built", json.dumps(counts)

    def _fine_types(self, kb, fp, force) -> StepResult:
        from lince.artefacts.refresh import script_types_kept
        from lince.artefacts.types import built_by_script

        if built_by_script(self.path("types")):
            kept = script_types_kept(self.path("types"), kb)
            return "skipped", f"{kept['status']} ({kept['stale']} entities touched since)"
        params = self.cfg.fine_types.model_dump(mode="json")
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

    def _fastrp(self, kb, fp, force) -> StepResult:
        fr = self.cfg.fastrp
        params = fr.model_dump(mode="json")
        if not force and self._fresh("fastrp", params, fp):
            return "skipped", ""
        from lince.artefacts.build import build_fastrp

        card = build_fastrp(kb, self.path("kge"), fr.dim, fr.weights, seed=fr.seed)
        self._record(
            "fastrp", "kge", params, fp, f"dim {card['dim']}, {card['with_edges']} connected"
        )
        return "built", f"dim {card['dim']}"

    def _graph_aux(self, kb, fp, force) -> StepResult:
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

        aw = self.cfg.prior.alias_weight
        out = load_prior(kb, [], self.path("prior") / "prior.parquet", aw)
        self.manifest["prior"] = {
            "sources": [],
            "alias_weight": aw,
            "stats": out,
            "summary": f"aliases only: {out['pairs']} pairs",
            "corpus_sha256": None,
            "kb": core_fingerprint(kb),
        }
        self.log(f"[prior] aliases only: {out['pairs']} (mention, entity) pairs")


def build_project(
    config_path: str | Path,
    out: str | Path | None = None,
    force: bool = False,
    only: list[str] | None = None,
    log=print,
) -> tuple[Project, list[Step]]:
    """Build every artefact the config asks for; reruns skip what is unchanged."""
    cfg, base = load_config(config_path)
    root = Path(out) if out else base / cfg.output
    b = Builder(cfg, base, root.resolve(), log)
    b.manifest.setdefault("created", now())
    try:
        from importlib.metadata import version

        b.manifest["lince"] = version("lince")
    except Exception:  # noqa: BLE001
        b.manifest["lince"] = "unknown"
    steps = b.run(force, only)
    return Project(root), steps
