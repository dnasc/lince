"""Bring a project's derived artefacts in line with a KB that changed by deltas.

Incremental by default: only the entities the deltas since the last refresh touched
(``artefacts.refresh.refresh_rows``). It becomes a full rebuild of dense, FastRP, graph aux and the
types when asked to, when a delta predates the touched-entity log, or when the entities touched
since the last full build exceed the threshold (5% by default) of the KB. The prior is rebuilt
from the recorded corpora either way. Learned models are not retrained: a full rebuild changes
FastRP vectors, so retrain the ranker after one.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from lince.artefacts.refresh import (
    FULL_THRESHOLD,
    full_reason,
    refresh_rows,
    script_types_kept,
    stale_fraction,
    touched_since,
)
from lince.artefacts.types import built_by_script
from lince.kb.store import KnowledgeBase

if TYPE_CHECKING:
    from lince.project.project import Project


@dataclass(frozen=True)
class RefreshPlan:
    mode: str  # current | full | incremental
    head: int  # KB version the artefacts will describe
    last: int  # KB version they describe now
    reason: str = ""


def plan_refresh(project: Project, kb: KnowledgeBase, full: bool, threshold: float) -> RefreshPlan:
    head = kb.con.execute("SELECT coalesce(max(version), 0) FROM versions").fetchall()[0][0]
    last = project.refresh_version()
    if full:
        return RefreshPlan("full", head, last, "requested")
    if head == last:
        return RefreshPlan("current", head, last)
    frac = stale_fraction(kb, project.full_version(), kb.n_entities())
    reason = full_reason(kb, last, head, frac, threshold)
    if reason:
        return RefreshPlan("full", head, last, reason)
    return RefreshPlan("incremental", head, last)


def _refresh_open(
    project: Project, kb: KnowledgeBase, compact: bool, full: bool, threshold: float
) -> dict:
    out: dict = {}
    if compact:
        out["compact"] = kb.compact()
    from lince.index.dense import _INDEXES

    _INDEXES.clear()
    plan = plan_refresh(project, kb, full, threshold)
    out["mode"] = plan.mode
    if plan.mode == "full":
        out["reason"] = plan.reason
        out.update(rebuild_derived(project, kb))
    elif plan.mode == "incremental":
        touched = touched_since(kb, plan.last, plan.head)
        out["touched"] = len(touched)
        _patch, out["artefacts"] = refresh_rows(
            project.refresh_target(), kb, plan.head, kb.n_entities(), touched
        )
    if plan.mode != "current":
        meta = project.record_refresh(kb, plan.head, plan.mode, threshold)
        out["stale_fraction"] = meta["stale_fraction"]
        out["full_recommended"] = meta["full_recommended"]
        kb.record_refresh(plan.head, {k: out[k] for k in ("mode", "artefacts") if k in out})
    return out


def refresh_project(
    project: Project,
    kb: KnowledgeBase | None = None,
    compact: bool = False,
    full: bool = False,
    threshold: float | None = None,
    log=print,
) -> dict:
    threshold = FULL_THRESHOLD if threshold is None else threshold
    own = kb is None
    kb = kb or project.kb(read_only=False, load_index=False)
    try:
        out = _refresh_open(project, kb, compact, full, threshold)
        srcs = [
            x["path"]
            for x in project.manifest.get("prior", {}).get("sources", [])
            if Path(x["path"]).exists()
        ]
    finally:
        if own:
            kb.close()
    from lince.project.training import build_prior

    if project.has_prior() and out["mode"] != "current":
        out["prior"] = build_prior(project, srcs)["summary"]
    log(f"refresh: {out}")
    return out


def rebuild_derived(project: Project, kb: KnowledgeBase) -> dict:
    """Rebuild dense, FastRP, graph aux and the type artefacts from the KB as it is now."""
    from lince.artefacts.build import (
        build_coarse_types,
        build_dense,
        build_fastrp,
        build_graph_aux,
        build_team_flags,
        build_type_index,
        fold_descriptions,
    )

    out: dict = {"artefacts": {}}
    info = out["artefacts"]
    cfg, path = project.config, project.path
    kb.compact()
    desc = path("descriptions")
    if desc.exists() or kb.con.execute("SELECT count(*) FROM descriptions").fetchall()[0][0]:
        info["descriptions"] = fold_descriptions(kb, desc)
    if path("dense").joinpath("vectors.npy").exists() and desc.exists():
        enc = cfg.encoder
        card = build_dense(kb, desc, path("dense"), enc.model, "uri", max_seq=enc.max_seq)
        info["dense"] = card["with_description"]
    if project.has("team"):
        base = desc if desc.exists() else None
        info["team"] = build_team_flags(kb, base, path("team"))["teams"]
    if path("kge").joinpath("vectors.npy").exists():
        fr = cfg.fastrp
        info["kge"] = build_fastrp(kb, path("kge"), fr.dim, fr.weights, seed=fr.seed)["with_edges"]
    if path("graph").joinpath("pagerank.npy").exists():
        build_graph_aux(kb.path, path("graph"))
        info["pagerank"] = "recomputed"
    if project.manifest.get("artefacts", {}).get("coarse_types") and cfg.coarse_types:
        info["coarse_types"] = build_coarse_types(kb, cfg.coarse_types)
    if path("types").joinpath("vocab.json").exists() and built_by_script(path("types")):
        info["fine_types"] = script_types_kept(path("types"), kb)
    elif path("types").joinpath("vocab.json").exists():
        info["fine_types"] = build_type_index(kb, path("types"), **cfg.fine_types.model_dump())[
            "vocab"
        ]
    if path("gnn").joinpath("vectors.npy").exists():
        info["gnn"] = "kept: retrain with scripts/train_gnn.py (needs the SIGN inputs)"
    return out
