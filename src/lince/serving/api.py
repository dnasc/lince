"""HTTP API. ``POST /AGDISTIS`` keeps the original form API (``text=…&type=agdistis``)."""

from __future__ import annotations

import json
import threading

from fastapi import FastAPI, Form, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from lince.artefacts.patches import attach
from lince.core.document import Document
from lince.core.env import WorkerEnv, read
from lince.kb.store import KnowledgeBase
from lince.kb.versions import ignore_patch
from lince.ranking.disambiguate import Disambiguator, Settings
from lince.serving.deltas import (
    DeltaJobs,
    DeltaSpec,
    JobStoreError,
    spec_from_ops,
    spec_from_paths,
)


class DisambiguateIn(BaseModel):
    text: str  # with <entity>…</entity> marks


def _delta_spec(
    raw: bytes, ctype: str, batch_id: str | None, note: str, mode: str, refresh: bool
) -> tuple[DeltaSpec, bool]:
    """The delta of a ``/kb/delta`` request, and whether to answer it synchronously."""
    if ctype == "application/json":
        body = json.loads(raw)
        if not isinstance(body, dict):
            raise ValueError("the JSON body must be an object")
        body.setdefault("batch_id", batch_id)
        body.setdefault("note", note)
        body.setdefault("refresh", refresh)
        paths = "ops" not in body
        spec = spec_from_paths(body) if paths else spec_from_ops(body)
        return spec, paths and not body.get("async")
    if mode not in ("add", "remove"):
        raise ValueError("mode must be add or remove")
    text = raw.decode("utf-8")
    spec = spec_from_ops({"ops": [], "batch_id": batch_id, "note": note, "refresh": refresh})
    if mode == "add":
        spec.added_nt = text
    else:
        spec.removed_nt = text
    return spec, False


class _Routes:
    """The route handlers of one app and the state they share."""

    def __init__(self, kb: KnowledgeBase, dis, writable: bool, serialize: bool, refresher) -> None:
        self.kb = kb
        self.dis = dis
        self.writable = writable
        self.refresher = refresher
        # Reads need no lock: they use immutable snapshots (CSR graph, in-memory index) and
        # thread-local scratch state. Writes, and stats (which queries DuckDB on the shared
        # connection), are serialised.
        self.write_lock = threading.Lock()
        self.read_lock = threading.Lock() if serialize else None
        self.jobs = DeltaJobs(kb, refresher=refresher)

    def run(self, text: str) -> dict:
        self.kb.refresh()  # adopt versions published by another process (no-op unless following)
        try:
            doc = Document.from_annotated(text)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if self.read_lock is not None:
            with self.read_lock:
                results, trace = self.dis.run(doc)
        else:
            results, trace = self.dis.run(doc)
        return {
            "kb_version": trace.kb_version,
            "entities": [
                {
                    "namedEntity": r.mention.surface,
                    "start": r.mention.start,
                    "offset": r.mention.end - r.mention.start,
                    "disambiguatedURL": r.uri,
                    "score": r.score,
                }
                for r in results
            ],
        }

    def disambiguate(self, body: DisambiguateIn) -> dict:
        return self.run(body.text)

    def agdistis_compat(self, text: str = Form(...), type: str = Form("agdistis")) -> list[dict]:
        if type != "agdistis":
            raise HTTPException(400, "only type=agdistis is supported")
        return self.run(text)["entities"]

    def require_writable(self) -> None:
        if not self.writable:
            raise HTTPException(403, "server is read-only; start it with --writable")

    async def delta(
        self,
        request: Request,
        response: Response,
        batch_id: str | None = None,
        note: str = "",
        mode: str = "add",
        refresh: bool = False,
    ) -> dict:
        """Inline N-Triples body (text/plain; ``mode=remove`` deletes them), JSON ops, or the
        original ``{"added": [paths], "removed": [paths]}``. Inline forms answer 202 with a job."""
        self.require_writable()
        raw = await request.body()
        ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
        try:
            spec, wait = _delta_spec(raw, ctype, batch_id, note, mode, refresh)
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        if spec.refresh and self.refresher is None:
            raise HTTPException(400, "refresh needs a project: serve with --project")
        try:
            # wait: the original synchronous form
            rec = await run_in_threadpool(self.jobs.run if wait else self.jobs.submit, spec)
        except JobStoreError as exc:  # e.g. --writable on a read-only mount
            raise HTTPException(503, str(exc)) from exc
        if wait:
            if rec["status"] == "failed":
                raise HTTPException(500, rec["error"])
            return rec["result"]
        response.status_code = 202
        response.headers["Location"] = f"/kb/jobs/{rec['id']}"
        return {"job_id": rec["id"], "status": rec["status"], "batch_id": spec.batch_id}

    def delta_job(self, job_id: str) -> dict:
        rec = self.jobs.get(job_id)
        if rec is None:
            raise HTTPException(404, "unknown job")
        return rec

    def compact(self) -> dict:
        self.require_writable()
        if self.kb.follower:
            raise HTTPException(409, "compaction needs a single-process --writable server")
        with self.write_lock:
            return self.kb.compact()

    def stats(self) -> dict:
        self.kb.refresh()
        with self.write_lock:
            return self.kb.stats()


def create_app(
    kb: KnowledgeBase,
    settings: Settings | None = None,
    writable: bool = True,
    serialize: bool = False,
    disambiguator=None,
    refresher=None,
) -> FastAPI:
    """``serialize=True`` restores one-request-at-a-time processing (baseline for load tests).

    ``disambiguator``: any object with ``run(doc)`` and ``warm()`` (e.g. ``Project.disambiguator``),
    used instead of one built from ``settings``. ``refresher`` (``Project.refresher()``) lets a
    delta ask for ``refresh: true``: the derived artefacts of the touched entities are refreshed
    in the same version."""
    dis = disambiguator or Disambiguator(kb, settings or Settings())
    _require_patch_hooks(kb, getattr(dis, "s", None), refresher)
    app = FastAPI(title="lince")
    dis.warm()  # load lazy resources before the thread pool serves requests concurrently
    routes = _Routes(kb, dis, writable, serialize, refresher)
    app.post("/disambiguate")(routes.disambiguate)
    app.post("/AGDISTIS")(routes.agdistis_compat)
    app.post("/kb/delta")(routes.delta)
    app.get("/kb/jobs/{job_id}")(routes.delta_job)
    app.post("/kb/compact")(routes.compact)
    app.get("/kb/stats")(routes.stats)
    app.router.on_shutdown.append(routes.jobs.close)
    return app


_PATCHED_ARTEFACTS = ("dense_path", "kge_path", "gnn_path", "type_path")


def _require_patch_hooks(kb: KnowledgeBase, settings: Settings | None, refresher) -> None:
    """Refuse to serve per-entity artefacts that delta records would patch while ``kb`` ignores
    the patches: the server would answer from stale rows without any error."""
    if kb.on_patch is not ignore_patch:
        return
    used = [f for f in _PATCHED_ARTEFACTS if settings is not None and getattr(settings, f)]
    if refresher is not None or used:
        raise ValueError(
            f"the KB ignores delta patches but the server uses {used or ['a refresher']}: "
            "open it with artefacts.patches.attach(kb) (Project.kb does)"
        )


def prewarm_mapped(kb: KnowledgeBase, settings: Settings) -> float:
    """Map and touch index, graph and dense/kge files so the first requests do not page-fault."""
    from lince.index.dense import DenseIndex
    from lince.index.memindex import prewarm

    t = kb.index.prewarm() if kb.index is not None else 0.0
    t += prewarm([kb.graph.base.indptr, kb.graph.base.indices])
    for p in (settings.dense_path, settings.kge_path):
        if p:
            t += DenseIndex.load(p).prewarm()
    return t


def app_from_env() -> FastAPI:
    """Factory for ``uvicorn --workers N --factory lince.serving.api:app_from_env``.

    Reads LINCE_KB, LINCE_WIKIDATA (1/0) and LINCE_SETTINGS (JSON of Settings fields), or
    LINCE_PROJECT + LINCE_PROFILE (+ LINCE_SETTINGS as overrides on top of the profile).
    Each worker process loads its own index, then releases the DuckDB file and follows the
    writer's delta log (``KnowledgeBase.follow``); LINCE_WRITABLE=1 enables ``/kb/delta``.
    """
    e = read(WorkerEnv)
    if e.project:
        from lince.project.project import Project

        proj = Project.open(e.project)
        kb = proj.kb(read_only=True, mmap=e.mmap, lock_timeout=30.0)
        dis = proj.disambiguator(kb, e.profile, **e.settings)
        if e.mmap:
            prewarm_mapped(kb, dis.s)
        app = create_app(kb, writable=e.writable, disambiguator=dis, refresher=proj.refresher())
        kb.follow()
        return app

    from lince.kb.adapters import WIKIDATA
    from lince.kb.store import Config

    if not e.kb:
        raise RuntimeError("app_from_env needs LINCE_KB or LINCE_PROJECT")
    kb = attach(
        KnowledgeBase(e.kb, WIKIDATA if e.wikidata else Config(), read_only=True, lock_timeout=30.0)
    )
    kb.load_index(mmap=e.mmap)
    settings = Settings(**e.settings)
    if e.mmap:
        prewarm_mapped(kb, settings)
    app = create_app(kb, settings, writable=e.writable)
    kb.follow()
    return app
