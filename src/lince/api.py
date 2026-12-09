"""HTTP API. ``POST /AGDISTIS`` keeps the original form API (``text=…&type=agdistis``)."""

from __future__ import annotations

import json
import os
import threading

from fastapi import FastAPI, Form, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from .deltas import DeltaJobs, spec_from_ops, spec_from_paths
from .disambiguate import Disambiguator, Settings
from .kb import KnowledgeBase
from .nif import Document


class DisambiguateIn(BaseModel):
    text: str  # with <entity>…</entity> marks


def create_app(  # noqa: PLR0915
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
    app = FastAPI(title="lince")
    dis = disambiguator or Disambiguator(kb, settings or Settings())
    dis.warm()  # load lazy resources before the thread pool serves requests concurrently
    # Reads need no lock: they use immutable snapshots (CSR graph, in-memory index) and
    # thread-local scratch state. Writes, and stats (which queries DuckDB on the shared
    # connection), are serialised.
    write_lock = threading.Lock()
    read_lock = threading.Lock() if serialize else None
    jobs = DeltaJobs(kb, refresher=refresher)

    def run(text: str) -> dict:
        kb.refresh()  # adopt versions published by another process (no-op unless following)
        try:
            doc = Document.from_annotated(text)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if read_lock is not None:
            with read_lock:
                results, trace = dis.run(doc)
        else:
            results, trace = dis.run(doc)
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

    @app.post("/disambiguate")
    def disambiguate(body: DisambiguateIn) -> dict:
        return run(body.text)

    @app.post("/AGDISTIS")
    def agdistis_compat(text: str = Form(...), type: str = Form("agdistis")) -> list[dict]:
        if type != "agdistis":
            raise HTTPException(400, "only type=agdistis is supported")
        return run(text)["entities"]

    def require_writable() -> None:
        if not writable:
            raise HTTPException(403, "server is read-only; start it with --writable")

    @app.post("/kb/delta")
    async def delta(
        request: Request,
        response: Response,
        batch_id: str | None = None,
        note: str = "",
        mode: str = "add",
        refresh: bool = False,
    ) -> dict:
        """Inline N-Triples body (text/plain; ``mode=remove`` deletes them), JSON ops, or the
        original ``{"added": [paths], "removed": [paths]}``. Inline forms answer 202 with a job."""
        require_writable()
        raw = await request.body()
        ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
        try:
            if ctype == "application/json":
                body = json.loads(raw)
                if not isinstance(body, dict):
                    raise ValueError("the JSON body must be an object")
                body.setdefault("batch_id", batch_id)
                body.setdefault("note", note)
                body.setdefault("refresh", refresh)
                paths = "ops" not in body
                spec = spec_from_paths(body) if paths else spec_from_ops(body)
                wait = paths and not body.get("async")
            else:
                if mode not in ("add", "remove"):
                    raise ValueError("mode must be add or remove")
                text = raw.decode("utf-8")
                spec = spec_from_ops(
                    {"ops": [], "batch_id": batch_id, "note": note, "refresh": refresh}
                )
                if mode == "add":
                    spec.added_nt = text
                else:
                    spec.removed_nt = text
                wait = False
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        if spec.refresh and refresher is None:
            raise HTTPException(400, "refresh needs a project: serve with --project")
        if wait:  # the original synchronous form
            rec = await run_in_threadpool(jobs.run, spec)
            if rec["status"] == "failed":
                raise HTTPException(500, rec["error"])
            return rec["result"]
        rec = await run_in_threadpool(jobs.submit, spec)
        response.status_code = 202
        response.headers["Location"] = f"/kb/jobs/{rec['id']}"
        return {"job_id": rec["id"], "status": rec["status"], "batch_id": spec.batch_id}

    @app.get("/kb/jobs/{job_id}")
    def delta_job(job_id: str) -> dict:
        rec = jobs.get(job_id)
        if rec is None:
            raise HTTPException(404, "unknown job")
        return rec

    @app.post("/kb/compact")
    def compact() -> dict:
        require_writable()
        if kb.follower:
            raise HTTPException(409, "compaction needs a single-process --writable server")
        with write_lock:
            return kb.compact()

    @app.get("/kb/stats")
    def stats() -> dict:
        kb.refresh()
        with write_lock:
            return kb.stats()

    app.router.on_shutdown.append(jobs.close)
    return app


def prewarm_mapped(kb: KnowledgeBase, settings: Settings) -> float:
    """Map and touch index, graph and dense/kge files so the first requests do not page-fault."""
    from .dense import DenseIndex
    from .memindex import prewarm

    t = kb.index.prewarm() if kb.index is not None else 0.0
    t += prewarm([kb.graph.base.indptr, kb.graph.base.indices])
    for p in (settings.dense_path, settings.kge_path):
        if p:
            t += DenseIndex.load(p).prewarm()
    return t


def app_from_env() -> FastAPI:
    """Factory for ``uvicorn --workers N --factory lince.api:app_from_env``.

    Reads LINCE_KB, LINCE_WIKIDATA (1/0) and LINCE_SETTINGS (JSON of Settings fields), or
    LINCE_PROJECT + LINCE_PROFILE (+ LINCE_SETTINGS as overrides on top of the profile).
    Each worker process loads its own index, then releases the DuckDB file and follows the
    writer's delta log (``KnowledgeBase.follow``); LINCE_WRITABLE=1 enables ``/kb/delta``.
    """
    writable = os.environ.get("LINCE_WRITABLE") == "1"
    if os.environ.get("LINCE_PROJECT"):
        from .project import Project

        proj = Project.open(os.environ["LINCE_PROJECT"])
        mmap = os.environ.get("LINCE_MMAP") == "1"
        kb = proj.kb(read_only=True, mmap=mmap, lock_timeout=30.0)
        over = json.loads(os.environ.get("LINCE_SETTINGS", "{}"))
        dis = proj.disambiguator(kb, os.environ.get("LINCE_PROFILE", "fast"), **over)
        if mmap:
            prewarm_mapped(kb, dis.s)
        app = create_app(kb, writable=writable, disambiguator=dis, refresher=proj.refresher())
        kb.follow()
        return app

    from .adapters import WIKIDATA
    from .kb import Config

    kb = KnowledgeBase(
        os.environ["LINCE_KB"],
        WIKIDATA if os.environ.get("LINCE_WIKIDATA") == "1" else Config(),
        read_only=True,
        lock_timeout=30.0,
    )
    mmap = os.environ.get("LINCE_MMAP") == "1"
    kb.load_index(mmap=mmap)
    settings = Settings(**json.loads(os.environ.get("LINCE_SETTINGS", "{}")))
    if mmap:
        prewarm_mapped(kb, settings)
    app = create_app(kb, settings, writable=writable)
    kb.follow()
    return app
