"""HTTP API. ``POST /AGDISTIS`` keeps the original form API (``text=…&type=agdistis``)."""

from __future__ import annotations

import os
import threading

from fastapi import FastAPI, Form, HTTPException
from pydantic import BaseModel

from .disambiguate import Disambiguator, Settings
from .kb import KnowledgeBase
from .nif import Document


class DisambiguateIn(BaseModel):
    text: str  # with <entity>…</entity> marks


class DeltaIn(BaseModel):
    added: list[str] = []  # N-Triples file paths readable by the server
    removed: list[str] = []
    note: str = ""


def create_app(
    kb: KnowledgeBase,
    settings: Settings | None = None,
    writable: bool = True,
    serialize: bool = False,
    disambiguator=None,
) -> FastAPI:
    """``serialize=True`` restores one-request-at-a-time processing (baseline for load tests).

    ``disambiguator``: any object with ``run(doc)`` and ``warm()`` (e.g. ``Project.disambiguator``),
    used instead of one built from ``settings``."""
    app = FastAPI(title="lince")
    dis = disambiguator or Disambiguator(kb, settings or Settings())
    dis.warm()  # load lazy resources before the thread pool serves requests concurrently
    # Reads need no lock: they use immutable snapshots (CSR graph, in-memory index) and
    # thread-local scratch state. Writes, and stats (which queries DuckDB on the shared
    # connection), are serialised.
    write_lock = threading.Lock()
    read_lock = threading.Lock() if serialize else None

    def run(text: str) -> dict:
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
    def delta(body: DeltaIn) -> dict:
        require_writable()
        with write_lock:
            return kb.apply_delta(body.added, body.removed, body.note)

    @app.post("/kb/compact")
    def compact() -> dict:
        require_writable()
        with write_lock:
            return kb.compact()

    @app.get("/kb/stats")
    def stats() -> dict:
        with write_lock:
            return kb.stats()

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
    Each worker process opens the KB read-only and loads its own index.
    """
    import json

    if os.environ.get("LINCE_PROJECT"):
        from .project import Project

        proj = Project.open(os.environ["LINCE_PROJECT"])
        mmap = os.environ.get("LINCE_MMAP") == "1"
        kb = proj.kb(read_only=True, mmap=mmap)
        over = json.loads(os.environ.get("LINCE_SETTINGS", "{}"))
        dis = proj.disambiguator(kb, os.environ.get("LINCE_PROFILE", "fast"), **over)
        if mmap:
            prewarm_mapped(kb, dis.s)
        return create_app(kb, writable=False, disambiguator=dis)

    from .adapters import WIKIDATA
    from .kb import Config

    kb = KnowledgeBase(
        os.environ["LINCE_KB"],
        WIKIDATA if os.environ.get("LINCE_WIKIDATA") == "1" else Config(),
        read_only=True,
    )
    mmap = os.environ.get("LINCE_MMAP") == "1"
    kb.load_index(mmap=mmap)
    settings = Settings(**json.loads(os.environ.get("LINCE_SETTINGS", "{}")))
    if mmap:
        prewarm_mapped(kb, settings)
    return create_app(kb, settings, writable=False)
