"""HTTP API. ``POST /AGDISTIS`` keeps the original form API (``text=…&type=agdistis``)."""

from __future__ import annotations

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


def create_app(kb: KnowledgeBase, settings: Settings | None = None, writable: bool = True) -> FastAPI:
    app = FastAPI(title="agdistis-ng")
    dis = Disambiguator(kb, settings or Settings())
    # DuckDB connections are not safe for concurrent use from threads; serialise KB access.
    lock = threading.Lock()

    def run(text: str) -> dict:
        try:
            doc = Document.from_annotated(text)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        with lock:
            results, trace = dis.run(doc)
        return {
            "kb_version": trace.kb_version,
            "entities": [{"namedEntity": r.mention.surface, "start": r.mention.start,
                          "offset": r.mention.end - r.mention.start, "disambiguatedURL": r.uri,
                          "score": r.score} for r in results],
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
        with lock:
            return kb.apply_delta(body.added, body.removed, body.note)

    @app.post("/kb/compact")
    def compact() -> dict:
        require_writable()
        with lock:
            return kb.compact()

    @app.get("/kb/stats")
    def stats() -> dict:
        with lock:
            return kb.stats()

    return app
