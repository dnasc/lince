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


def create_app(kb: KnowledgeBase, settings: Settings | None = None, writable: bool = True,
               serialize: bool = False) -> FastAPI:
    """``serialize=True`` restores one-request-at-a-time processing (baseline for load tests)."""
    app = FastAPI(title="agdistis-ng")
    dis = Disambiguator(kb, settings or Settings())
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


def app_from_env() -> FastAPI:
    """Factory for ``uvicorn --workers N --factory agdistis_ng.api:app_from_env``.

    Reads AGDISTIS_KB, AGDISTIS_WIKIDATA (1/0) and AGDISTIS_SETTINGS (JSON of Settings fields).
    Each worker process opens the KB read-only and loads its own index.
    """
    import json
    import os

    from .adapters import WIKIDATA
    from .kb import Config
    kb = KnowledgeBase(os.environ["AGDISTIS_KB"], WIKIDATA if os.environ.get("AGDISTIS_WIKIDATA") == "1"
                       else Config(), read_only=True)
    kb.load_index()
    settings = Settings(**json.loads(os.environ.get("AGDISTIS_SETTINGS", "{}")))
    return create_app(kb, settings, writable=False)
