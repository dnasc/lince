"""Which engine links the documents of an annotation request: the Rust engine snapshot when the
server has one, else the Python ``Disambiguator``. Every annotation route goes through here."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from fastapi import HTTPException
from pydantic import BaseModel

from lince.core.document import Document
from lince.core.env import AnnotationEnv
from lince.kb.store import KnowledgeBase

log = logging.getLogger(__name__)


def entity(m, uri: str | None, score: float) -> dict:
    return {
        "namedEntity": m.surface,
        "start": m.start,
        "offset": m.end - m.start,
        "disambiguatedURL": uri,
        "score": score,
    }


NO_MARKS = (
    'no <entity>…</entity> marks and no "mentions": nothing to link. Mark the mentions, '
    'or send "mentions": [] for a document that has none'
)


def unmarked(mentions: list | None, doc: Document) -> dict:
    """``{"warnings": [NO_MARKS]}`` for a document that relied on marks and has none, else
    ``{}``: an explicit empty ``mentions`` is a document without mentions, not a mistake."""
    return {"warnings": [NO_MARKS]} if mentions is None and not doc.mentions else {}


def _rust_entities(doc: Document, pred: list) -> list[dict]:
    return [entity(m, uri, s) for m, (uri, s, _) in zip(doc.mentions, pred, strict=True)]


class HealthOut(BaseModel):
    kb_version: int  # the version this worker holds; the next annotation adopts newer ones
    profile: str | None  # None: served from --kb, not a project
    engine: Literal["rust", "python"]  # the engine this worker answers on
    engine_fallback: str | None  # why this worker left Rust under LINCE_BATCH_ENGINE=auto


class Linker:
    """``engine`` (``project_batch_engine``) or ``dis``; ``sequential`` (``serialize``) keeps the
    Python batch path off the thread pool."""

    def __init__(
        self, kb: KnowledgeBase, dis, engine, limits: AnnotationEnv, sequential: bool
    ) -> None:
        self.kb, self.dis, self.limits = kb, dis, limits
        self.engine: Any = engine
        self.sequential = sequential
        self.fallback: str | None = None
        # shared by all batches, so concurrent batches cannot multiply the threads
        self.pool = ThreadPoolExecutor(limits.threads(), thread_name_prefix="lince-batch")

    def one(self, doc: Document) -> tuple[int, list[dict]]:
        """A one-document batch on the engine; an engine fault is the request's 500, as a Python
        fault is."""
        snap = self._snapshot()
        if snap is not None:
            version, eng = snap
            (pred,) = self.engine.annotate(eng, [doc])
            return version, _rust_entities(doc, pred)
        self.kb.refresh()  # adopt versions published by another process (no-op unless following)
        results, trace = self.dis.run(doc)
        return trace.kb_version, [entity(r.mention, r.uri, r.score) for r in results]

    def many(self, docs: list[Document]) -> tuple[int, list[list[dict] | Exception]]:
        """The Rust engine's snapshot (one ``annotate_batch`` call on its rayon pool), or one
        pinned KB version (graph and index) for the Python ``Disambiguator`` on the shared thread
        pool (sequential under ``serialize`` or without the in-memory index)."""
        if docs:
            got = self._many_rust(docs)
            if got is not None:
                return got
        self.kb.refresh()
        kb = self.kb.pinned()

        def one(doc: Document) -> list[dict] | Exception:
            try:
                results, _ = self.dis.run(doc, kb)
            except Exception as exc:  # one document must not fail the batch
                log.exception("batch document %s", doc.id)
                return exc
            return [entity(r.mention, r.uri, r.score) for r in results]

        # without the in-memory index lookups run SQL on the one DuckDB connection, which
        # refuses concurrent calls
        if self.sequential or kb.index is None or len(docs) < 2:
            return kb.version, [one(d) for d in docs]
        return kb.version, list(self.pool.map(one, docs))

    def _many_rust(self, docs: list[Document]) -> tuple[int, list[list[dict] | Exception]] | None:
        """A failing batch is retried one document at a time on the same engine, so only the
        documents that fail get an error."""
        snap = self._snapshot()
        if snap is None:
            return None
        version, eng = snap
        try:
            preds: list = self.engine.annotate(eng, docs)
        except Exception:  # find the documents that fail; the others still get answers
            log.exception("Rust batch of %d documents", len(docs))
            preds = []
            for d in docs:
                try:
                    preds.append(self.engine.annotate(eng, [d])[0])
                except Exception as exc:
                    log.exception("batch document %s", d.id)
                    preds.append(exc)
        return version, [
            p if isinstance(p, Exception) else _rust_entities(d, p)
            for d, p in zip(docs, preds, strict=True)
        ]

    def _snapshot(self) -> tuple[int, Any] | None:
        """``(kb version, engine)``, or None without an engine or once it cannot be built under
        ``LINCE_BATCH_ENGINE=auto``: from then on every route uses Python."""
        if self.engine is None:
            return None
        try:
            return self.engine.snapshot()
        except ValueError as exc:
            if self.limits.batch_engine == "rust":
                raise HTTPException(500, f"the Rust engine cannot be built: {exc}") from exc
            log.warning("Rust engine: Python engine from now on (%s)", exc)
            self.fallback, self.engine = str(exc), None
            return None

    def health(self) -> HealthOut:
        """Liveness and the engine this worker answers on, without a KB query. ``kb_version`` is
        the version the worker holds: no refresh, which could replay a backlog of delta records
        within the probe's timeout."""
        return HealthOut(
            kb_version=self.kb.version,
            profile=getattr(self.dis, "profile", None),
            engine="python" if self.engine is None else "rust",
            engine_fallback=self.fallback,
        )
