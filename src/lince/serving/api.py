"""HTTP API. ``POST /AGDISTIS`` keeps the original form API (``text=…&type=agdistis``)."""

from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from fastapi import FastAPI, Form, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ModelWrapValidatorHandler, PrivateAttr, StrictInt, model_validator

from lince.artefacts.patches import attach
from lince.core.document import Document, MentionLimitError
from lince.core.env import AnnotationEnv, WorkerEnv, read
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
from lince.serving.limits import AnnotationBodyLimit, mention_cap
from lince.serving.nif import CONTENT_TYPE as NIF_CONTENT_TYPE
from lince.serving.nif import NIF_OPENAPI, TURTLE, answer, parse_request, serialize

log = logging.getLogger(__name__)


class MentionOffsets(BaseModel):
    start: StrictInt
    end: StrictInt


class DisambiguateIn(BaseModel):
    text: str
    mentions: list[MentionOffsets] | None = None
    _over_cap: int | None = PrivateAttr(None)

    @model_validator(mode="wrap")
    @classmethod
    def _count_mentions(cls, data: Any, handler: ModelWrapValidatorHandler) -> DisambiguateIn:
        """A list over LINCE_MAX_MENTIONS is counted, not parsed: the 16 MiB body cap alone
        admits about 700k mention objects."""
        cap = mention_cap.get()
        raw = data.get("mentions") if isinstance(data, dict) else None
        if cap is None or not isinstance(raw, list) or len(raw) <= cap:
            return handler(data)
        body = handler({**data, "mentions": None})
        body._over_cap = len(raw)
        return body

    @property
    def mentions_over_cap(self) -> int | None:
        return self._over_cap


class BatchDocIn(DisambiguateIn):
    id: str | None = None  # echoed in the result; default: the position in the list


class BatchIn(BaseModel):
    documents: list[BatchDocIn]


class EntityOut(BaseModel):
    namedEntity: str  # noqa: N815 (wire name of the AGDISTIS API)
    start: int
    offset: int
    disambiguatedURL: str | None  # noqa: N815 (wire name of the AGDISTIS API)
    score: float


class DocOut(BaseModel):
    id: str
    kb_version: int
    entities: list[EntityOut]


class DocErrorDetail(BaseModel):
    status: int  # what /disambiguate would have answered for this document alone
    detail: str


class DocError(BaseModel):
    id: str
    error: DocErrorDetail


class BatchOut(BaseModel):
    kb_version: int  # one version for the whole batch
    results: list[DocOut | DocError]  # in input order


def _entity(m, uri: str | None, score: float) -> dict:
    return {
        "namedEntity": m.surface,
        "start": m.start,
        "offset": m.end - m.start,
        "disambiguatedURL": uri,
        "score": score,
    }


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

    def __init__(
        self,
        kb: KnowledgeBase,
        dis,
        writable: bool,
        serialize: bool,
        refresher,
        batch_engine,
        limits: AnnotationEnv,
    ) -> None:
        self.kb = kb
        self.dis = dis
        self.batch_engine = batch_engine
        self.limits = limits
        # shared by all batches, so concurrent batches cannot multiply the threads
        self.pool = ThreadPoolExecutor(self.limits.threads(), thread_name_prefix="lince-batch")
        self.writable = writable
        self.refresher = refresher
        # Reads need no lock: they use immutable snapshots (CSR graph, in-memory index) and
        # thread-local scratch state. Writes, and stats (which queries DuckDB on the shared
        # connection), are serialised.
        self.write_lock = threading.Lock()
        self.read_lock = threading.Lock() if serialize else None
        self.jobs = DeltaJobs(kb, refresher=refresher)

    def check_chars(self, chars: int) -> None:
        if chars > self.limits.batch_max_chars:
            raise HTTPException(
                413,
                f"{chars} characters; the limit is {self.limits.batch_max_chars} "
                "(LINCE_BATCH_MAX_CHARS)",
            )

    def document(self, body: DisambiguateIn, doc_id: str = "doc") -> Document:
        text, mentions, max_mentions = body.text, body.mentions, self.limits.max_mentions
        try:
            if body.mentions_over_cap is not None:
                raise MentionLimitError(f"document exceeds the limit of {max_mentions} mentions")
            if mentions is None:
                return Document.from_annotated(text, doc_id, max_mentions=max_mentions)
            offsets = [(mention.start, mention.end) for mention in mentions]
            return Document.from_offsets(text, offsets, doc_id, max_mentions=max_mentions)
        except MentionLimitError as exc:
            raise HTTPException(413, f"{exc} (LINCE_MAX_MENTIONS)") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    def run(self, body: DisambiguateIn) -> dict:
        self.check_chars(len(body.text))
        doc = self.document(body)
        self.kb.refresh()  # adopt versions published by another process (no-op unless following)
        if self.read_lock is not None:
            with self.read_lock:
                results, trace = self.dis.run(doc)
        else:
            results, trace = self.dis.run(doc)
        return {
            "kb_version": trace.kb_version,
            "entities": [_entity(r.mention, r.uri, r.score) for r in results],
        }

    def disambiguate(self, body: DisambiguateIn) -> dict:
        return self.run(body)

    def disambiguate_batch(self, body: BatchIn) -> dict:
        """Link documents against one KB version. Document parsing and inference errors appear
        as result items. Schema errors return 422 for the request, and batch limits return 413."""
        lim, n = self.limits, len(body.documents)
        if n > lim.batch_max_docs:
            raise HTTPException(
                413, f"{n} documents; the limit is {lim.batch_max_docs} (LINCE_BATCH_MAX_DOCS)"
            )
        self.check_chars(sum(len(d.text) for d in body.documents))
        ids = [d.id if d.id is not None else str(k) for k, d in enumerate(body.documents)]
        results: list[dict] = [{} for _ in range(n)]
        docs, slots = [], []
        for k, d in enumerate(body.documents):
            try:
                docs.append(self.document(d, ids[k]))
                slots.append(k)
            except HTTPException as exc:
                results[k] = {
                    "id": ids[k],
                    "error": {"status": exc.status_code, "detail": exc.detail},
                }
        if self.read_lock is not None:
            with self.read_lock:
                version, linked = self._link(docs)
        else:
            version, linked = self._link(docs)
        for k, got in zip(slots, linked, strict=True):
            if isinstance(got, Exception):
                results[k] = {"id": ids[k], "error": {"status": 500, "detail": str(got)}}
            else:
                results[k] = {"id": ids[k], "kb_version": version, "entities": got}
        return {"kb_version": version, "results": results}

    def _link(self, docs: list[Document]) -> tuple[int, list[list[dict] | Exception]]:
        """The Rust engine's snapshot (one ``annotate_batch`` call on its rayon pool), or one
        pinned graph version for the Python ``Disambiguator`` on the shared thread pool
        (sequential under ``serialize`` or without the in-memory index)."""
        if self.batch_engine is not None and docs:
            got = self._link_rust(self.batch_engine, docs)
            if got is not None:
                return got
        self.kb.refresh()
        g = self.kb.graph

        def one(doc: Document) -> list[dict] | Exception:
            try:
                results, _ = self.dis.run(doc, g)
            except Exception as exc:  # one document must not fail the batch
                log.exception("batch document %s", doc.id)
                return exc
            return [_entity(r.mention, r.uri, r.score) for r in results]

        # without the in-memory index lookups run SQL on the one DuckDB connection, which
        # refuses concurrent calls
        if self.read_lock is not None or self.kb.index is None or len(docs) < 2:
            return g.version, [one(d) for d in docs]
        return g.version, list(self.pool.map(one, docs))

    def _link_rust(
        self, eng_api, docs: list[Document]
    ) -> tuple[int, list[list[dict] | Exception]] | None:
        """None when the engine cannot be built and ``LINCE_BATCH_ENGINE`` is ``auto``: from then
        on batches use the Python pool. A failing batch is retried one document at a time on the
        same engine, so only the documents that fail get an error."""
        try:
            version, eng = eng_api.snapshot()
        except ValueError as exc:
            if self.limits.batch_engine == "rust":
                raise HTTPException(500, f"the Rust engine cannot be built: {exc}") from exc
            log.warning("batch route: Python engine from now on (%s)", exc)
            self.batch_engine = None
            return None
        try:
            preds: list = eng_api.annotate(eng, docs)
        except Exception:  # find the documents that fail; the others still get answers
            log.exception("Rust batch of %d documents", len(docs))
            preds = []
            for d in docs:
                try:
                    preds.append(eng_api.annotate(eng, [d])[0])
                except Exception as exc:
                    log.exception("batch document %s", d.id)
                    preds.append(exc)
        return version, [
            p
            if isinstance(p, Exception)
            else [_entity(m, uri, s) for m, (uri, s, _) in zip(d.mentions, p, strict=True)]
            for d, p in zip(docs, preds, strict=True)
        ]

    def agdistis_compat(self, text: str = Form(...), type: str = Form("agdistis")) -> list[dict]:
        if type != "agdistis":
            raise HTTPException(400, "only type=agdistis is supported")
        return self.run(DisambiguateIn(text=text))["entities"]

    async def nif(self, request: Request) -> Response:
        """GERBIL's NIF web-service contract: one or more ``nif:Context`` with ``nif:Phrase``
        mentions in, the same graph with ``itsrdf:taIdentRef`` on each phrase out."""
        ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype not in TURTLE:
            raise HTTPException(415, f"Content-Type must be one of {', '.join(TURTLE)}")
        raw = await request.body()
        text, version = await run_in_threadpool(self._nif, raw)
        return Response(
            text,
            media_type=NIF_CONTENT_TYPE.format(ctype),
            headers={"X-Lince-KB-Version": str(version)},
        )

    def _nif(self, raw: bytes) -> tuple[str, int]:
        try:
            g, contexts = parse_request(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        if not contexts:
            raise HTTPException(400, "no nif:Context with nif:isString")
        lim = self.limits
        if len(contexts) > lim.batch_max_docs:
            raise HTTPException(
                413,
                f"{len(contexts)} contexts; the limit is {lim.batch_max_docs} "
                "(LINCE_BATCH_MAX_DOCS)",
            )
        self.check_chars(sum(len(d.text) for d, _ in contexts))
        docs = []
        for d, _ in contexts:
            try:
                offsets = [(m.start, m.end) for m in d.mentions]
                docs.append(
                    Document.from_offsets(d.text, offsets, d.id, max_mentions=lim.max_mentions)
                )
            except MentionLimitError as exc:
                raise HTTPException(413, f"{d.id}: {exc} (LINCE_MAX_MENTIONS)") from exc
            except ValueError as exc:
                raise HTTPException(400, f"{d.id}: {exc}") from exc
        if self.read_lock is not None:
            with self.read_lock:
                version, linked = self._link(docs)
        else:
            version, linked = self._link(docs)
        for doc, (_, nodes), got in zip(docs, contexts, linked, strict=True):
            if isinstance(got, Exception):
                raise HTTPException(500, f"{doc.id}: {got}")
            answer(g, nodes, doc, got)
        return serialize(g), version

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
    batch_engine=None,
    limits: AnnotationEnv | None = None,
) -> FastAPI:
    """``serialize=True`` restores one-request-at-a-time processing (baseline for load tests).

    ``disambiguator``: any object with ``run(doc)`` and ``warm()`` (e.g. ``Project.disambiguator``),
    used instead of one built from ``settings``. ``refresher`` (``Project.refresher()``) lets a
    delta ask for ``refresh: true``: the derived artefacts of the touched entities are refreshed
    in the same version. ``batch_engine`` (``project_batch_engine``) links the documents of
    ``/disambiguate/batch`` in one call; without it they run on a thread pool over the
    disambiguator. ``limits`` default to the annotation and batch environment settings."""
    dis = disambiguator or Disambiguator(kb, settings or Settings())
    _require_patch_hooks(kb, getattr(dis, "s", None), refresher)
    app = FastAPI(title="lince")
    dis.warm()  # load lazy resources before the thread pool serves requests concurrently
    limits = limits or read(AnnotationEnv)
    app.add_middleware(
        AnnotationBodyLimit,
        limit=limits.max_request_bytes,
        max_mentions=limits.max_mentions,
        nif_limit=limits.nif_max_bytes,
    )
    routes = _Routes(kb, dis, writable, serialize, refresher, batch_engine, limits)
    app.post("/disambiguate")(routes.disambiguate)
    app.post(
        "/disambiguate/batch",
        response_model=BatchOut,
        responses={
            413: {
                "description": "over LINCE_BATCH_MAX_DOCS, LINCE_BATCH_MAX_CHARS or LINCE_MAX_REQUEST_BYTES"
            }
        },
    )(routes.disambiguate_batch)
    app.post("/disambiguate/nif", response_class=Response, **NIF_OPENAPI)(routes.nif)
    app.post("/AGDISTIS")(routes.agdistis_compat)
    app.post("/kb/delta")(routes.delta)
    app.get("/kb/jobs/{job_id}")(routes.delta_job)
    app.post("/kb/compact")(routes.compact)
    app.get("/kb/stats")(routes.stats)
    app.router.on_shutdown.append(routes.jobs.close)
    app.router.on_shutdown.append(routes.pool.shutdown)
    return app


def project_batch_engine(
    proj,
    kb: KnowledgeBase,
    profile: str | None,
    settings: Settings,
    limits: AnnotationEnv | None = None,
    model_dir: str | None = None,
):
    """The project or standalone model's Rust engine, built on the first batch, or None (Python
    thread pool) when ``LINCE_BATCH_ENGINE=python`` or the cheap checks refuse the profile;
    with ``rust`` a refusal is a ``ProjectError`` at startup. ``model_dir``: the local model2vec
    directory a dense stage needs (``serve --model-dir``)."""
    from lince.engines.annotate import RustEngine, make_rust_engine, rust_refusal
    from lince.engines.rust import VersionedEngine
    from lince.project.project import ProjectError

    limits = limits or read(AnnotationEnv)
    if limits.batch_engine == "python":
        return None
    if profile == "quality":
        why = "profile 'quality' (cross-encoder) runs in Python only"
    elif kb.index is None:
        why = "the engine needs the in-memory index (no --no-index)"
    else:
        why = rust_refusal(proj, settings, model_dir)
    if why:
        if limits.batch_engine == "rust":
            raise ProjectError(f"LINCE_BATCH_ENGINE=rust is not possible: {why}")
        log.warning("batch route: Python engine (%s)", why)
        return None
    build = lambda: make_rust_engine(proj, kb, settings, model_dir)  # noqa: E731
    return RustEngine(VersionedEngine(kb, build, lazy=True), limits.threads())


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

    Reads LINCE_KB, LINCE_WIKIDATA (1/0) and LINCE_SETTINGS (JSON of Settings fields) or
    LINCE_MODEL_CARD, or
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
        app = create_app(
            kb,
            writable=e.writable,
            disambiguator=dis,
            refresher=proj.refresher(),
            batch_engine=project_batch_engine(proj, kb, e.profile, dis.s, model_dir=e.model_dir),
        )
        kb.follow()
        return app

    from lince.kb.adapters import WIKIDATA
    from lince.kb.store import Config

    if not e.kb:
        raise RuntimeError("app_from_env needs LINCE_KB or LINCE_PROJECT")
    if e.model_card and e.writable:
        raise ValueError("LINCE_MODEL_CARD requires read-only serving")
    if e.model_dir and not e.model_card:
        raise ValueError("LINCE_MODEL_DIR with LINCE_KB needs LINCE_MODEL_CARD")
    kb = attach(
        KnowledgeBase(e.kb, WIKIDATA if e.wikidata else Config(), read_only=True, lock_timeout=30.0)
    )
    if e.model_card:
        from lince.ranking.modelcard import check_card_kb, serving_settings

        settings = serving_settings(e.model_card, e.card_root)
        check_card_kb(e.model_card, kb.fingerprint(), e.allow_kb_mismatch)
    else:
        settings = Settings(**e.settings)
    kb.load_index(mmap=e.mmap)
    engine = (
        project_batch_engine(None, kb, None, settings, model_dir=e.model_dir)
        if e.model_card
        else None
    )
    if e.mmap:
        prewarm_mapped(kb, settings)
    app = create_app(kb, settings, writable=e.writable, batch_engine=engine)
    kb.follow()
    return app
