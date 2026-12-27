"""Delta requests (inline N-Triples or JSON ops) and the job queue behind ``POST /kb/delta``.

Jobs run one at a time per process, and across processes through the KB's file lock. Job
records are JSON files beside the KB, so any worker can answer ``GET /kb/jobs/{id}``.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from lince.kb.store import KnowledgeBase, Refresher

KEEP_JOBS = 500
_BAD_URI = re.compile(r'[\s<>"{}|\\^`]')
_LANG = re.compile(r"^[A-Za-z]+(-[A-Za-z0-9]+)*$")


@dataclass
class DeltaSpec:
    added_files: list[str] = field(default_factory=list)
    removed_files: list[str] = field(default_factory=list)
    added_nt: str = ""
    removed_nt: str = ""
    delete_entities: list[str] = field(default_factory=list)
    note: str = ""
    batch_id: str | None = None
    refresh: bool = False  # also refresh the derived artefacts of the touched entities


def _uri(value: object, what: str) -> str:
    if not isinstance(value, str) or not value or _BAD_URI.search(value):
        raise ValueError(f'{what} must be a URI without spaces or <>"{{}}|\\^`: {value!r}')
    return value


def _triple_line(op: dict) -> str:
    s, p = _uri(op.get("s"), "s"), _uri(op.get("p"), "p")
    if ("o" in op) == ("literal" in op):
        raise ValueError("a triple needs exactly one of 'o' (URI) or 'literal'")
    if "o" in op:
        return f"<{s}> <{p}> <{_uri(op['o'], 'o')}> ."
    lit = op["literal"]
    if not isinstance(lit, str):
        raise ValueError("'literal' must be a string")
    lang = op.get("lang")
    if lang is not None and not (isinstance(lang, str) and _LANG.match(lang)):
        raise ValueError(f"bad language tag {lang!r}")
    return f"<{s}> <{p}> {json.dumps(lit, ensure_ascii=False)}{'@' + lang if lang else ''} ."


def _flag(value: object) -> bool:
    if value is None or isinstance(value, bool):
        return bool(value)
    raise ValueError("refresh must be true or false")


def spec_from_ops(body: dict) -> DeltaSpec:
    """JSON body ``{"ops": [{"op": "add"|"remove"|"delete_entity", ...}], "batch_id", "note"}``.

    ``add``/``remove`` take ``s``, ``p`` and either ``o`` (a URI) or ``literal`` (+ ``lang``);
    ``delete_entity`` takes ``entity``. Removals apply before additions whatever the order.
    """
    spec = DeltaSpec(
        note=str(body.get("note", "")),
        batch_id=body.get("batch_id"),
        refresh=_flag(body.get("refresh")),
    )
    if spec.batch_id is not None and not isinstance(spec.batch_id, str):
        raise ValueError("batch_id must be a string")
    ops = body.get("ops")
    if not isinstance(ops, list) or not all(isinstance(o, dict) for o in ops):
        raise ValueError("'ops' must be a list of objects")
    add, rem = [], []
    for op in ops:
        kind = op.get("op")
        if kind == "add":
            add.append(_triple_line(op))
        elif kind == "remove":
            rem.append(_triple_line(op))
        elif kind == "delete_entity":
            spec.delete_entities.append(_uri(op.get("entity"), "entity"))
        else:
            raise ValueError(f"unknown op {kind!r}: use add, remove or delete_entity")
    spec.added_nt, spec.removed_nt = "\n".join(add), "\n".join(rem)
    return spec


def _paths(body: dict, key: str) -> list[str]:
    # A bare string would be iterated per character: "/" made DuckDB glob the whole filesystem.
    value = body.get(key, [])
    if not isinstance(value, list) or not all(isinstance(p, str) and p for p in value):
        raise ValueError(f"'{key}' must be a list of file paths")
    return value


def spec_from_paths(body: dict) -> DeltaSpec:
    """The original body: server-side N-Triples file paths."""
    batch_id = body.get("batch_id")
    if batch_id is not None and not isinstance(batch_id, str):
        raise ValueError("batch_id must be a string")
    return DeltaSpec(
        added_files=_paths(body, "added"),
        removed_files=_paths(body, "removed"),
        note=str(body.get("note", "")),
        batch_id=batch_id,
        refresh=_flag(body.get("refresh")),
    )


def _write(dirpath: Path, name: str, text: str) -> list[str]:
    if not text.strip():
        return []
    f = dirpath / name
    f.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    return [str(f)]


def apply_spec(
    kb: KnowledgeBase,
    spec: DeltaSpec,
    workdir: Path,
    lock_timeout: float = 30.0,
    refresher: Refresher | None = None,
) -> dict:
    """Apply ``spec`` in this process, or through a short-lived writer when serving read-only.

    With ``spec.refresh`` the ``refresher`` also refreshes the derived artefacts of the touched
    entities, and its rows travel in the same record as the delta."""
    if spec.refresh and refresher is None:
        raise ValueError("refresh needs a project: serve with --project")
    workdir.mkdir(parents=True, exist_ok=True)
    try:
        args = {
            "added": spec.added_files + _write(workdir, "added.nt", spec.added_nt),
            "removed": spec.removed_files + _write(workdir, "removed.nt", spec.removed_nt),
            "note": spec.note,
            "batch_id": spec.batch_id,
            "delete_entities": spec.delete_entities,
            "refresher": refresher if spec.refresh else None,
        }
        if not kb.follower:
            return kb.apply_delta(**args)
        # The serving connection is released, so this process (or any other) can write.
        kb.release_connection()
        w = KnowledgeBase(kb.path, kb.config, lock_timeout=lock_timeout)
        try:
            result = w.apply_delta(**args)
        finally:
            w.close()
        kb.refresh()
        return result
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


class JobStoreError(OSError):
    """The job records cannot be written: the KB directory is read-only or not a directory."""


class DeltaJobs:
    def __init__(
        self,
        kb: KnowledgeBase,
        apply: Callable[[DeltaSpec, Path], dict] | None = None,
        refresher: Refresher | None = None,
    ):
        self.kb = kb
        d = kb.delta_dir
        self.root = (
            d if d is not None else Path(tempfile.mkdtemp(prefix="lince-deltas-"))
        ) / "jobs"
        self._apply = apply or (lambda spec, wd: apply_spec(kb, spec, wd, refresher=refresher))
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kb-delta")
        self._lock = threading.Lock()

    def _path(self, job_id: str) -> Path:
        return self.root / f"{job_id}.json"

    def _save(self, rec: dict) -> None:
        # Made on the first job, not at startup: a read-only server runs on a read-only mount.
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = self.root / f"{rec['id']}.{threading.get_ident()}.tmp"
            tmp.write_text(json.dumps(rec))
            tmp.replace(self._path(rec["id"]))
        except OSError as exc:
            raise JobStoreError(f"KB directory is not writable ({self.root}): {exc}") from exc

    def get(self, job_id: str) -> dict | None:
        if not re.fullmatch(r"[0-9a-f]{16}", job_id):
            return None
        try:
            return json.loads(self._path(job_id).read_text())
        except (OSError, ValueError):
            return None

    def run(self, spec: DeltaSpec, job_id: str | None = None) -> dict:
        """Execute now, serialised with the other jobs of this process; returns the job record."""
        job_id = job_id or uuid.uuid4().hex[:16]
        with self._lock:
            rec = self.get(job_id) or {
                "id": job_id,
                "created": time.time(),
                "batch_id": spec.batch_id,
            }
            self._save({**rec, "status": "running", "started": time.time()})
            try:
                result = self._apply(spec, self.root / job_id)
                rec.update(status="done", result=result)
            except Exception as exc:
                rec.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            rec["finished"] = time.time()
            self._save(rec)
        return rec

    def submit(self, spec: DeltaSpec) -> dict:
        job_id = uuid.uuid4().hex[:16]
        rec = {"id": job_id, "status": "queued", "created": time.time(), "batch_id": spec.batch_id}
        self._save(rec)
        self._prune()
        self._pool.submit(self.run, spec, job_id)
        return rec

    def _prune(self) -> None:
        files = sorted(self.root.glob("*.json"), key=lambda p: p.stat().st_mtime)
        for f in files[:-KEEP_JOBS]:
            f.unlink(missing_ok=True)

    def close(self) -> None:
        self._pool.shutdown(wait=True)
