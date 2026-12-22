"""Row patches of derived artefacts, published inside a delta record and replayed by every worker.

A refresh after a delta changes a few rows of the per-entity artefacts (dense and FastRP
vectors, coarse types, fine types, PageRank). The writer persists the new files, then puts the
changed rows in the delta record (``rec["artefacts"]``). A worker that replays the record
overlays them on the arrays it loaded (``PatchedRows``), so it serves the new rows without
re-reading the files. Applying a patch twice is harmless: a worker that loaded the files after
the writer wrote them replays rows it already has.
"""

from __future__ import annotations

import base64
import os
import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from lince.kb.store import KnowledgeBase


class PatchedRows:
    """Read-only view of ``base`` with some rows replaced and the length extended to ``n``."""

    def __init__(self, base, ids: np.ndarray, rows: np.ndarray, n: int):
        ids = np.asarray(ids, dtype=np.int64)
        rows = np.asarray(rows)
        if isinstance(base, PatchedRows):  # flatten: one level of overlay however many patches
            keep = ~np.isin(base.ids, ids)
            ids = np.concatenate([base.ids[keep], ids])
            rows = np.concatenate([base.rows[keep], rows.astype(base.rows.dtype)])
            n = max(n, base.n)
            base = base.base
        order = np.argsort(ids, kind="stable")
        self.base, self.ids, self.rows = base, ids[order], rows[order]
        self.n = max(int(n), len(base))
        self.dtype = base.dtype
        self.shape = (self.n, *base.shape[1:])

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx):
        scalar = np.ndim(idx) == 0
        i = np.atleast_1d(np.asarray(idx, dtype=np.int64))
        out = np.zeros((*i.shape, *self.shape[1:]), dtype=self.dtype)
        inb = i < len(self.base)
        if inb.any():
            out[inb] = self.base[i[inb]]
        if len(self.ids):
            pos = np.minimum(np.searchsorted(self.ids, i), len(self.ids) - 1)
            hit = self.ids[pos] == i
            out[hit] = self.rows[pos[hit]]
        return out[0] if scalar else out

    def __array__(self, dtype=None, copy=None):
        out = self.materialize()
        return out if dtype is None else out.astype(dtype)

    def materialize(self) -> np.ndarray:
        """The patched array as one contiguous copy (a block copy of the base, then the rows)."""
        out = np.empty(self.shape, dtype=self.dtype)
        nb = len(self.base)
        out[:nb] = self.base
        out[nb:] = 0
        out[self.ids] = self.rows
        return out


def _key(path: str | Path) -> str:
    return str(Path(path).resolve())


def mapped_file(arr) -> str | None:
    """Path of the file ``arr`` is a read-only map of, following views to their base."""
    while arr is not None:
        if isinstance(arr, np.memmap) and arr.filename and arr.mode == "r":
            return str(arr.filename)
        arr = getattr(arr, "base", None)
    return None


def _at_head(kb, patch: dict) -> bool:
    """Whether ``patch`` is the newest record: only then do the files hold this version's rows.

    The files hold the newest rows, so a worker replaying an older record would map rows of later
    versions; it keeps the overlay until it reaches the head record."""
    from lince.kb.publication import head

    d = getattr(kb, "delta_dir", None)
    return d is not None and "kb_version" in patch and head(d) == int(patch["kb_version"])


def _remapped(d: str, ids: np.ndarray, vec: np.ndarray, has: np.ndarray, n: int):
    """``(vectors, has)`` of ``d`` mapped again when the files already hold the record's rows.

    The writer persists the rows before it publishes the record, so a worker serving mapped
    files needs no overlay: its engine then maps the pages every worker shares instead of
    folding a private copy (2.4 GB for the potion dense index at Wikidata5M size, issue 127)."""
    try:
        v = np.load(Path(d) / "vectors.npy", mmap_mode="r")
        h = np.load(Path(d) / "has.npy", mmap_mode="r")
    except (OSError, ValueError):
        return None
    if min(len(v), len(h)) < n + 1 or v.shape[1:] != vec.shape[1:]:
        return None
    if not (np.array_equal(v[ids], vec.astype(v.dtype)) and np.array_equal(h[ids], has)):
        return None
    return v, h


def pack_rows(ids: np.ndarray, vectors: np.ndarray, has: np.ndarray) -> dict:
    v = np.ascontiguousarray(vectors, dtype=np.float16)
    return {
        "ids": [int(i) for i in ids],
        "dim": int(v.shape[1]),
        "data": base64.b64encode(v.tobytes()).decode(),
        "has": [bool(h) for h in has],
    }


def unpack_rows(p: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = np.asarray(p["ids"], dtype=np.int64)
    v = np.frombuffer(base64.b64decode(p["data"]), dtype=np.float16).reshape(len(ids), p["dim"])
    return ids, v, np.asarray(p["has"], dtype=bool)


def write_array(path: Path, ids: np.ndarray, rows: np.ndarray, n: int) -> None:
    """Set ``rows`` at ``ids`` in the ``.npy`` file at ``path``, growing it to ``n`` rows.

    A new file always replaces the old one by rename: an engine that mapped the old file keeps
    its inode, so a held snapshot never sees rows of a record it has not replayed (#248)."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        old = np.load(path, mmap_mode="r") if path.exists() else None
        if old is not None and len(old) >= n:
            shutil.copyfile(path, tmp)
            new = np.load(tmp, mmap_mode="r+")
            new[ids] = rows.astype(new.dtype)
            new.flush()
            del new
        else:
            dtype = rows.dtype if old is None else old.dtype
            tail = rows.shape[1:] if old is None else old.shape[1:]
            grown = np.zeros((n, *tail), dtype=dtype)
            if old is not None:
                grown[: len(old)] = old
            grown[ids] = rows.astype(dtype)
            with open(tmp, "wb") as f:
                np.save(f, grown)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def patched(base, ids, rows, n) -> np.ndarray:
    """``PatchedRows`` typed as the array it stands in for."""
    return cast(np.ndarray, PatchedRows(base, ids, rows, n))


_PAGERANK: dict[str, tuple[int, dict[int, float]]] = {}
_LOCK = threading.Lock()
_generation = 0
_TEAM: dict[str, np.ndarray] = {}


def generation() -> int:
    """Bumped by every ``apply_patch`` and ``reset``: a snapshot built before it lacks those rows."""
    return _generation


def _bump() -> None:
    global _generation
    with _LOCK:
        _generation += 1


def team_flags(path: str | Path) -> np.ndarray:
    """Read once, then changed only by the version records this process replays, so Python and
    a Rust snapshot of the same ``generation`` hold the same flags (a file swap alone does not)."""
    key = _key(path)
    got = _TEAM.get(key)
    if got is None:
        with _LOCK:
            got = _TEAM.get(key)
            if got is None:
                got = _TEAM[key] = np.load(Path(key) / "flags.npy", mmap_mode="r")
    return got


def _patched_flags(flags: np.ndarray, p: dict, n: int) -> np.ndarray:
    out = np.zeros(max(n + 1, len(flags)), dtype=flags.dtype)
    out[: len(flags)] = flags
    out[np.asarray(p["ids"], dtype=np.int64)] = np.asarray(p["flags"], dtype=flags.dtype)
    return out


def invalidate_team(path: str | Path) -> None:
    with _LOCK:
        _TEAM.pop(_key(path), None)
    _bump()


def solid_dense(path: str | Path):
    """``DenseIndex.load(path)`` with any row overlay folded into plain arrays, for the Rust engine.

    The folded index replaces the cached one, so Python reads the same buffer the engine holds and
    the overlay's base is freed once the previous engine is dropped: one copy per refresh delta, not
    one per engine. A patch that lands meanwhile keeps its own entry (the caller rebuilds on the
    bumped ``generation``)."""
    from lince.index.dense import _INDEXES, DenseIndex

    di = DenseIndex.load(path)
    if not isinstance(di.vectors, PatchedRows) and not isinstance(di.has, PatchedRows):
        return di
    solid = DenseIndex(np.asarray(di.vectors), np.asarray(di.has), di.card)
    with _LOCK:
        for key, cur in list(_INDEXES.items()):
            if cur is di:
                _INDEXES[key] = solid
    return solid


def solid_gnn(path: str | Path):
    """``GnnIndex.load(path)`` with its row overlay folded into plain arrays (as ``solid_dense``).

    The cached index keeps the folded arrays, so each refresh delta is copied once (1.2 GB at
    Wikidata5M size) and Python reads the buffer the engine holds."""
    from lince.artefacts.gnn import GnnIndex

    gi = GnnIndex.load(path)
    with _LOCK:
        if isinstance(gi.vectors, PatchedRows) or isinstance(gi.has, PatchedRows):
            gi.vectors, gi.has = np.asarray(gi.vectors), np.asarray(gi.has)
    return gi


_SOLID_PAGERANK: dict[str, tuple[int, np.ndarray]] = {}


def solid_pagerank(base: np.ndarray, graph_dir: str | Path) -> np.ndarray:
    """``overlay_pagerank`` as one array, folded once per ``generation``."""
    key, gen = _key(graph_dir), _generation
    got = _SOLID_PAGERANK.get(key)
    if got is not None and got[0] == gen and len(got[1]) >= len(base):
        return got[1]
    pr = overlay_pagerank(base, graph_dir)
    if isinstance(pr, PatchedRows):
        pr = pr.materialize()
        _SOLID_PAGERANK[key] = (gen, pr)
    return pr


def overlay_pagerank(base: np.ndarray, graph_dir: str | Path) -> np.ndarray:
    """PageRank with the refreshed rows of ``graph_dir`` (``base`` as loaded when there are none)."""
    got = _PAGERANK.get(_key(graph_dir))
    if not got or not got[1]:
        return base
    n, rows = got
    ids = np.fromiter(rows, dtype=np.int64, count=len(rows))
    return patched(base, ids, np.asarray([rows[int(i)] for i in ids], dtype=base.dtype), n)


def apply_patch(kb, patch: dict) -> None:
    """Overlay a record's refreshed rows on this process's loaded artefacts."""
    from lince.artefacts.gnn import GnnIndex
    from lince.artefacts.types import TypeIndex
    from lince.index.dense import _INDEXES, DenseIndex

    n = int(patch["n"])
    for d, p in patch.get("rows", {}).items():
        ids, vec, has = unpack_rows(p)
        want = _key(d)
        files = _remapped(want, ids, vec, has, n) if _at_head(kb, patch) else None
        with _LOCK:
            for key, di in list(_INDEXES.items()):
                if key.split("|")[0] != want:
                    continue
                if files is not None and key.endswith("|mmap=1"):
                    _INDEXES[key] = DenseIndex(*files, di.card)
                    continue
                _INDEXES[key] = DenseIndex(
                    patched(di.vectors, ids, vec, n + 1),
                    patched(di.has, ids, has, n + 1),
                    di.card,
                )
        with _LOCK:  # solid_gnn folds under the same lock
            for key, gi in list(GnnIndex._cache.items()):
                if _key(key) != want:
                    continue
                base = gi.vectors.base if isinstance(gi.vectors, PatchedRows) else gi.vectors
                if files is not None and mapped_file(base) is not None:
                    gi.vectors, gi.has = files
                    continue
                gi.vectors = patched(gi.vectors, ids, vec, n + 1)
                gi.has = patched(gi.has, ids, has, n + 1)
    c = patch.get("coarse")
    if c is not None and getattr(kb, "_coarse", None) is not None:
        arr = np.zeros(max(n + 1, len(kb._coarse)), dtype=np.int8)
        arr[: len(kb._coarse)] = kb._coarse
        arr[np.asarray(c["ids"], dtype=np.int64)] = np.asarray(c["codes"], dtype=np.int8)
        kb._coarse = arr
    for d, p in patch.get("pagerank", {}).items():
        cur = _PAGERANK.setdefault(_key(d), (n, {}))
        _PAGERANK[_key(d)] = (max(n, cur[0]), cur[1])
        cur[1].update(zip(p["ids"], p["values"], strict=True))
    team = patch.get("team") or {}
    if isinstance(team, list):  # records written before #131 name the directory only
        team = dict.fromkeys(team)
    with _LOCK:
        for d, p in team.items():
            flags = _TEAM.get(_key(d))
            if flags is not None:
                if p is None:
                    del _TEAM[_key(d)]
                else:
                    _TEAM[_key(d)] = _patched_flags(flags, p, n)
    for d, p in patch.get("types", {}).items():
        ti = TypeIndex.shared_if_loaded(d)
        if ti is not None:
            ti.patch(p["ids"], p["rows"])
    _bump()


def reset(kb) -> None:
    """Drop every in-process copy of the artefacts so that the next use reads the files again."""
    from lince.artefacts.gnn import GnnIndex
    from lince.artefacts.types import TypeIndex
    from lince.index.dense import _INDEXES

    _INDEXES.clear()
    GnnIndex._cache.clear()
    TypeIndex.forget_shared()
    _PAGERANK.clear()
    _SOLID_PAGERANK.clear()
    with _LOCK:
        _TEAM.clear()
    _bump()


def attach(kb: KnowledgeBase) -> KnowledgeBase:
    """Make ``kb`` overlay its delta records' refreshed rows on this process's loaded artefacts."""
    kb.on_patch, kb.on_reset = apply_patch, reset
    return kb
