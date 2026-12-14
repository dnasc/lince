"""Delta-folded engine arrays written once per KB state and mapped read-only by every worker.

A delta makes each ``serve --workers N`` process rebuild its Rust engine over flat arrays: the
index with its overlay folded in (``MemIndex.merged``) and the patched CSR
(``GraphVersion.csr_arrays``). Folded in each worker, those copies are private memory, about
1.5 GB per worker at Wikidata5M size (issue 127). With ``mmap`` serving, the first worker to need
a state folds it into ``<kb>.deltas/folded/`` under a file lock; the others map the same files, so
the pages are shared through the page cache like the base snapshot's.

A state is named by a digest of the mapped base files and the delta content, so a worker never
maps arrays for a state other than its own. Without mmap, without a delta directory, or when it
cannot be written, the arrays are folded in process as before.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import logging
import os
import shutil
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lince.artefacts.patches import mapped_file
from lince.index.memindex import MemIndex, Overlay

if TYPE_CHECKING:
    from lince.graph.csr import GraphVersion
    from lince.kb.store import KnowledgeBase

KEEP = 4  # states kept per kind; a dropped state's files live on while an older engine maps them


def _identity(path: str) -> list[int]:
    st = os.stat(path)
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


_warned: set[str] = set()


def _warn_once(kind: str, exc: Exception) -> None:
    if kind not in _warned:
        _warned.add(kind)
        logging.getLogger(__name__).warning(
            "folded %s arrays are not shared (%s); each worker folds its own copy", kind, exc
        )


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sizes(path: Path) -> dict[str, int]:
    return {f.name: f.stat().st_size for f in sorted(path.iterdir()) if f.name != "done"}


def _complete(path: Path) -> bool:
    """``done`` is written last and names every file with its size: a crash leaves no match."""
    try:
        done = json.loads((path / "done").read_text())
        return done["sizes"] == _sizes(path)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _age(path: Path) -> int:
    try:
        return (path / "done").stat().st_mtime_ns
    except OSError:
        return 0


def _write(root: Path, kind: str, digest: str, target: Path, write: Callable[[Path], None]):
    tmp = root / f".{kind}-{digest}.{os.getpid()}"
    try:
        tmp.mkdir()
        write(tmp)
        sizes = _sizes(tmp)
        for name in sizes:
            _fsync(tmp / name)
        (tmp / "done").write_text(json.dumps({"sizes": sizes}))
        _fsync(tmp / "done")
        _fsync(tmp)
        tmp.rename(target)
        _fsync(root)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _shared[T](
    d: Path | None,
    kind: str,
    state: object,
    write: Callable[[Path], None],
    read: Callable[[Path], T],
) -> T | None:
    """``read`` of the folded files of ``state``; ``write`` makes them if no worker has yet.

    None (the caller folds in process) when the files cannot be written or read."""
    if d is None:
        return None
    root = d / "folded"
    try:
        digest = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()[:24]
        target = root / f"{kind}-{digest}"
        root.mkdir(parents=True, exist_ok=True)
        with _locked(root / f"{kind}.lock"):
            for dead in root.glob(f".{kind}-*"):  # temps of writers that died holding this lock
                shutil.rmtree(dead, ignore_errors=True)
            if not _complete(target):
                shutil.rmtree(target, ignore_errors=True)
                _write(root, kind, digest, target, write)
            os.utime(target / "done")
            out = read(target)
            for stale in sorted(root.glob(f"{kind}-*"), key=_age)[:-KEEP]:
                shutil.rmtree(stale, ignore_errors=True)
            return out
    except (OSError, ValueError, TypeError, KeyError) as exc:
        _warn_once(kind, exc)
        return None


def _overlay_state(idx: MemIndex) -> dict | None:
    """What determines ``idx.merged()``: the mapped base files and the overlay, in replay order."""
    files = {name: mapped_file(getattr(idx, name)) for name in MemIndex._NP}
    if files["key_hash"] is None:  # not a mapped snapshot (empty arrays are never mapped)
        return None
    ov = idx.overlay
    return {
        "base": {name: _identity(path) for name, path in files.items() if path},
        "rows": [len(idx.l_entity), len(idx.uri), len(idx.redirect_to)],
        "labels": [[int(e), int(k), str(t), str(key)] for e, k, t, key in ov.labels],
        "removed": sorted([int(e), int(k), str(t)] for e, k, t in ov.removed),
        "facts": sorted(
            [int(i), [int(t), bool(dis), int(f)]] for i, (t, dis, f) in ov.facts.items()
        ),
        "uris": sorted([int(i), str(u)] for i, u in ov.uris.items()),
    }


def _csr_state(g: GraphVersion, files: list[str]) -> dict:
    return {
        "base": [_identity(f) for f in files],
        "n": int(g.n),
        "add": sorted([int(u), sorted(int(v) for v in vs)] for u, vs in g.add.items()),
        "deleted": sorted(int(k) for k in g.deleted),
    }


def merged_index(kb: KnowledgeBase, idx: MemIndex) -> MemIndex:
    """``idx.merged()``, mapped from the shared folded files when serving mmap arrays."""
    ov = idx.overlay
    if not (ov.labels or ov.removed or ov.facts or ov.uris):
        return idx
    state = _overlay_state(idx) if kb.mmap else None
    if state is None:
        return idx.merged()
    changed: list[str] = []

    def write(path: Path) -> None:
        folded = idx.merged()
        for name in (*MemIndex._NP, *MemIndex._PA):
            if getattr(folded, name) is not getattr(idx, name):
                changed.append(name)
        folded.save(path, {"fields": changed})

    def read(path: Path) -> MemIndex:
        names = json.loads((path / "fingerprint.json").read_text())["fields"]
        return replace(idx, **MemIndex.load_fields(path, names, mmap=True), overlay=Overlay())

    got = _shared(kb.delta_dir, "index", state, write, read)
    return got if got is not None else idx.merged()


def csr_arrays(kb: KnowledgeBase, g: GraphVersion) -> tuple[np.ndarray, np.ndarray]:
    """``g.csr_arrays()``, mapped from the shared folded files when serving mmap arrays."""
    if not g.add and not g.deleted and len(g.base.indptr) - 1 == g.n:
        return g.csr_arrays()
    files = [mapped_file(g.base.indptr), mapped_file(g.base.indices)]
    if not kb.mmap or None in files:
        return g.csr_arrays()
    state = _csr_state(g, [f for f in files if f])

    def write(path: Path) -> None:
        indptr, indices = g.csr_arrays()
        np.save(path / "indptr.npy", indptr)
        np.save(path / "indices.npy", indices)

    def read(path: Path) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.load(path / "indptr.npy", mmap_mode="r"),
            np.load(path / "indices.npy", mmap_mode="r"),
        )

    got = _shared(kb.delta_dir, "csr", state, write, read)
    return got if got is not None else g.csr_arrays()
