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


def _shared[T](
    kb: KnowledgeBase,
    kind: str,
    state: object,
    write: Callable[[Path], None],
    read: Callable[[Path], T],
) -> T | None:
    """``read`` of the folded files of ``state``; ``write`` makes them if no worker has yet."""
    d = kb.delta_dir
    if d is None:
        return None
    digest = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()[:24]
    root = d / "folded"
    target = root / f"{kind}-{digest}"
    try:
        root.mkdir(parents=True, exist_ok=True)
        with _locked(root / f"{kind}.lock"):
            if not (target / "done").exists():
                tmp = root / f".{kind}-{digest}.{os.getpid()}"
                shutil.rmtree(tmp, ignore_errors=True)
                shutil.rmtree(target, ignore_errors=True)
                tmp.mkdir()
                write(tmp)
                (tmp / "done").write_text(json.dumps(state, sort_keys=True))
                tmp.rename(target)
            os.utime(target / "done")
            out = read(target)
            old = sorted(root.glob(f"{kind}-*"), key=lambda p: (p / "done").stat().st_mtime_ns)
            for stale in old[:-KEEP]:
                shutil.rmtree(stale, ignore_errors=True)
            return out
    except OSError:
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
        "labels": [list(r) for r in ov.labels],
        "removed": sorted(list(r) for r in ov.removed),
        "facts": sorted([k, list(v)] for k, v in ov.facts.items()),
        "uris": sorted([k, v] for k, v in ov.uris.items()),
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

    got = _shared(kb, "index", state, write, read)
    return got if got is not None else idx.merged()


def csr_arrays(kb: KnowledgeBase, g: GraphVersion) -> tuple[np.ndarray, np.ndarray]:
    """``g.csr_arrays()``, mapped from the shared folded files when serving mmap arrays."""
    if not g.add and not g.deleted and len(g.base.indptr) - 1 == g.n:
        return g.csr_arrays()
    files = [mapped_file(g.base.indptr), mapped_file(g.base.indices)]
    if not kb.mmap or not all(files):
        return g.csr_arrays()
    state = {
        "base": [_identity(f) for f in files if f],
        "n": g.n,
        "add": sorted([int(u), [int(v) for v in vs]] for u, vs in g.add.items()),
        "deleted": sorted(int(k) for k in g.deleted),
    }

    def write(path: Path) -> None:
        indptr, indices = g.csr_arrays()
        np.save(path / "indptr.npy", indptr)
        np.save(path / "indices.npy", indices)

    def read(path: Path) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.load(path / "indptr.npy", mmap_mode="r"),
            np.load(path / "indices.npy", mmap_mode="r"),
        )

    got = _shared(kb, "csr", state, write, read)
    return got if got is not None else g.csr_arrays()
