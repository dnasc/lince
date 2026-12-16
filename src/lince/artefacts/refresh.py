"""Refresh the derived artefacts of a project after a delta, touching only the rows that changed.

``refresh_rows`` takes the entities a delta touched (``KnowledgeBase.delta_touched``) and brings
each per-entity artefact in line with the KB:

* dense: re-encodes "<label>: <description>" for the touched entities (exact: the same text and
  encoder as a rebuild give the same row).
* coarse types: recomputed from the type facts (set-based, over all types: a class whose
  superclass changed affects its instances); only the rows that differ are published.
* fine types: rows of the touched entities over the vocabulary frozen at build time (the typer
  is trained on it); a rebuild may pick a different vocabulary. An index built by
  ``scripts/build_types.py`` is kept as is (see ``docs/decisions.md``, #144).
* FastRP and GNN z: a new or previously isolated entity gets the L2-normalised mean of its
  neighbours' vectors (inductive, no retraining); an entity left without edges gets a zero row.
  Existing rows are kept: their neighbourhood changed, their vector did not (staleness bound in
  ``docs/decisions.md``).
* PageRank: new and touched nodes get one power-iteration step from their in-neighbours; every
  other node keeps its score. The reverse CSR is only padded (no in-links for new nodes).

The result is a patch (``patches.apply_patch``) that the delta record carries to the workers.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

from lince.artefacts.build import description_rows, fine_type_rows, team_ids, write_team_flags
from lince.artefacts.patches import pack_rows, write_array
from lince.artefacts.types import built_by_script
from lince.graph.signals import graph_fingerprint

if TYPE_CHECKING:
    from lince.kb.store import KnowledgeBase

FULL_THRESHOLD = 0.05  # share of entities touched since the last full build that asks for one
SCRIPT_TYPES_KEPT = (
    "kept: built by scripts/build_types.py from P279 ancestors outside the KB; "
    "rerun it to type entities whose classes changed"
)


@dataclass(frozen=True)
class RefreshTarget:
    """Where a project keeps each per-entity artefact, and the build parameters a refresh reuses.

    ``coarse_types`` is empty when the project has no coarse types to refresh."""

    dense: Path
    kge: Path
    gnn: Path
    graph: Path
    types: Path
    descriptions: Path
    fine_type_hops: int
    coarse_types: Mapping[str, Sequence[str]] = field(default_factory=dict)
    team: Path | None = None


class RefreshedProject(Protocol):
    def refresh_target(self) -> RefreshTarget: ...

    def refresh_version(self) -> int: ...

    def full_version(self) -> int: ...

    def record_refresh(
        self,
        kb: KnowledgeBase,
        version: int,
        mode: str,
        threshold: float,
        frac: float | None = None,
    ) -> dict: ...

    def record_refused(self, reason: str) -> None: ...


class RefreshRefusedError(ValueError):
    """An online refresh that only ``lince refresh --full`` can do; the delta stays committed."""

    needs_full = True


def has_touched_log(kb, last: int, head: int) -> bool:
    count = kb.con.execute(
        "SELECT count(DISTINCT version) FROM delta_touched WHERE version > ? AND version <= ?",
        [last, head],
    ).fetchall()[0][0]
    return count == max(0, head - last)


def touched_since(kb, last: int, head: int) -> list[int]:
    return [
        row[0]
        for row in kb.con.execute(
            "SELECT DISTINCT entity FROM delta_touched "
            "WHERE version > ? AND version <= ? AND entity >= 0 ORDER BY 1",
            [last, head],
        ).fetchall()
    ]


def neighbours(kb, ids: list[int]) -> dict[int, set[int]]:
    """Undirected neighbours (graph edges, either direction) of ``ids``, from the ``edges`` table."""
    if not ids:
        return {}
    cur = kb.con.cursor()
    cur.execute("CREATE OR REPLACE TEMP TABLE _t AS SELECT unnest(?::INTEGER[]) AS id", [ids])
    out: dict[int, set[int]] = {}
    for s, d in cur.execute(
        "SELECT DISTINCT src, dst FROM edges WHERE src IN (SELECT id FROM _t) OR dst IN (SELECT id FROM _t)"
    ).fetchall():
        if s != d:
            out.setdefault(s, set()).add(d)
            out.setdefault(d, set()).add(s)
    return out


def _refresh_neighbour_vectors(d: Path, kb, touched: list[int], n: int, nbrs) -> tuple[dict, dict]:
    """New / isolated rows of a vector artefact from the neighbours' vectors (see module doc)."""
    vec, has = np.load(d / "vectors.npy", mmap_mode="r"), np.load(d / "has.npy", mmap_mode="r")
    old = len(vec)
    todo = [i for i in touched if i >= old or not has[i]]
    isolated = [i for i in touched if not nbrs.get(i)]
    gone = set(isolated)
    new: dict[int, np.ndarray] = {}
    pending = [i for i in todo if nbrs.get(i)]
    for _ in range(3):  # new entities linked only to other new entities settle in later rounds
        done = []
        for i in pending:
            rows = [
                new[j] if j in new else vec[j] if j < old and has[j] and j not in gone else None
                for j in nbrs[i]
            ]
            rows = [r.astype(np.float32) for r in rows if r is not None]
            if rows:
                m = np.mean(rows, axis=0)
                norm = np.linalg.norm(m)
                if norm > 0:
                    new[i] = (m / norm).astype(vec.dtype)
                    done.append(i)
        pending = [i for i in pending if i not in done]
        if not done:
            break
    ids = sorted(set(new) | set(isolated) | set(todo))
    rows = np.zeros((len(ids), vec.shape[1]), dtype=vec.dtype)
    flags = np.zeros(len(ids), dtype=bool)
    for k, i in enumerate(ids):
        if i in new and i not in isolated:
            rows[k], flags[k] = new[i], True
    write_array(d / "vectors.npy", np.asarray(ids, dtype=np.int64), rows, n + 1)
    write_array(d / "has.npy", np.asarray(ids, dtype=np.int64), flags, n + 1)
    card = json.loads((d / "card.json").read_text())
    card.update(rows=n + 1, with_edges=int(np.load(d / "has.npy").sum()))
    (d / "card.json").write_text(json.dumps(card, indent=1))
    return pack_rows(np.asarray(ids, dtype=np.int64), rows, flags), {
        "rows": len(ids),
        "from_neighbours": len(new),
    }


def _refresh_dense(target: RefreshTarget, kb, touched: list[int], n: int) -> tuple[dict, dict]:
    from lince.index.dense import encoder

    d = target.dense
    card = json.loads((d / "card.json").read_text())
    desc = target.descriptions
    tbl = description_rows(kb, desc if desc.exists() else None, "uri", touched)
    ids = np.asarray(touched, dtype=np.int64)
    vec = np.zeros((len(ids), card["dim"]), dtype=np.float16)
    has = np.zeros(len(ids), dtype=bool)
    if tbl.num_rows:
        pos = {int(i): k for k, i in enumerate(ids)}
        at = [pos[int(i)] for i in tbl["id"].to_numpy()]
        vec[at] = (
            encoder(card["model"], card.get("max_seq", 128))
            .encode(tbl["text"].to_pylist())
            .astype(np.float16)
        )
        has[at] = True
    write_array(d / "vectors.npy", ids, vec, n + 1)
    write_array(d / "has.npy", ids, has, n + 1)
    card.update(rows=n + 1, with_description=int(np.load(d / "has.npy").sum()))
    (d / "card.json").write_text(json.dumps(card, indent=1))
    return pack_rows(ids, vec, has), {"rows": len(ids), "encoded": int(tbl.num_rows)}


def _refresh_pagerank(g: Path, kb, touched: list[int], n: int) -> tuple[dict, dict]:
    pr = np.load(g / "pagerank.npy")
    card = json.loads((g / "card.json").read_text())
    damping = card["pagerank"]["damping"]
    cur = kb.con.cursor()
    cur.execute("CREATE OR REPLACE TEMP TABLE _t AS SELECT unnest(?::INTEGER[]) AS id", [touched])
    inl: dict[int, list[int]] = {}
    for s, t in cur.execute(
        "SELECT DISTINCT src, dst FROM edges WHERE dst IN (SELECT id FROM _t)"
    ).fetchall():
        inl.setdefault(t, []).append(s)
    srcs = sorted({s for v in inl.values() for s in v})
    cur.execute("CREATE OR REPLACE TEMP TABLE _s AS SELECT unnest(?::INTEGER[]) AS id", [srcs])
    outdeg = dict(
        cur.execute(
            "SELECT src, count(DISTINCT dst) FROM edges WHERE src IN (SELECT id FROM _s) GROUP BY src"
        ).fetchall()
    )
    new: dict[int, float] = {}
    base = (1.0 - damping) / max(n, 1)
    for _ in range(2):  # a second pass lets new nodes see each other's first estimate
        step = {}
        for v in touched:
            s = 0.0
            for u in inl.get(v, ()):
                pu = new[u] if u in new else (float(pr[u]) if u < len(pr) else 0.0)
                s += pu / max(outdeg.get(u, 1), 1)
            step[v] = base + damping * s
        new = step
    ids = np.asarray([v for v in touched if v < n], dtype=np.int64)
    vals = np.asarray([new[int(v)] for v in ids], dtype=pr.dtype)
    write_array(g / "pagerank.npy", ids, vals, n)
    ip = np.load(g / "rev_indptr.npy")
    if len(ip) - 1 < n:
        grown = np.r_[ip, np.full(n - (len(ip) - 1), ip[-1], ip.dtype)]
        tmp = g / "rev_indptr.npy.tmp"
        with open(tmp, "wb") as f:
            np.save(f, grown)
        tmp.replace(g / "rev_indptr.npy")
    card["pagerank"]["n"] = n
    card["kb_fingerprint"] = graph_fingerprint(kb.fingerprint())
    (g / "card.json").write_text(json.dumps(card, indent=1))
    return {"ids": ids.tolist(), "values": [float(x) for x in vals]}, {"rows": len(ids)}


def _splice_csr(indptr, indices, rows: dict[int, list[int]], n: int):
    """CSR over ids 0..n with the rows in ``rows`` replaced (rows past the old end are appended)."""
    cnt = np.zeros(n + 1, dtype=np.int64)
    old_cnt = np.diff(indptr)
    cnt[: len(old_cnt)] = old_cnt
    for e, r in rows.items():
        cnt[e] = len(r)
    new_ptr = np.zeros(n + 2, dtype=np.int64)
    np.cumsum(cnt, out=new_ptr[1:])
    out = np.zeros(int(new_ptr[-1]), dtype=indices.dtype)
    owner = np.repeat(np.arange(len(old_cnt)), old_cnt)
    keep = ~np.isin(owner, np.fromiter(rows, dtype=np.int64, count=len(rows)))
    pos = np.arange(len(indices))
    out[new_ptr[owner[keep]] + (pos[keep] - indptr[owner[keep]])] = indices[keep]
    for e, r in rows.items():
        out[new_ptr[e] : new_ptr[e + 1]] = r
    return new_ptr, out


def script_types_kept(t: Path, kb) -> dict:
    """What a refresh reports for a ``scripts/build_types.py`` index it keeps: ``stale`` counts the
    entities touched since the KB version the index was built for."""
    card = json.loads((t / "card.json").read_text())
    since = (card.get("kb") or {}).get("fingerprint", {}).get("version", 0)
    stale = kb.con.execute(
        "SELECT count(DISTINCT entity) FROM delta_touched WHERE version > ? AND entity >= 0",
        [since],
    ).fetchone()[0]
    return {"rows": 0, "stale": int(stale), "status": SCRIPT_TYPES_KEPT}


def _changed_rows(
    indptr: np.ndarray, indices: np.ndarray, new_ptr: np.ndarray, new_idx: np.ndarray
) -> dict[int, list[int]]:
    """The rows of CSR (``new_ptr``, ``new_idx``) that differ from (``indptr``, ``indices``)."""
    rows = len(new_ptr) - 1
    old_len = np.zeros(rows, dtype=np.int64)
    k = min(rows, len(indptr) - 1)
    old_len[:k] = np.diff(indptr)[:k]
    new_len = np.diff(new_ptr)
    differ = old_len != new_len
    same = np.flatnonzero(~differ & (new_len > 0))
    lens = new_len[same]
    total = int(lens.sum())
    if total:
        offset = np.arange(total) - np.repeat(np.cumsum(lens) - lens, lens)
        a = new_idx[np.repeat(new_ptr[same], lens) + offset]
        b = indices[np.repeat(indptr[same], lens) + offset]
        owner = np.repeat(np.arange(len(same)), lens)
        differ[same[np.unique(owner[a != b])]] = True
    return {int(e): new_idx[new_ptr[e] : new_ptr[e + 1]].tolist() for e in np.flatnonzero(differ)}


def _refresh_fine_types(t: Path, hops: int, kb, touched: list[int], n: int) -> tuple[dict, dict]:
    vocab = json.loads((t / "vocab.json").read_text())
    indptr, indices = np.load(t / "indptr.npy"), np.load(t / "indices.npy")
    fresh = fine_type_rows(kb, vocab, hops, touched, n)
    if fresh.csr is not None:
        changed = _changed_rows(indptr, indices, *fresh.csr)
    else:
        changed = {}
        for e in set(touched) | set(fresh.rows):
            old = indices[indptr[e] : indptr[e + 1]].tolist() if e + 1 < len(indptr) else []
            if fresh.rows.get(e, []) != old:
                changed[e] = fresh.rows.get(e, [])
    new_ptr, new_idx = _splice_csr(indptr, indices, changed, n)
    for name, arr in (("indptr.npy", new_ptr), ("indices.npy", new_idx)):
        tmp = t / (name + ".tmp")
        with open(tmp, "wb") as f:
            np.save(f, arr)
        tmp.replace(t / name)
    card = json.loads((t / "card.json").read_text())
    card.update(entities=n + 1, entities_with_types=int((np.diff(new_ptr) > 0).sum()))
    (t / "card.json").write_text(json.dumps(card, indent=1))
    ids = sorted(changed)
    return {"ids": ids, "rows": [changed[i] for i in ids]}, {"rows": len(ids)}


def _refresh_coarse(classes: Mapping[str, Sequence[str]], kb) -> tuple[dict, dict]:
    from lince.artefacts.build import build_coarse_types

    old = np.array(kb.coarse_types())
    counts = build_coarse_types(kb, classes)
    new = np.array(kb.coarse_types())
    m = max(len(old), len(new))
    old = np.r_[old, np.zeros(m - len(old), old.dtype)]
    new = np.r_[new, np.zeros(m - len(new), new.dtype)]
    ids = np.flatnonzero(old != new)
    return {"ids": ids.tolist(), "codes": new[ids].tolist()}, {"rows": len(ids), "counts": counts}


def stale_fraction(kb, full_version: int, n: int) -> float:
    """Share of entities touched by a delta since the last full build (rows refreshed by approximation)."""
    k = kb.con.execute(
        "SELECT count(DISTINCT entity) FROM delta_touched WHERE version > ? AND entity >= 0",
        [full_version],
    ).fetchone()[0]
    return k / max(n, 1)


def full_reason(kb, last: int, head: int, frac: float, threshold: float) -> str:
    """Why rows touched between ``last`` and ``head`` cannot be refreshed incrementally ('' if they can).

    ``frac`` is ``stale_fraction`` at ``head``."""
    if last > head:
        # a KB restored from an older copy: no log covers the way back
        return f"the artefacts describe version {last}, newer than the KB ({head})"
    if not has_touched_log(kb, last, head):
        return "delta predates the touched log"
    if frac > threshold:
        return f"{frac:.1%} of entities touched"
    return ""


def _refresh_team(out: Path, kb, desc: Path, touched: list[int], n: int) -> tuple[dict, dict]:
    old = np.load(out / "flags.npy", mmap_mode="r")
    flags = np.zeros(max(n + 1, len(old)), dtype=np.uint8)
    flags[: len(old)] = old
    flags[touched] = np.isin(touched, team_ids(kb, desc if desc.exists() else None, ids=touched))
    card = json.loads((out / "card.json").read_text())
    card["kb"] = {"path": kb.path, "fingerprint": kb.fingerprint()}
    stored = write_team_flags(out, flags, card)
    patch = {"ids": [int(i) for i in touched], "flags": [int(flags[i]) for i in touched]}
    return patch, {"rows": len(touched), "teams": stored["teams"]}


def refresh_rows(
    target: RefreshTarget, kb, version: int, n: int, touched: list[int]
) -> tuple[dict, dict]:
    """Refresh the artefacts of ``target`` for ``touched`` entities; returns (patch, info).

    The files are updated on disk first (in place when the row count does not change, by atomic
    rename when it grows) and the manifest records the version they now describe."""
    patch: dict = {"n": n, "kb_version": version}
    info: dict = {}
    touched = sorted(touched)
    nbrs = neighbours(kb, touched)
    if touched and (target.dense / "vectors.npy").exists():
        p, info["dense"] = _refresh_dense(target, kb, touched, n)
        patch.setdefault("rows", {})[str(target.dense)] = p
    for name, d in (("kge", target.kge), ("gnn", target.gnn)):
        if touched and (d / "vectors.npy").exists():
            p, info[name] = _refresh_neighbour_vectors(d, kb, touched, n, nbrs)
            patch.setdefault("rows", {})[str(d)] = p
    if touched and (target.graph / "pagerank.npy").exists():
        p, info["pagerank"] = _refresh_pagerank(target.graph, kb, touched, n)
        patch.setdefault("pagerank", {})[str(target.graph)] = p
    if touched and target.team is not None:
        p, info["team"] = _refresh_team(target.team, kb, target.descriptions, touched, n)
        patch["team"] = {str(target.team): p}
    if target.coarse_types:
        patch["coarse"], info["coarse_types"] = _refresh_coarse(target.coarse_types, kb)
    if touched and (target.types / "vocab.json").exists() and built_by_script(target.types):
        info["fine_types"] = script_types_kept(target.types, kb)
    elif touched and (target.types / "vocab.json").exists():
        p, info["fine_types"] = _refresh_fine_types(
            target.types, target.fine_type_hops, kb, touched, n
        )
        patch.setdefault("types", {})[str(target.types)] = p
    return patch, info


class Refresher:
    """``KnowledgeBase.apply_delta(refresher=...)`` hook: refresh a project's artefacts per delta.

    ``open_project`` reopens the project at every delta, so each one sees the manifest the
    previous one wrote."""

    def __init__(
        self, open_project: Callable[[], RefreshedProject], threshold: float = FULL_THRESHOLD
    ):
        self.open_project, self.threshold = open_project, threshold

    def __call__(self, kb, version: int, n: int, touched: list[int]) -> tuple[dict, dict]:
        project = self.open_project()
        last = project.refresh_version()
        # Past the threshold offline picks a full rebuild; online, that or a large catch-up would run
        # for minutes under the write lock and time out the request, so it is left to the CLI.
        frac = stale_fraction(kb, project.full_version(), n)
        reason = full_reason(kb, last, version, frac, self.threshold)
        if reason:
            project.record_refused(reason)
            raise RefreshRefusedError(f"{reason}; run lince refresh --full")
        if last < version - 1:
            touched = touched_since(kb, last, version)
        patch, info = refresh_rows(project.refresh_target(), kb, version, n, touched)
        meta = project.record_refresh(kb, version, "incremental", self.threshold, frac)
        return patch, {"mode": "incremental", "touched": len(touched), "artefacts": info, **meta}
