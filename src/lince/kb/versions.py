"""KB versions: applying a delta, the writer lock and the delta log that followers replay.

DuckDB admits one read-write process and no readers beside it, so serving processes cannot
watch the file. The writer instead appends one JSON record per version (the CSR edge changes and
the index overlay arguments) to ``<db>.deltas/`` and then moves HEAD; followers replay records.

Derived artefacts live above the KB, so they come in as callbacks: ``on_patch(kb, patch)``
overlays a record's refreshed rows, ``on_reset(kb)`` drops every loaded copy after a reload.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb

from lince.core.text import sql_list, sql_str, truncate_description
from lince.kb import sql_lookup
from lince.kb.ingest import load_from_raw
from lince.kb.mapping import canonical_sql, removal_sql
from lince.kb.schema import (
    ALT,
    DISAMB,
    KEY_SQL,
    LABEL,
    PARSE_NT,
    PARSE_NT_LANG,
    RDF_TYPE,
    RDFS_LABEL,
    REDIRECT,
    SKOS_ALT,
    Config,
    scalar,
)

if TYPE_CHECKING:
    from lince.kb.store import KnowledgeBase, Refresher

KEEP_RECORDS = 50  # delta records kept for followers; one further behind reloads from DuckDB

PatchHook = Callable[["KnowledgeBase", dict], None]
ResetHook = Callable[["KnowledgeBase"], None]


def ignore_patch(kb: KnowledgeBase, patch: dict) -> None:
    """Default ``on_patch``: a process that loaded no derived artefacts has none to overlay."""


def ignore_reset(kb: KnowledgeBase) -> None:
    """Default ``on_reset``."""


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


@contextlib.contextmanager
def file_lock(d: Path | None):
    """Serialises writers across processes (the DuckDB lock alone only fails the loser)."""
    if d is None:
        yield
        return
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "write.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def apply_delta(
    kb: KnowledgeBase,
    added: Iterable[str | Path],
    removed: Iterable[str | Path],
    note: str,
    batch_id: str | None,
    delete_entities: Iterable[str],
    refresher: Refresher | None,
    on_patch: PatchHook,
) -> dict:
    """``KnowledgeBase.apply_delta``: commit, swap the graph and index, refresh, publish."""
    added, removed = list(added), list(removed)
    entities = sorted(set(delete_entities))
    with kb._write_lock, file_lock(kb.delta_dir):
        c = kb.con
        if batch_id is not None:
            row = c.execute(
                "SELECT version FROM versions WHERE batch_id = ?", [batch_id]
            ).fetchone()
            if row is not None:
                return {"version": row[0], "batch_id": batch_id, "duplicate": True}
        n_before = kb.n_entities()
        had_remove = bool(removed or entities)
        new_version, n_added, rem_pairs, add_pairs = _commit(
            kb, added, removed, entities, note, batch_id
        )
        gone = _gone(c, rem_pairs)
        n_now = kb.n_entities()
        parts = index_parts(kb, n_before, bool(added), had_remove)
        g, idx = kb._state
        new_g = None if g is None else g.apply(add=add_pairs, remove=gone, n=n_now)
        kb._state = (new_g, None if idx is None else idx.with_delta(**parts))
        patch, refresh = _run_refresher(kb, refresher, new_version, n_now)
        publish(kb.delta_dir, new_version, batch_id, n_now, add_pairs, gone, parts, patch)
        if patch:
            on_patch(kb, patch)
        out = {
            "version": new_version,
            "batch_id": batch_id,
            "duplicate": False,
            "added_triples": n_added,
            "removed_edges": len(gone),
            "added_edges": len(add_pairs),
            "delta_ratio": round(kb._graph.delta_ratio(), 6) if kb._graph else 0.0,
        }
        if refresher is not None:
            out["refresh"] = refresh
        return out


def _commit(
    kb: KnowledgeBase,
    added: list[str | Path],
    removed: list[str | Path],
    entities: list[str],
    note: str,
    batch_id: str | None,
) -> tuple[int, int, list[tuple[int, int]], list[tuple[int, int]]]:
    """The DuckDB side of a delta, in one transaction: (version, triples read, removed and added edge pairs)."""
    c = kb.con
    had_remove = bool(removed or entities)
    c.execute("BEGIN TRANSACTION")
    try:
        rem_pairs = remove(c, kb.config, removed, entities) if had_remove else []
        add_pairs: list[tuple[int, int]] = []
        n_added = 0
        if added:
            n_added, add_pairs = _stage_added(c, kb.config, added)
        top = c.execute("SELECT coalesce(max(version), 0) FROM versions").fetchone()
        new_version = (top[0] if top else 0) + 1
        record_touched(c, kb.config, new_version, bool(added), had_remove, bool(entities))
        c.execute(
            "INSERT INTO versions (version, created, added, removed, note, batch_id) "
            "VALUES (?, now(), ?, ?, ?, ?)",
            [new_version, n_added, len(rem_pairs), note, batch_id],
        )
        c.execute("COMMIT")
    except Exception:
        c.execute("ROLLBACK")
        raise
    return new_version, n_added, rem_pairs, add_pairs


def _stage_added(
    c: duckdb.DuckDBPyConnection, config: Config, added: list[str | Path]
) -> tuple[int, list[tuple[int, int]]]:
    c.execute(
        f"CREATE OR REPLACE TEMP TABLE raw AS SELECT DISTINCT * FROM ({parse_delta(config, added, True)})"  # noqa: S608 (constants and sql_str literals)
    )
    n_added = c.execute("SELECT count(*) FROM raw").fetchone()[0]
    load_from_raw(c, config, initial=False)
    add_pairs = [
        tuple(r)
        for r in c.execute(
            f"""SELECT DISTINCT eo.sid, eo.oid FROM raw_ids eo
            WHERE NOT eo.is_lit AND starts_with(eo.p, {sql_str(config.edge_type)})
              AND starts_with(eo.s, {sql_str(config.node_type)})
              AND starts_with(eo.o, {sql_str(config.node_type)})"""  # noqa: S608 (constants and sql_str literals)
        ).fetchall()
    ]
    return n_added, add_pairs


def _gone(c: duckdb.DuckDBPyConnection, rem_pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    # edge pairs that still exist via another predicate must not be tombstoned
    still = set()
    if rem_pairs:
        still = {
            tuple(r)
            for r in c.execute(
                "SELECT DISTINCT src, dst FROM edges WHERE (src, dst) IN (SELECT * FROM rem_pairs)"
            ).fetchall()
        }
    return [p for p in rem_pairs if p not in still]


def _run_refresher(
    kb: KnowledgeBase, refresher: Refresher | None, version: int, n: int
) -> tuple[dict | None, dict]:
    refresh: dict = {}
    patch = None
    if refresher is not None:
        try:
            touched = [
                r[0]
                for r in kb.con.execute(
                    "SELECT entity FROM delta_touched WHERE version = ? AND entity >= 0 ORDER BY 1",
                    [version],
                ).fetchall()
            ]
            patch, refresh = refresher(kb, version, n, touched)
            kb.record_refresh(version, refresh)
        except Exception as exc:
            patch, refresh = None, {"error": f"{type(exc).__name__}: {exc}"}
            if getattr(exc, "needs_full", False):
                refresh["needs_full"] = True
    return patch, refresh


def record_touched(
    c: duckdb.DuckDBPyConnection,
    config: Config,
    version: int,
    had_add: bool,
    had_remove: bool,
    deleted: bool,
) -> None:
    """Entities whose triples this delta added or removed (derived rows to recompute).

    A sentinel row (-1) marks a version as recorded, so an offline refresh can tell a delta
    that touched nothing from one that predates this log."""
    parts = ["SELECT -1"]
    if had_add:
        parts += ["SELECT sid FROM raw_ids", "SELECT oid FROM raw_ids WHERE oid IS NOT NULL"]
    if had_remove:
        parts += ["SELECT sid FROM rm", "SELECT oid FROM rm WHERE oid IS NOT NULL"]
    if deleted:
        parts.append("SELECT id FROM del_ids")
    c.execute(
        "INSERT INTO delta_touched SELECT DISTINCT ?, e FROM ("  # noqa: S608 (constant fragments only)
        + " UNION ".join(parts)
        + ") t(e)",
        [version],
    )
    preds = config.description_predicates
    if not preds:
        return
    q = ", ".join(sql_str(p) for p in preds)
    rank = " ".join(f"WHEN p = {sql_str(p)} THEN {i}" for i, p in enumerate(preds))
    if deleted:
        c.execute(
            "INSERT INTO descriptions SELECT id, ?, CAST(NULL AS VARCHAR) FROM del_ids",
            [version],
        )
    if had_remove:  # a removed description with no replacement leaves a NULL: no description
        c.execute(
            f"INSERT INTO descriptions SELECT DISTINCT sid, ?, CAST(NULL AS VARCHAR) FROM rm WHERE is_lit AND p IN ({q})",  # noqa: S608 (constants and sql_str literals)
            [version],
        )
    if had_add:
        rows = c.execute(
            f"""SELECT sid, o FROM (
                  SELECT sid, o, row_number() OVER (PARTITION BY sid ORDER BY CASE {rank} END,
                                                    length(o) DESC) r
                  FROM raw_ids WHERE is_lit AND p IN ({q}) AND length(trim(o)) > 0) WHERE r = 1"""  # noqa: S608 (constants and sql_str literals)
        ).fetchall()
        if rows:
            c.executemany(
                "INSERT INTO descriptions VALUES (?, ?, ?)",
                [(e, version, truncate_description(o.strip())) for e, o in rows],
            )


def _deleted_entity_rows(c: duckdb.DuckDBPyConnection, entities: Sequence[str]) -> list[str]:
    """Stage ``del_ids`` and return the SELECTs of every triple of those entities, ``rm``-shaped."""
    c.execute(
        "CREATE OR REPLACE TEMP TABLE del_ids AS "
        "SELECT id FROM entities WHERE uri IN (SELECT unnest(?::VARCHAR[]))",
        [list(entities)],
    )
    nul = "NULL::INTEGER"
    return [
        f"""SELECT e.uri, CASE WHEN l.kind = {LABEL} THEN '{RDFS_LABEL}' ELSE '{SKOS_ALT}' END,
               l.label, TRUE, l.entity, {nul}, {nul}
            FROM labels l JOIN entities e ON e.id = l.entity WHERE l.entity IN (SELECT id FROM del_ids)""",  # noqa: S608 (constants and sql_str literals)
        f"""SELECT es.uri, '{REDIRECT}', eo.uri, FALSE, r.src, r.dst, {nul}
            FROM redirects r JOIN entities es ON es.id = r.src JOIN entities eo ON eo.id = r.dst
            WHERE r.src IN (SELECT id FROM del_ids) OR r.dst IN (SELECT id FROM del_ids)""",  # noqa: S608 (constants and sql_str literals)
        f"""SELECT es.uri, '{DISAMB}', eo.uri, FALSE, d.entity, d.target, {nul}
            FROM disamb d JOIN entities es ON es.id = d.entity JOIN entities eo ON eo.id = d.target
            WHERE d.entity IN (SELECT id FROM del_ids) OR d.target IN (SELECT id FROM del_ids)""",  # noqa: S608 (constants and sql_str literals)
        f"""SELECT e.uri, '{RDF_TYPE}', t.type, FALSE, t.entity, {nul}, {nul}
            FROM types t JOIN entities e ON e.id = t.entity WHERE t.entity IN (SELECT id FROM del_ids)""",  # noqa: S608 (constants and sql_str literals)
        """SELECT es.uri, pr.uri, eo.uri, FALSE, ed.src, ed.dst, ed.pred
            FROM edges ed JOIN entities es ON es.id = ed.src JOIN entities eo ON eo.id = ed.dst
            JOIN predicates pr ON pr.id = ed.pred
            WHERE ed.src IN (SELECT id FROM del_ids) OR ed.dst IN (SELECT id FROM del_ids)""",
    ]


def parse_delta(config: Config, files: list[str | Path], added: bool) -> str:
    """A delta file as the (s, p, o, is_lit) the KB stores, through the ingest mapping."""
    m = config.predicates
    if m is None:
        return PARSE_NT.format(src=sql_list(files))
    rel = f"({PARSE_NT_LANG.format(src=sql_list(files))})"
    if added:
        return canonical_sql(m, rel, keep_descriptions=True)
    return removal_sql(m, rel)


def remove(
    c: duckdb.DuckDBPyConnection,
    config: Config,
    files: list[str | Path],
    entities: Sequence[str] = (),
) -> list[tuple[int, int]]:
    """Stage ``rm`` (the triples to delete, with ids) from files and/or entities, then delete."""
    sel = []
    if files:
        sel.append(f"""SELECT r.s, r.p, r.o, r.is_lit, es.id AS sid, eo.id AS oid, pr.id AS pid
        FROM ({parse_delta(config, files, False)}) r
        JOIN entities es ON es.uri = r.s
        LEFT JOIN entities eo ON NOT r.is_lit AND eo.uri = r.o
        LEFT JOIN predicates pr ON pr.uri = r.p""")  # noqa: S608 (constants and sql_str literals)
    if entities:
        sel += _deleted_entity_rows(c, entities)
    c.execute(
        "CREATE OR REPLACE TEMP TABLE rm(s, p, o, is_lit, sid, oid, pid) AS "
        + " UNION ALL ".join(sel)
    )
    if config.alt_labels_from_redirects:
        remove_derived_alt_labels(c)
    c.execute("""CREATE OR REPLACE TEMP TABLE rem_pairs AS
        SELECT DISTINCT e.src, e.dst FROM edges e JOIN rm ON e.src = rm.sid AND e.pred = rm.pid
        AND e.dst = rm.oid""")
    c.execute(
        "DELETE FROM edges WHERE (src, pred, dst) IN (SELECT sid, pid, oid FROM rm WHERE oid IS NOT NULL)"
    )
    for table in ("labels", "label_tokens"):
        for pred, k in ((RDFS_LABEL, LABEL), (SKOS_ALT, ALT)):
            c.execute(
                f"DELETE FROM {table} WHERE (entity, kind, label) IN "  # noqa: S608 (fixed table names and constants)
                f"(SELECT sid, {k}, o FROM rm WHERE is_lit AND p = '{pred}')"
            )
    c.execute(
        f"DELETE FROM redirects WHERE (src, dst) IN (SELECT sid, oid FROM rm WHERE p = '{REDIRECT}')"  # noqa: S608 (constants and sql_str literals)
    )
    c.execute(
        f"DELETE FROM disamb WHERE (entity, target) IN (SELECT sid, oid FROM rm WHERE p = '{DISAMB}')"  # noqa: S608 (constants and sql_str literals)
    )
    c.execute(
        f"DELETE FROM types WHERE (entity, type) IN (SELECT sid, o FROM rm WHERE p = '{RDF_TYPE}')"  # noqa: S608 (constants and sql_str literals)
    )
    return [tuple(r) for r in c.execute("SELECT src, dst FROM rem_pairs").fetchall()]


def remove_derived_alt_labels(c: duckdb.DuckDBPyConnection) -> None:
    """Add to ``rm`` the derived altLabels (``ingest.add_derived_alt_labels``) that lose their
    last redirect or disambiguation page with that label.

    A ``skos:altLabel`` triple of the source equal to a derived one is the same row, so it goes
    too; the DBpedia dumps have none."""
    links = (
        f"(SELECT src, dst, '{REDIRECT}' FROM redirects "  # noqa: S608 (constants)
        f"UNION ALL SELECT entity, target, '{DISAMB}' FROM disamb)"
    )
    gone_link = f"(l.src, l.dst, l.p) IN (SELECT sid, oid, p FROM rm WHERE p IN ('{REDIRECT}', '{DISAMB}') AND oid IS NOT NULL)"  # noqa: S608 (constants)
    gone_name = (
        f"(n.entity, n.label) IN (SELECT sid, o FROM rm WHERE is_lit AND p = '{RDFS_LABEL}')"  # noqa: S608 (constants)
    )
    c.execute(f"""
        INSERT INTO rm
        WITH pairs AS (
          SELECT l.dst AS target, n.label, {gone_link} OR {gone_name} AS lost
          FROM {links} l(src, dst, p) JOIN labels n ON n.entity = l.src AND n.kind = {LABEL}
          WHERE l.dst IN (SELECT l.dst FROM {links} l(src, dst, p) JOIN labels n
                          ON n.entity = l.src AND n.kind = {LABEL} WHERE {gone_link} OR {gone_name})
        ), stale AS (
          SELECT target, label FROM pairs GROUP BY ALL HAVING bool_and(lost)
        )
        SELECT e.uri, '{SKOS_ALT}', x.label, TRUE, x.target, NULL::INTEGER, NULL::INTEGER
        FROM stale x JOIN entities e ON e.id = x.target
    """)  # noqa: S608 (constants)


def index_parts(kb: KnowledgeBase, n_before: int, had_add: bool, had_remove: bool) -> dict:
    """This delta's label rows, touched facts and new URIs: the arguments of ``MemIndex.with_delta``."""
    c = kb.con
    lab_pred = f"p IN ('{RDFS_LABEL}', '{SKOS_ALT}') AND is_lit"
    kind_sql = f"CASE WHEN p = '{RDFS_LABEL}' THEN {LABEL} ELSE {ALT} END"
    fact_pred = f"p IN ('{REDIRECT}', '{DISAMB}', '{RDF_TYPE}')"
    added_rows, removed_rows, touched = [], [], set()
    if had_add:
        added_rows = [
            tuple(r)
            for r in c.execute(
                f"SELECT DISTINCT sid, {kind_sql}, o, {KEY_SQL.format(col='o')} FROM raw_ids WHERE {lab_pred}"  # noqa: S608 (constants and sql_str literals)
            ).fetchall()
        ]
        touched |= {
            r[0]
            for r in c.execute(f"SELECT DISTINCT sid FROM raw_ids WHERE {fact_pred}").fetchall()  # noqa: S608 (constants and sql_str literals)
        }
    if had_remove:
        removed_rows = [
            tuple(r)
            for r in c.execute(
                f"SELECT DISTINCT sid, {kind_sql}, o FROM rm WHERE {lab_pred}"  # noqa: S608 (constants and sql_str literals)
            ).fetchall()
        ]
        touched |= {
            r[0]
            for r in c.execute(f"SELECT DISTINCT sid FROM rm WHERE {fact_pred}").fetchall()  # noqa: S608 (constants only)
        }
    n_now = kb.n_entities()
    new_ids = list(range(n_before, n_now))
    facts = sql_lookup.entity_facts(c, touched | set(new_ids))
    uris = sql_lookup.uris(c, new_ids)
    return {"added": added_rows, "removed": removed_rows, "facts": facts, "uris": uris}


def publish(d: Path | None, version, batch_id, n, add_pairs, gone, parts, artefacts=None) -> None:
    if d is None:
        return
    rec = {
        "version": version,
        "batch_id": batch_id,
        "n": n,
        "add": [list(p) for p in add_pairs],
        "remove": [list(p) for p in gone],
        "index": {
            "added": [list(r) for r in parts["added"]],
            "removed": [list(r) for r in parts["removed"]],
            "facts": {str(k): list(v) for k, v in parts["facts"].items()},
            "uris": {str(k): v for k, v in parts["uris"].items()},
        },
    }
    if artefacts:
        rec["artefacts"] = artefacts
    atomic_write(d / f"v{version:08d}.json", json.dumps(rec, default=int))
    atomic_write(d / "HEAD", str(version))
    for old in sorted(d.glob("v*.json"))[:-KEEP_RECORDS]:
        old.unlink(missing_ok=True)


def head(d: Path | None) -> int:
    try:
        return int((d / "HEAD").read_text()) if d is not None else -1
    except (OSError, ValueError):
        return -1


def refresh(kb: KnowledgeBase, on_patch: PatchHook, on_reset: ResetHook) -> bool:
    """``KnowledgeBase.refresh``: replay the records published since ``kb.version``."""
    d = kb.delta_dir
    if d is None or not kb._released or head(d) <= kb.version:
        return False
    with kb._refresh_lock:
        top = head(d)
        g, idx = kb.graph, kb._index
        while g.version < top:
            v = g.version + 1
            try:
                rec = json.loads((d / f"v{v:08d}.json").read_text())
            except (OSError, ValueError):
                rec = None
            if rec is None or idx is None:
                reload(kb)
                kb._coarse = None
                on_reset(kb)
                kb.coarse_types()
                kb.release_connection()
                return True
            g = g.apply(
                add=[tuple(p) for p in rec["add"]],
                remove=[tuple(p) for p in rec["remove"]],
                n=rec["n"],
            )
            ix = rec["index"]
            idx = idx.with_delta(
                [tuple(r) for r in ix["added"]],
                [tuple(r) for r in ix["removed"]],
                {int(k): (f[0], bool(f[1]), f[2]) for k, f in ix["facts"].items()},
                {int(k): u for k, u in ix["uris"].items()},
            )
            kb._state = (g, idx)
            if rec.get("artefacts"):
                on_patch(kb, rec["artefacts"])
        return True


def reload(kb: KnowledgeBase) -> None:
    had_index = kb._index is not None
    c = kb.con  # reopens read-only, retrying while a writer holds the file
    try:
        g = kb._build_graph(version=scalar(c, "SELECT coalesce(max(version), 0) FROM versions"))
        # refresh calls this under kb._refresh_lock, the only publisher of a follower
        kb._state = (g, kb._open_index(mmap=kb.mmap) if had_index else None)
    finally:
        kb.release_connection()
