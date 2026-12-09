"""Knowledge base: DuckDB tables (source of truth) + a versioned CSR graph.

DuckDB holds the dictionary, labels, redirects, disambiguation pages, types,
edges and the version log. The CSR (``graph.GraphVersion``) is derived from
the ``edges`` table and kept current with deltas between compactions.

Replaces AGDISTIS's single Lucene index, where every BFS step, redirect check
and type check was a separate index query.
"""

from __future__ import annotations

import contextlib
import fcntl
import functools
import json
import os
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import scipy.sparse as sp

from .graph import GraphVersion
from .memindex import MemIndex
from .text import domain_whitelist, sql_key, sql_list, sql_str, sql_tokens

RDFS_LABEL = "http://www.w3.org/2000/01/rdf-schema#label"
SKOS_ALT = "http://www.w3.org/2004/02/skos/core#altLabel"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
REDIRECT = "http://dbpedia.org/ontology/wikiPageRedirects"
DISAMB = "http://dbpedia.org/ontology/wikiPageDisambiguates"

LABEL, ALT = 0, 1
TYPE_NONE, TYPE_WHITE, TYPE_OTHER = 0, 1, 2

# N-Triples line -> (s, p, o, is_literal). Literal escapes are JSON-compatible,
# so json_extract_string decodes them in bulk (\uXXXX, \", \\, \n, \t).
_PARSE_NT = r"""
WITH lines AS (
  SELECT line FROM read_csv({src}, columns={{'line': 'VARCHAR'}}, delim=chr(1)||chr(2)||chr(3)||chr(4),
                             header=false, quote='', escape='', auto_detect=false, max_line_size=16000000)
  WHERE line LIKE '<%'
), parts AS (
  SELECT regexp_extract(line, '^<([^>]*)>\s+<([^>]*)>\s+(.*?)\s*\.\s*$', ['s', 'p', 'o']) AS t
  FROM lines
)
SELECT t.s AS s, t.p AS p,
       CASE WHEN t.o LIKE '<%' THEN substr(t.o, 2, length(t.o) - 2)
            ELSE json_extract_string(regexp_extract(t.o, '^(".*")', 1), '$') END AS o,
       NOT (t.o LIKE '<%') AS is_lit
FROM parts WHERE t.s <> ''
"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS entities (id INTEGER PRIMARY KEY, uri VARCHAR UNIQUE);
CREATE TABLE IF NOT EXISTS labels (entity INTEGER, kind TINYINT, label VARCHAR, ntok INTEGER, key VARCHAR);
CREATE TABLE IF NOT EXISTS label_tokens (entity INTEGER, kind TINYINT, label VARCHAR, token VARCHAR);
CREATE TABLE IF NOT EXISTS redirects (src INTEGER, dst INTEGER);
CREATE TABLE IF NOT EXISTS disamb (entity INTEGER, target INTEGER);
CREATE TABLE IF NOT EXISTS types (entity INTEGER, type VARCHAR);
CREATE TABLE IF NOT EXISTS predicates (id INTEGER PRIMARY KEY, uri VARCHAR UNIQUE);
CREATE TABLE IF NOT EXISTS edges (src INTEGER, pred INTEGER, dst INTEGER);
CREATE TABLE IF NOT EXISTS pem (key VARCHAR, entity INTEGER, count DOUBLE, p DOUBLE);
CREATE TABLE IF NOT EXISTS versions (
  version INTEGER, created TIMESTAMP, added BIGINT, removed BIGINT, note VARCHAR, batch_id VARCHAR,
  refreshed VARCHAR);
CREATE TABLE IF NOT EXISTS delta_touched (version INTEGER, entity INTEGER);
CREATE TABLE IF NOT EXISTS descriptions (entity INTEGER, version INTEGER, text VARCHAR);
"""
# Files created before the batch_id column existed: added on the first read-write open.
KEEP_RECORDS = 50  # delta records kept for followers; one further behind reloads from DuckDB
MIGRATIONS = (
    "ALTER TABLE versions ADD COLUMN IF NOT EXISTS batch_id VARCHAR",
    "ALTER TABLE versions ADD COLUMN IF NOT EXISTS refreshed VARCHAR",
)

# Lucene LiteralAnalyzer equivalent inside DuckDB: letters only, lower-cased, accents stripped.
_TOKENS_SQL = r"regexp_split_to_array(strip_accents(lower({col})), '[^\p{{L}}]+')"
# Exact-match key: accents stripped, lower-cased, only letters and digits (see text.label_key).
_KEY_SQL = r"regexp_replace(lower(strip_accents({col})), '[^\p{{L}}\p{{N}}]+', '', 'g')"


Refresher = Callable[["KnowledgeBase", int, int, list[int]], tuple[dict | None, dict]]


@dataclass(frozen=True)
class Config:
    node_type: str = "http://dbpedia.org/resource/"
    edge_type: str = "http://dbpedia.org/ontology/"
    description_predicates: tuple[str, ...] = ()  # literals kept per version for dense refresh


def _connect(path: str, read_only: bool, lock_timeout: float = 0.0) -> duckdb.DuckDBPyConnection:
    """DuckDB allows one read-write process or many read-only ones; retry while another holds it."""
    deadline = time.monotonic() + lock_timeout
    while True:
        try:
            return duckdb.connect(path, read_only=read_only)
        except duckdb.IOException as exc:
            if "lock" not in str(exc).lower() or time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def _scalar(con, sql: str):
    return con.execute(sql).fetchone()[0]


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


class KnowledgeBase:
    def __init__(
        self,
        path: str | Path,
        config: Config = Config(),
        read_only: bool = False,
        lock_timeout: float = 0.0,
    ):
        self.path = str(path)
        self.config = config
        self._con: duckdb.DuckDBPyConnection | None = _connect(self.path, read_only, lock_timeout)
        if not read_only:
            self._con.execute(SCHEMA)
            for stmt in MIGRATIONS:
                self._con.execute(stmt)
        self._write_lock = threading.Lock()
        self._refresh_lock = threading.Lock()
        self._graph: GraphVersion | None = None
        self.mmap = False  # set by load_index(mmap=...); also used for the CSR cache
        self._index: MemIndex | None = None
        self._released = False

    @property
    def con(self) -> duckdb.DuckDBPyConnection:
        if self._con is None:
            if not self._released:
                raise RuntimeError("the KB is closed")
            self._con = _connect(self.path, True, 30.0)  # lazy: blocks writers while open
        return self._con

    @property
    def delta_dir(self) -> Path | None:
        """Where applied deltas are published for other processes (``<db>.deltas/``)."""
        return None if self.path == ":memory:" else Path(self.path + ".deltas")

    def load_index(self, cache: str | Path | None = "auto", mmap: bool = False) -> MemIndex:
        """In-memory serving index (labels, facts, URIs); lookups then skip SQL.

        ``cache="auto"`` memory-maps ``<db>.index/`` when its fingerprint matches the KB
        and writes it otherwise. Only snapshots are cached; deltas live in the overlay.
        """
        self.mmap = mmap
        path = None if cache is None else Path(self.path + ".index" if cache == "auto" else cache)
        fp = self.fingerprint()
        idx = MemIndex.load(path, fp, mmap=mmap) if path is not None else None
        if idx is None:
            idx = MemIndex.build(self.con, self.n_entities())
            if path is not None:
                with contextlib.suppress(OSError):  # read-only location: serve without a cache
                    idx.save(path, fp)
        self._index = idx
        return idx

    def fingerprint(self) -> dict:
        """Content fingerprint for derived caches (version alone survives compaction)."""
        cur = self.con.cursor()
        q = functools.partial(_scalar, cur)
        return {
            "version": q("SELECT coalesce(max(version), 0) FROM versions"),
            "entities": self.n_entities(),
            "labels": q("SELECT count(*) FROM labels"),
            "edges": q("SELECT count(*) FROM edges"),
            "types": q("SELECT count(*) FROM types"),
            "redirects": q("SELECT count(*) FROM redirects"),
            "label_chars": q("SELECT coalesce(sum(length(label)), 0) FROM labels"),
            "pem": q("SELECT count(*) FROM pem")
            if q("SELECT count(*) FROM duckdb_tables() WHERE table_name = 'pem'")
            else 0,
        }

    @property
    def index(self) -> MemIndex | None:
        return self._index

    def ingest(self, files: Sequence[str | Path], note: str = "initial load") -> dict:
        """Bulk-load N-Triples files (gzip ok) into an empty KB and build the CSR."""
        return self.ingest_query(_PARSE_NT.format(src=sql_list(files)), note)

    def ingest_query(self, select_sql: str, note: str = "initial load") -> dict:
        """Bulk-load from any SQL returning (s, p, o, is_lit): the adapter seam.

        N-Triples, Wikidata5M TSV, or Parquet written by an external (e.g. Rust)
        parser all reduce to this one relation.
        """
        t0 = time.time()
        c = self.con
        c.execute(f"CREATE OR REPLACE TEMP TABLE raw AS SELECT DISTINCT * FROM ({select_sql})")  # noqa: S608 (the project's own ingest SQL)
        n_raw = c.execute("SELECT count(*) FROM raw").fetchone()[0]
        self._load_from_raw(initial=True)
        c.execute(
            "INSERT INTO versions (version, created, added, removed, note) VALUES (0, now(), ?, 0, ?)",
            [n_raw, note],
        )
        self._graph = self._build_graph(version=0)
        stats = self.stats()
        stats["seconds"] = round(time.time() - t0, 2)
        stats["triples_read"] = n_raw
        return stats

    def _load_from_raw(self, initial: bool) -> None:
        """Insert rows of temp table ``raw`` into the KB tables (dictionary is append-only)."""
        c, nt, et = self.con, sql_str(self.config.node_type), sql_str(self.config.edge_type)
        c.execute("""
            INSERT INTO entities
            SELECT (SELECT coalesce(max(id), -1) FROM entities) + row_number() OVER (ORDER BY uri), uri
            FROM (SELECT s AS uri FROM raw UNION SELECT o FROM raw WHERE NOT is_lit) u
            WHERE uri NOT IN (SELECT uri FROM entities)
        """)
        c.execute("""
            INSERT INTO predicates
            SELECT (SELECT coalesce(max(id), -1) FROM predicates) + row_number() OVER (ORDER BY p), p
            FROM (SELECT DISTINCT p FROM raw WHERE NOT is_lit) u
            WHERE p NOT IN (SELECT uri FROM predicates)
        """)
        c.execute("""
            CREATE OR REPLACE TEMP TABLE raw_ids AS
            SELECT r.*, es.id AS sid, eo.id AS oid, pr.id AS pid
            FROM raw r JOIN entities es ON es.uri = r.s
            LEFT JOIN entities eo ON NOT r.is_lit AND eo.uri = r.o
            LEFT JOIN predicates pr ON pr.uri = r.p
        """)
        derived = {
            "labels": f"""SELECT DISTINCT sid AS entity,
                       CASE WHEN p = '{RDFS_LABEL}' THEN {LABEL} ELSE {ALT} END AS kind, o AS label,
                       len(list_filter({_TOKENS_SQL.format(col="o")}, lambda t: t <> '')) AS ntok,
                       {_KEY_SQL.format(col="o")} AS key
                FROM raw_ids WHERE is_lit AND p IN ('{RDFS_LABEL}', '{SKOS_ALT}')""",  # noqa: S608 (constants and sql_str literals)
            "label_tokens": f"""SELECT DISTINCT entity, kind, label, tok AS token FROM (
                  SELECT sid AS entity, CASE WHEN p = '{RDFS_LABEL}' THEN {LABEL} ELSE {ALT} END AS kind,
                         o AS label, unnest({_TOKENS_SQL.format(col="o")}) AS tok
                  FROM raw_ids WHERE is_lit AND p IN ('{RDFS_LABEL}', '{SKOS_ALT}')
                ) WHERE tok <> ''""",  # noqa: S608 (constants and sql_str literals)
            "redirects": f"SELECT DISTINCT sid AS src, oid AS dst FROM raw_ids WHERE p = '{REDIRECT}' AND oid IS NOT NULL",  # noqa: S608 (constants and sql_str literals)
            "disamb": f"SELECT DISTINCT sid AS entity, oid AS target FROM raw_ids WHERE p = '{DISAMB}' AND oid IS NOT NULL",  # noqa: S608 (constants and sql_str literals)
            "types": f"SELECT DISTINCT sid AS entity, o AS type FROM raw_ids WHERE p = '{RDF_TYPE}' AND NOT is_lit",  # noqa: S608 (constants and sql_str literals)
            "edges": f"""SELECT DISTINCT sid AS src, pid AS pred, oid AS dst FROM raw_ids
                WHERE NOT is_lit AND starts_with(p, {et}) AND starts_with(s, {nt})
                  AND starts_with(o, {nt})""",  # noqa: S608 (constants and sql_str literals)
        }
        cols = {
            "labels": "entity, kind, label",
            "label_tokens": "entity, kind, label, token",
            "redirects": "src, dst",
            "disamb": "entity, target",
            "types": "entity, type",
            "edges": "src, pred, dst",
        }
        for table, sql in derived.items():
            if initial:
                c.execute(f"INSERT INTO {table} {sql}")
            else:  # deltas: skip rows that already exist (keeps tables duplicate-free)
                c.execute(
                    f"INSERT INTO {table} SELECT n.* FROM ({sql}) n ANTI JOIN {table} USING ({cols[table]})"  # noqa: S608 (fixed table names; derived SQL from constants)
                )
        if initial:
            self._cluster_and_index()

    def _cluster_and_index(self) -> None:
        """Sort lookup tables by their key (zone maps) and add ART indexes for point lookups."""
        c = self.con
        for table, key in (
            ("labels", "key"),
            ("label_tokens", "token"),
            ("types", "entity"),
            ("redirects", "src"),
            ("disamb", "entity"),
        ):
            c.execute(
                f"CREATE OR REPLACE TEMP TABLE _sorted AS SELECT * FROM {table} ORDER BY {key}"  # noqa: S608 (table names from a fixed list)
            )
            c.execute(f"DELETE FROM {table}")  # noqa: S608 (table names from a fixed list)
            c.execute(f"INSERT INTO {table} SELECT * FROM _sorted")  # noqa: S608 (table names from a fixed list)
            c.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_{key} ON {table}({key})")
        c.execute("DROP TABLE IF EXISTS _sorted")
        # token document frequency, to drive lookups by the rarest token (Lucene's trick).
        # Deltas leave it approximate; it only picks which posting list to read.
        c.execute("""CREATE OR REPLACE TABLE token_df AS
                     SELECT token, count(*) AS df FROM label_tokens GROUP BY token ORDER BY token""")
        c.execute("CREATE INDEX IF NOT EXISTS idx_token_df ON token_df(token)")

    def _build_graph(self, version: int, use_cache: bool = True) -> GraphVersion:
        """CSR from the edges table; memory-maps ``<db>.csr/`` when its fingerprint matches."""
        n = self.n_entities()
        path = Path(self.path + ".csr")
        fp = self.fingerprint() if use_cache and self.path != ":memory:" else None
        if (
            fp is not None
            and (path / "fingerprint.json").exists()
            and json.loads((path / "fingerprint.json").read_text()) == fp
        ):
            mode = "r" if self.mmap else None
            indptr = np.load(path / "indptr.npy", mmap_mode=mode)
            indices = np.load(path / "indices.npy", mmap_mode=mode)
            data = np.ones(len(indices), dtype=np.float32)
            base = sp.csr_matrix((data, indices, indptr), shape=(n, n))
            return GraphVersion(base, n, version)
        src, dst = (
            self.con.cursor().execute("SELECT DISTINCT src, dst FROM edges").fetchnumpy().values()
        )
        g = GraphVersion.from_edges(src.astype(np.int32), dst.astype(np.int32), n, version)
        if fp is not None:
            try:
                path.mkdir(parents=True, exist_ok=True)
                np.save(path / "indptr.npy", g.base.indptr)
                np.save(path / "indices.npy", g.base.indices)
                (path / "fingerprint.json").write_text(json.dumps(fp))
            except OSError:
                pass
        return g

    @property
    def graph(self) -> GraphVersion:
        if self._graph is None:
            v = self.con.execute("SELECT coalesce(max(version), 0) FROM versions").fetchone()[0]
            self._graph = self._build_graph(version=v)
        return self._graph

    @property
    def version(self) -> int:
        return self.graph.version

    def apply_delta(  # noqa: PLR0915
        self,
        added: Iterable[str | Path] = (),
        removed: Iterable[str | Path] = (),
        note: str = "",
        batch_id: str | None = None,
        delete_entities: Iterable[str] = (),
        refresher: Refresher | None = None,
    ) -> dict:
        """Apply N-Triples files of added/removed triples as one new KB version.

        Removals (``removed`` files, then every triple whose subject or object is in
        ``delete_entities``) apply before additions. DuckDB tables change inside one
        transaction; the CSR gets a new delta version (base untouched). Readers holding the
        old ``GraphVersion`` are unaffected; the new one is published by a single reference
        swap. A ``batch_id`` already in the version log is not applied again: the result is
        the original version with ``duplicate: true``.

        The delta is also written to ``<db>.deltas/`` so that processes serving this KB can
        replay it (:meth:`follow`, :meth:`refresh`). ``refresher(kb, version, n, touched)`` runs
        after the commit and before the record is published; it returns ``(patch, info)``, the
        refreshed rows of the derived artefacts (published inside the same record, so a worker
        adopts both at once) and a summary kept in the version log. A refresher that raises does
        not undo the delta: the record goes out without a patch and the error is returned.
        """
        added, removed = list(added), list(removed)
        entities = sorted(set(delete_entities))
        with self._write_lock, self._file_lock():
            c = self.con
            if batch_id is not None:
                row = c.execute(
                    "SELECT version FROM versions WHERE batch_id = ?", [batch_id]
                ).fetchone()
                if row is not None:
                    return {"version": row[0], "batch_id": batch_id, "duplicate": True}
            n_before = self.n_entities()
            had_remove = bool(removed or entities)
            c.execute("BEGIN TRANSACTION")
            try:
                rem_pairs = self._remove(removed, entities) if had_remove else []
                add_pairs: list[tuple[int, int]] = []
                n_added = 0
                if added:
                    src = sql_list(added)
                    c.execute(
                        f"CREATE OR REPLACE TEMP TABLE raw AS SELECT DISTINCT * FROM ({_PARSE_NT.format(src=src)})"  # noqa: S608 (constants and sql_str literals)
                    )
                    n_added = c.execute("SELECT count(*) FROM raw").fetchone()[0]
                    self._load_from_raw(initial=False)
                    add_pairs = [
                        tuple(r)
                        for r in c.execute(
                            f"""SELECT DISTINCT eo.sid, eo.oid FROM raw_ids eo
                            WHERE NOT eo.is_lit AND starts_with(eo.p, {sql_str(self.config.edge_type)})
                              AND starts_with(eo.s, {sql_str(self.config.node_type)})
                              AND starts_with(eo.o, {sql_str(self.config.node_type)})"""  # noqa: S608 (constants and sql_str literals)
                        ).fetchall()
                    ]
                top = c.execute("SELECT coalesce(max(version), 0) FROM versions").fetchone()
                new_version = (top[0] if top else 0) + 1
                self._record_touched(new_version, bool(added), had_remove, bool(entities))
                c.execute(
                    "INSERT INTO versions (version, created, added, removed, note, batch_id) "
                    "VALUES (?, now(), ?, ?, ?, ?)",
                    [new_version, n_added, len(rem_pairs), note, batch_id],
                )
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
            # edge pairs that still exist via another predicate must not be tombstoned
            still = set()
            if rem_pairs:
                still = {
                    tuple(r)
                    for r in c.execute(
                        "SELECT DISTINCT src, dst FROM edges WHERE (src, dst) IN (SELECT * FROM rem_pairs)"
                    ).fetchall()
                }
            gone = [p for p in rem_pairs if p not in still]
            n_now = self.n_entities()
            parts = self._index_parts(n_before, bool(added), had_remove)
            if self._graph is not None:
                self._graph = self._graph.apply(add=add_pairs, remove=gone, n=n_now)
            if self._index is not None:
                self._index = self._index.with_delta(**parts)
            refresh: dict = {}
            patch = None
            if refresher is not None:
                try:
                    touched = [
                        r[0]
                        for r in c.execute(
                            "SELECT entity FROM delta_touched WHERE version = ? AND entity >= 0 ORDER BY 1",
                            [new_version],
                        ).fetchall()
                    ]
                    patch, refresh = refresher(self, new_version, n_now, touched)
                    self.record_refresh(new_version, refresh)
                except Exception as exc:
                    patch, refresh = None, {"error": f"{type(exc).__name__}: {exc}"}
            self._publish(new_version, batch_id, n_now, add_pairs, gone, parts, patch)
            if patch:
                from .artefacts import apply_patch

                apply_patch(self, patch)
            out = {
                "version": new_version,
                "batch_id": batch_id,
                "duplicate": False,
                "added_triples": n_added,
                "removed_edges": len(gone),
                "added_edges": len(add_pairs),
                "delta_ratio": round(self._graph.delta_ratio(), 6) if self._graph else 0.0,
            }
            if refresher is not None:
                out["refresh"] = refresh
            return out

    def _record_touched(self, version: int, had_add: bool, had_remove: bool, deleted: bool) -> None:
        """Entities whose triples this delta added or removed (derived rows to recompute).

        A sentinel row (-1) marks a version as recorded, so an offline refresh can tell a delta
        that touched nothing from one that predates this log."""
        c = self.con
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
        preds = self.config.description_predicates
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
            from .build import truncate_description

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

    def record_refresh(self, version: int, info: dict) -> None:
        """Note in the version log which derived artefacts were refreshed for ``version``."""
        self.con.execute(
            "UPDATE versions SET refreshed = ? WHERE version = ?",
            [json.dumps({**info, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}), version],
        )

    def refresh_log(self) -> dict | None:
        """The newest ``refreshed`` entry of the version log, with its version (None: never)."""
        row = self.con.execute(
            "SELECT version, refreshed FROM versions WHERE refreshed IS NOT NULL "
            "ORDER BY version DESC LIMIT 1"
        ).fetchone()
        return None if row is None else {"version": row[0], **json.loads(row[1])}

    @contextlib.contextmanager
    def _file_lock(self):
        """Serialises writers across processes (the DuckDB lock alone only fails the loser)."""
        d = self.delta_dir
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

    # DuckDB admits one read-write process and no readers beside it, so serving processes cannot
    # watch the file. The writer instead appends one JSON record per version (the CSR edge
    # changes and the index overlay arguments) and then moves HEAD; followers replay records.
    def _publish(self, version, batch_id, n, add_pairs, gone, parts, artefacts=None) -> None:
        d = self.delta_dir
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
        _atomic_write(d / f"v{version:08d}.json", json.dumps(rec, default=int))
        _atomic_write(d / "HEAD", str(version))
        for old in sorted(d.glob("v*.json"))[:-KEEP_RECORDS]:
            old.unlink(missing_ok=True)

    def _head(self) -> int:
        d = self.delta_dir
        try:
            return int((d / "HEAD").read_text()) if d is not None else -1
        except (OSError, ValueError):
            return -1

    @property
    def follower(self) -> bool:
        return self._released

    def follow(self) -> None:
        """Serve from memory and release the DuckDB file so that a writer can open it.

        Call after the graph and index are loaded. :meth:`refresh` then replays the writer's
        delta records. A SQL lookup after this reopens the file read-only and blocks writers
        until :meth:`release_connection` is called again.
        """
        _ = self.graph
        self.release_connection()

    def release_connection(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None
        self._released = True

    def refresh(self) -> bool:
        """Adopt versions the writer published since this process last looked.

        One small file read when nothing changed. The new graph and index are published by
        reference swap, one version at a time. A missing record (pruned, or a crash between
        commit and publish) is repaired by reloading from DuckDB.
        """
        d = self.delta_dir
        if d is None or not self._released or self._head() <= self.version:
            return False
        with self._refresh_lock:
            head = self._head()
            g, idx = self.graph, self._index
            while g.version < head:
                v = g.version + 1
                try:
                    rec = json.loads((d / f"v{v:08d}.json").read_text())
                except (OSError, ValueError):
                    rec = None
                if rec is None or idx is None:
                    self._reload()
                    from .artefacts import reset

                    reset(self)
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
                self._index, self._graph = idx, g
                if rec.get("artefacts"):
                    from .artefacts import apply_patch

                    apply_patch(self, rec["artefacts"])
            return True

    def _reload(self) -> None:
        had_index = self._index is not None
        self._graph = None
        _ = self.con  # reopens read-only, retrying while a writer holds the file
        try:
            _ = self.graph
            if had_index:
                self.load_index(mmap=self.mmap)
        finally:
            self.release_connection()

    def _index_parts(self, n_before: int, had_add: bool, had_remove: bool) -> dict:
        """This delta's label rows, touched facts and new URIs: the arguments of ``MemIndex.with_delta``."""
        c = self.con
        lab_pred = f"p IN ('{RDFS_LABEL}', '{SKOS_ALT}') AND is_lit"
        kind_sql = f"CASE WHEN p = '{RDFS_LABEL}' THEN {LABEL} ELSE {ALT} END"
        fact_pred = f"p IN ('{REDIRECT}', '{DISAMB}', '{RDF_TYPE}')"
        added_rows, removed_rows, touched = [], [], set()
        if had_add:
            added_rows = [
                tuple(r)
                for r in c.execute(
                    f"SELECT DISTINCT sid, {kind_sql}, o, {_KEY_SQL.format(col='o')} FROM raw_ids WHERE {lab_pred}"  # noqa: S608 (constants and sql_str literals)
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
        n_now = self.n_entities()
        new_ids = list(range(n_before, n_now))
        facts = self._sql_entity_facts(touched | set(new_ids))
        uris = self._sql_uris(new_ids)
        return {"added": added_rows, "removed": removed_rows, "facts": facts, "uris": uris}

    def _remove(
        self, files: list[str | Path], entities: Sequence[str] = ()
    ) -> list[tuple[int, int]]:
        """Stage ``rm`` (the triples to delete, with ids) from files and/or entities, then delete."""
        c = self.con
        sel = []
        if files:
            sel.append(f"""SELECT r.s, r.p, r.o, r.is_lit, es.id AS sid, eo.id AS oid, pr.id AS pid
            FROM ({_PARSE_NT.format(src=sql_list(files))}) r
            JOIN entities es ON es.uri = r.s
            LEFT JOIN entities eo ON NOT r.is_lit AND eo.uri = r.o
            LEFT JOIN predicates pr ON pr.uri = r.p""")  # noqa: S608 (constants and sql_str literals)
        if entities:
            c.execute(
                "CREATE OR REPLACE TEMP TABLE del_ids AS "
                "SELECT id FROM entities WHERE uri IN (SELECT unnest(?::VARCHAR[]))",
                [list(entities)],
            )
            nul = "NULL::INTEGER"
            sel += [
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
        c.execute(
            "CREATE OR REPLACE TEMP TABLE rm(s, p, o, is_lit, sid, oid, pid) AS "
            + " UNION ALL ".join(sel)
        )
        c.execute("""CREATE OR REPLACE TEMP TABLE rem_pairs AS
            SELECT DISTINCT e.src, e.dst FROM edges e JOIN rm ON e.src = rm.sid AND e.pred = rm.pid
            AND e.dst = rm.oid""")
        c.execute(
            "DELETE FROM edges WHERE (src, pred, dst) IN (SELECT sid, pid, oid FROM rm WHERE oid IS NOT NULL)"
        )
        for table, kind in (("labels", LABEL), ("label_tokens", LABEL)):
            for pred, k in ((RDFS_LABEL, LABEL), (SKOS_ALT, ALT)):
                c.execute(
                    f"DELETE FROM {table} WHERE (entity, kind, label) IN "  # noqa: S608 (fixed table names and constants)
                    f"(SELECT sid, {k}, o FROM rm WHERE is_lit AND p = '{pred}')"
                )
            del kind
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

    def compact(self) -> dict:
        """Rebuild the CSR from the ``edges`` table and verify it equals base + delta."""
        with self._write_lock:
            t0 = time.time()
            g = self.graph
            fresh = self._build_graph(version=g.version, use_cache=True)
            same = (fresh.base != g.to_csr()).nnz == 0
            self._graph = fresh
            if self._index is not None:
                self._index = None
                self.load_index()  # fingerprint changed: rebuilds and re-caches
            return {
                "version": fresh.version,
                "edges": fresh.n_edges(),
                "matches_delta": bool(same),
                "seconds": round(time.time() - t0, 3),
            }

    def _sql_search_exact(self, queries: Sequence[str], kind: int) -> list[list[tuple[int, str]]]:
        """Labels whose normalised key equals the query's key (an index lookup).

        AGDISTIS accepts an ``rdfs:label`` candidate only when the trigram
        similarity is 1.0, i.e. the preprocessed strings are identical. Equal
        preprocessed strings imply equal keys, so this returns a superset of
        what Java can accept, without Lucene's top-100 cut on a token query.
        """
        keys = [sql_key(q) for q in queries]
        out: list[list[tuple[int, str]]] = [[] for _ in queries]
        wanted = sorted({k for k in keys if k})
        if not wanted:
            return out
        res = self.con.execute(
            "SELECT key, entity, label FROM labels WHERE kind = ? AND key IN (SELECT unnest(?::VARCHAR[])) "
            "ORDER BY entity, label",
            [kind, wanted],
        ).fetchall()
        by_key: dict[str, list[tuple[int, str]]] = {}
        for k, e, lab in res:
            by_key.setdefault(k, []).append((e, lab))
        for i, k in enumerate(keys):
            out[i] = by_key.get(k, [])
        return out

    def _sql_search_tokens(
        self,
        queries: Sequence[str],
        kind: int,
        limit: int = 2000,
        length_window: float | None = None,
    ) -> list[list[tuple[int, str]]]:
        """Lucene's conjunctive label query: labels containing every query token.

        Reads only the posting list of the query's rarest token (an index
        lookup), then checks the remaining tokens on those labels.
        ``length_window`` keeps labels whose length is within that fraction of
        the query length: a trigram similarity of 0.87 is impossible otherwise.
        """
        out: list[list[tuple[int, str]]] = [[] for _ in queries]
        qtoks = [sorted(set(sql_tokens(q))) for q in queries]
        all_toks = sorted({t for ts in qtoks for t in ts})
        if not all_toks:
            return out
        df = dict(
            self.con.execute(
                "SELECT token, df FROM token_df WHERE token IN (SELECT unnest(?::VARCHAR[]))",
                [all_toks],
            ).fetchall()
        )
        # one statement for all mentions: DuckDB's fixed per-query cost (~4-5 ms on a
        # 69M-row posting table) dominates single-mention lookups
        qi_l, rare_l, toks_l, lo_l, hi_l = [], [], [], [], []
        for qi, (q, ts) in enumerate(zip(queries, qtoks, strict=True)):
            if not ts or any(t not in df for t in ts):
                continue  # a token absent from every label: no label can contain them all
            lo, hi = 0, 1 << 30
            if length_window is not None:
                lo = int(len(q) * (1 - length_window))
                hi = int(len(q) * (1 + length_window)) + 1
            qi_l.append(qi)
            rare_l.append(min(ts, key=lambda t: df[t]))
            toks_l.append(ts)
            lo_l.append(lo)
            hi_l.append(hi)
        if not qi_l:
            return out
        res = self.con.execute(
            f"""
            WITH q AS (SELECT unnest(?::INTEGER[]) AS qi, unnest(?::VARCHAR[]) AS rare,
                              unnest(?::VARCHAR[][]) AS toks, unnest(?::INTEGER[]) AS lo,
                              unnest(?::INTEGER[]) AS hi),
            hits AS (
              SELECT q.qi, lt.entity, lt.label,
                     row_number() OVER (PARTITION BY q.qi ORDER BY length(lt.label), lt.entity) AS r
              FROM label_tokens lt JOIN q ON lt.token = q.rare
              WHERE lt.kind = ? AND lt.token IN (SELECT unnest(?::VARCHAR[]))
                AND length(lt.label) BETWEEN q.lo AND q.hi
                AND list_has_all({_TOKENS_SQL.format(col="lt.label")}, q.toks)
            )
            SELECT qi, entity, label FROM hits WHERE r <= {limit} ORDER BY qi, r
        """,  # noqa: S608 (constants and sql_str literals)
            [qi_l, rare_l, toks_l, lo_l, hi_l, kind, sorted(set(rare_l))],
        ).fetchall()
        for qi, e, lab in res:
            out[qi].append((e, lab))
        return out

    def _sql_entity_facts(self, ids: Iterable[int]) -> dict[int, tuple[int, bool, int]]:
        """id -> (redirect target or itself, is disambiguation page, type flag)."""
        ids = sorted({int(i) for i in ids})
        if not ids:
            return {}
        # one round trip: redirects (0), disambiguation pages (1), types (2)
        rows = self.con.execute(
            """
            WITH q AS (SELECT unnest(?::INTEGER[]) AS id)
            SELECT 0 AS k, src AS e, dst AS v, NULL AS t FROM redirects WHERE src IN (SELECT id FROM q)
            UNION ALL
            SELECT DISTINCT 1, entity, NULL, NULL FROM disamb WHERE entity IN (SELECT id FROM q)
            UNION ALL
            SELECT 2, entity, NULL, type FROM types WHERE entity IN (SELECT id FROM q)
        """,
            [ids],
        ).fetchall()
        redirects: dict[int, list[int]] = {}
        disamb: set[int] = set()
        type_rows = []
        for k, e, v, t in rows:
            if k == 0:
                redirects.setdefault(e, []).append(v)
            elif k == 1:
                disamb.add(e)
            else:
                type_rows.append((e, t))
        white = domain_whitelist()
        tflag: dict[int, int] = {}
        for e, t in type_rows:
            if t in white:
                tflag[e] = TYPE_WHITE
            else:
                tflag.setdefault(e, TYPE_OTHER)
        out = {}
        for i in ids:
            r = redirects.get(i, [])
            # Java follows a redirect only when there is exactly one
            out[i] = (r[0] if len(r) == 1 else i, i in disamb, tflag.get(i, TYPE_NONE))
        return out

    def load_pem(
        self, parquet: str | Path, min_count: float = 0, prefix: str | None = None
    ) -> dict:
        """Load anchor statistics (mention, qid, count[, p]) as p(e|m) over normalised keys.

        Mentions are grouped by ``label_key`` (case, accents and punctuation folded); per key
        only the raw anchor with most entities is kept, since summing rare variants
        ("bill.", "a-p-p-l-e") distorts the distribution. Only entities in the KB are kept.
        Replaces any previous prior; the in-memory index must be reloaded afterwards.
        ``prefix`` is prepended to the ``qid`` column (default: ``config.node_type``; ``""`` when
        the column already holds full URIs).
        """
        prefix = self.config.node_type if prefix is None else prefix
        t0 = time.time()
        c = self.con
        cols = {
            r[0]
            for r in c.execute(
                f"DESCRIBE SELECT * FROM read_parquet({sql_str(Path(parquet).as_posix())})"  # noqa: S608 (constants and sql_str literals)
            ).fetchall()
        }
        weight = "count" if "count" in cols else "p"
        c.execute(f"""
            CREATE OR REPLACE TABLE pem AS
            WITH raw AS (
              SELECT mention, {_KEY_SQL.format(col="mention")} AS key, {sql_str(prefix)} || qid AS uri,
                     CAST({weight} AS DOUBLE) AS w
              FROM read_parquet({sql_str(Path(parquet).as_posix())}) WHERE qid IS NOT NULL
            ), canon AS (  -- per key, the raw anchor with most entities (rare variants dilute p)
              SELECT key, arg_max(mention, n) AS mention FROM (
                SELECT key, mention, count(*) AS n FROM raw WHERE key <> '' GROUP BY key, mention)
              GROUP BY key
            ), agg AS (
              SELECT raw.key, e.id AS entity, max(w) AS count
              FROM raw JOIN canon USING (key, mention) JOIN entities e ON e.uri = raw.uri
              GROUP BY raw.key, e.id HAVING max(w) > {min_count}
            )
            SELECT key, entity, count, count / sum(count) OVER (PARTITION BY key) AS p
            FROM agg ORDER BY key, p DESC
        """)  # noqa: S608 (constants and sql_str literals)
        c.execute("CREATE INDEX IF NOT EXISTS idx_pem_key ON pem(key)")
        n, k = c.execute("SELECT count(*), count(DISTINCT key) FROM pem").fetchone()
        return {"pairs": n, "keys": k, "seconds": round(time.time() - t0, 1)}

    def _sql_prior(self, queries: Sequence[str], k: int) -> list[list[tuple[int, float]]]:
        keys = [sql_key(q) for q in queries]
        out: list[list[tuple[int, float]]] = [[] for _ in queries]
        wanted = sorted({x for x in keys if x})
        if not wanted:
            return out
        by_key: dict[str, list[tuple[int, float]]] = {}
        for key, e, p in self.con.execute(
            "SELECT key, entity, p FROM pem WHERE key IN (SELECT unnest(?::VARCHAR[])) "
            "ORDER BY key, p DESC, entity",
            [wanted],
        ).fetchall():
            by_key.setdefault(key, []).append((e, p))
        return [by_key.get(x, [])[:k] for x in keys]

    def entities_with_tokens(self, query: str, kind: int | None = None) -> np.ndarray:
        """Entity ids with a label containing every token of ``query`` (needs the index)."""
        if self._index is None:
            res = self._sql_search_tokens(
                [query], kind if kind is not None else LABEL, limit=10**7
            )[0]
            return np.unique(np.fromiter((e for e, _ in res), dtype=np.int64))
        return self._index.entities_with_tokens(query, kind)

    COARSE = ("NONE", "PER", "LOC", "ORG", "MISC")

    def load_coarse_types(self, parquet: str | Path, prefix: str | None = None) -> dict:
        """Load (qid, coarse) with coarse in PER/LOC/ORG/MISC into table ``coarse``."""
        c = self.con
        prefix = self.config.node_type if prefix is None else prefix
        c.execute(f"""
            CREATE OR REPLACE TABLE coarse AS
            SELECT e.id AS entity, any_value(t.coarse) AS coarse
            FROM read_parquet({sql_str(Path(parquet).as_posix())}) t
            JOIN entities e ON e.uri = {sql_str(prefix)} || t.qid
            WHERE t.coarse IN ('PER', 'LOC', 'ORG', 'MISC') GROUP BY e.id""")  # noqa: S608 (constants and sql_str literals)
        self._coarse = None
        return dict(c.execute("SELECT coarse, count(*) FROM coarse GROUP BY ALL").fetchall())

    def coarse_types(self) -> np.ndarray:
        """int8 per entity id: index into ``COARSE`` (0 = unknown)."""
        if getattr(self, "_coarse", None) is None:
            arr = np.zeros(self.n_entities() + 1, dtype=np.int8)
            cur = self.con.cursor()
            if cur.execute(
                "SELECT count(*) FROM duckdb_tables() WHERE table_name = 'coarse'"
            ).fetchall()[0][0]:
                r = cur.execute("SELECT entity, coarse FROM coarse").fetchnumpy()
                code = {k: i for i, k in enumerate(self.COARSE)}
                arr[r["entity"]] = np.array([code[x] for x in r["coarse"]], dtype=np.int8)
            self._coarse = arr
        return self._coarse

    def prior(self, queries: Sequence[str], k: int = 100) -> list[list[tuple[int, float]]]:
        """Top-k (entity, p(e|m)) per mention string, best first."""
        if self._index is not None:
            return self._index.prior(queries, k)
        return self._sql_prior(queries, k)

    # dispatchers: in-memory index when loaded, SQL otherwise (the SQL path is the reference)
    def search_exact(self, queries: Sequence[str], kind: int) -> list[list[tuple[int, str]]]:
        if self._index is not None:
            return self._index.search_exact(queries, kind)
        return self._sql_search_exact(queries, kind)

    def search_tokens(
        self,
        queries: Sequence[str],
        kind: int,
        limit: int = 2000,
        length_window: float | None = None,
    ) -> list[list[tuple[int, str]]]:
        if self._index is not None:
            return self._index.search_tokens(queries, kind, limit, length_window)
        return self._sql_search_tokens(queries, kind, limit, length_window)

    def entity_facts(self, ids: Iterable[int]) -> dict[int, tuple[int, bool, int]]:
        if self._index is not None:
            return self._index.entity_facts(ids)
        return self._sql_entity_facts(ids)

    def uris(self, ids: Iterable[int]) -> dict[int, str]:
        if self._index is not None:
            return self._index.uris(ids)
        return self._sql_uris(ids)

    def in_degree(self) -> np.ndarray:
        """In-degree per entity for the current graph version (popularity prior, cached)."""
        g = self.graph
        if getattr(self, "_deg_version", None) != (id(g), g.version):
            self._deg = np.rint(g.matvec_operator().rmatvec(np.ones(g.n))).astype(np.int64)
            self._deg_version = (id(g), g.version)
        return self._deg

    def _sql_uris(self, ids: Iterable[int]) -> dict[int, str]:
        ids = sorted({int(i) for i in ids})
        if not ids:
            return {}
        return dict(
            self.con.execute(
                "SELECT id, uri FROM entities WHERE id IN (SELECT unnest(?::INTEGER[]))", [ids]
            ).fetchall()
        )

    def ids(self, uris: Iterable[str]) -> dict[str, int]:
        uris = sorted(set(uris))
        if not uris:
            return {}
        return {
            u: i
            for i, u in self.con.execute(
                "SELECT id, uri FROM entities WHERE uri IN (SELECT unnest(?::VARCHAR[]))", [uris]
            ).fetchall()
        }

    def n_entities(self) -> int:
        return int(self.con.execute("SELECT coalesce(max(id), -1) + 1 FROM entities").fetchone()[0])

    def stats(self) -> dict:
        if self._released and self._con is None:  # no SQL: answer from the served snapshot
            g = self.graph
            return {"entities": g.n, "graph_edges": g.n_edges(), "version": g.version}
        q = functools.partial(_scalar, self.con)
        return {
            "entities": self.n_entities(),
            "labels": q("SELECT count(*) FROM labels"),
            "edges_typed": q("SELECT count(*) FROM edges"),
            "graph_edges": self.graph.n_edges(),
            "redirects": q("SELECT count(*) FROM redirects"),
            "version": self.graph.version,
            "refreshed_version": q("SELECT max(version) FROM versions WHERE refreshed IS NOT NULL"),
        }

    def close(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None
