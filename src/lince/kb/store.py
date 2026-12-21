"""Knowledge base: DuckDB tables (source of truth) + a versioned CSR graph.

DuckDB holds the dictionary, labels, redirects, disambiguation pages, types,
edges and the version log. The CSR (``graph.GraphVersion``) is derived from
the ``edges`` table and kept current with deltas between compactions.

Replaces AGDISTIS's single Lucene index, where every BFS step, redirect check
and type check was a separate index query.

``KnowledgeBase`` is the facade: tables and connection in ``schema``, bulk loading in
``ingest``, deltas and the follower log in ``versions``, SQL lookups in ``sql_lookup``.
"""

from __future__ import annotations

import contextlib
import functools
import glob
import json
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import duckdb
import numpy as np

from lince.core.text import sql_list, sql_str
from lince.graph.csr import GraphVersion
from lince.index.memindex import MemIndex
from lince.kb import ingest, sql_lookup, versions
from lince.kb.mapping import config_from_json, config_json
from lince.kb.schema import (
    ALT,
    DISAMB,
    LABEL,
    MIGRATIONS,
    PARSE_NT,
    RDF_TYPE,
    RDFS_LABEL,
    REDIRECT,
    SCHEMA,
    SKOS_ALT,
    TYPE_NONE,
    TYPE_OTHER,
    TYPE_WHITE,
    Config,
    connect,
    scalar,
)
from lince.kb.versions import KEEP_RECORDS, PatchHook, ResetHook

__all__ = [
    "ALT",
    "DISAMB",
    "KEEP_RECORDS",
    "LABEL",
    "MIGRATIONS",
    "RDFS_LABEL",
    "RDF_TYPE",
    "REDIRECT",
    "SCHEMA",
    "SKOS_ALT",
    "TYPE_NONE",
    "TYPE_OTHER",
    "TYPE_WHITE",
    "Config",
    "KnowledgeBase",
    "Refresher",
]

Refresher = Callable[["KnowledgeBase", int, int, list[int]], tuple[dict | None, dict]]


class KnowledgeBase:
    def __init__(
        self,
        path: str | Path,
        config: Config = Config(),
        read_only: bool = False,
        lock_timeout: float = 0.0,
        on_patch: PatchHook = versions.ignore_patch,
        on_reset: ResetHook = versions.ignore_reset,
    ):
        """``on_patch`` and ``on_reset`` keep this process's derived artefacts in step with
        the delta log (see ``versions``); ``artefacts.patches.attach`` sets both."""
        self.path = str(path)
        self.config = config
        self.on_patch, self.on_reset = on_patch, on_reset
        self._con: duckdb.DuckDBPyConnection | None = connect(self.path, read_only, lock_timeout)
        if not read_only:
            self._con.execute(SCHEMA)
            for stmt in MIGRATIONS:
                self._con.execute(stmt)
        if config == Config():
            self.config = self._stored_config() or config
        self._write_lock = threading.Lock()
        self._refresh_lock = threading.Lock()
        self._fingerprint_lock = threading.RLock()
        # The graph and the index of one published version, swapped as one reference: a reader
        # pairing them separately could take a newer index's labels and report the older graph's
        # version (audit 2026-12-18, A7).
        self._state: tuple[GraphVersion | None, MemIndex | None] = (None, None)
        self.mmap = False  # set by load_index(mmap=...); also used for the CSR cache
        self._released = False

    def _stored_config(self) -> Config | None:
        """The config the KB was ingested with: a caller passing the default ``Config()`` (a
        bare ``--kb`` path) still gets the project's namespaces and predicate mapping."""
        c = self.con
        if not scalar(c, "SELECT count(*) FROM duckdb_tables() WHERE table_name = 'kb_meta'"):
            return None
        row = c.execute("SELECT value FROM kb_meta WHERE key = 'config'").fetchone()
        return None if row is None else config_from_json(row[0])

    @property
    def _graph(self) -> GraphVersion | None:
        return self._state[0]

    @_graph.setter
    def _graph(self, g: GraphVersion | None) -> None:
        self._state = (g, self._state[1])

    @property
    def _index(self) -> MemIndex | None:
        return self._state[1]

    @_index.setter
    def _index(self, idx: MemIndex | None) -> None:
        self._state = (self._state[0], idx)

    def pinned(self, graph: GraphVersion | None = None) -> KnowledgeBase:
        """This KB with the graph and index of one published version fixed, for one request.

        Lookups, ``graph``, ``index`` and ``in_degree`` answer from that version while deltas
        publish newer ones; everything else is this KB's. ``graph`` replaces the pinned graph
        (the caller's own pinned version)."""
        if self._state[0] is None:
            _ = self.graph
        g, idx = self._state
        return _Pinned(self, graph or g or self.graph, idx)

    @property
    def con(self) -> duckdb.DuckDBPyConnection:
        if self._con is None:
            if not self._released:
                raise RuntimeError("the KB is closed")
            self._con = connect(self.path, True, 30.0)  # lazy: blocks writers while open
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
        self._index = idx = self._open_index(cache, mmap)
        return idx

    def _open_index(self, cache: str | Path | None = "auto", mmap: bool = False) -> MemIndex:
        self.mmap = mmap
        path = None if cache is None else Path(self.path + ".index" if cache == "auto" else cache)
        fp = self.fingerprint()
        idx = MemIndex.load(path, fp, mmap=mmap) if path is not None else None
        if idx is None:
            idx = MemIndex.build(self.con, self.n_entities())
            if path is not None:
                with contextlib.suppress(OSError):  # read-only location: serve without a cache
                    idx.save(path, fp)
        return idx

    def fingerprint(self) -> dict:
        """Content fingerprint for derived caches (version alone survives compaction).

        A follower releases the file again afterwards: an engine rebuild that checks an artefact
        card must not keep the writer of the next delta out."""
        if not self._released:
            return self._fingerprint()
        with self._fingerprint_lock:
            opened = self._con is None
            try:
                return self._fingerprint()
            finally:
                if opened:
                    self.release_connection()

    def _fingerprint(self) -> dict:
        cur = self.con.cursor()
        q = functools.partial(scalar, cur)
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

    def ingest(
        self, files: Sequence[str | Path], note: str = "initial load", parser: str = "duckdb"
    ) -> dict:
        """Bulk-load N-Triples files (gzip ok) into an empty KB and build the CSR.

        ``parser="rust"`` stages the triples to Parquet with ``nt_stream`` first; the KB is the same.
        """
        if parser == "duckdb":
            return self.ingest_query(PARSE_NT.format(src=sql_list(files)), note)
        if parser != "rust":
            raise ValueError(f"parser must be 'duckdb' or 'rust', not {parser!r}")
        from lince.kb.nt_stream import write_parquet

        where, prefix = None, ".nt-stage-"
        if self.path != ":memory:":
            where, prefix = Path(self.path).parent, f".{Path(self.path).name}.nt-stage-"
            # Left by a killed ingest of this KB (several GB for a full dump); DuckDB's write
            # lock on the KB file means no live ingest owns them.
            for stale in where.glob(glob.escape(prefix) + "*"):
                shutil.rmtree(stale, ignore_errors=True)
        with tempfile.TemporaryDirectory(dir=where, prefix=prefix) as tmp:
            staged = Path(tmp) / "triples.parquet"
            write_parquet(files, staged)
            return self.ingest_query(
                f"SELECT s, p, o, is_lit FROM read_parquet({sql_str(staged.as_posix())})",  # noqa: S608 (sql_str literal)
                note,
            )

    def ingest_query(self, select_sql: str, note: str = "initial load") -> dict:
        """Bulk-load from any SQL returning (s, p, o, is_lit): the adapter seam.

        N-Triples, Wikidata5M TSV, or Parquet written by an external (e.g. Rust)
        parser all reduce to this one relation.
        """
        t0 = time.time()
        c = self.con
        c.execute(f"CREATE OR REPLACE TEMP TABLE raw AS SELECT DISTINCT * FROM ({select_sql})")  # noqa: S608 (the project's own ingest SQL)
        n_raw = c.execute("SELECT count(*) FROM raw").fetchone()[0]
        ingest.load_from_raw(c, self.config, initial=True)
        c.execute("INSERT OR REPLACE INTO kb_meta VALUES ('config', ?)", [config_json(self.config)])
        c.execute(
            "INSERT INTO versions (version, created, added, removed, note) VALUES (0, now(), ?, 0, ?)",
            [n_raw, note],
        )
        self._graph = self._build_graph(version=0)
        stats = self.stats()
        stats["seconds"] = round(time.time() - t0, 2)
        stats["triples_read"] = n_raw
        return stats

    def _build_graph(self, version: int, use_cache: bool = True) -> GraphVersion:
        return ingest.build_graph(self, version, use_cache)

    @property
    def graph(self) -> GraphVersion:
        if self._graph is None:
            v = self.con.execute("SELECT coalesce(max(version), 0) FROM versions").fetchone()[0]
            self._graph = self._build_graph(version=v)
        return self._graph

    @property
    def version(self) -> int:
        return self.graph.version

    def apply_delta(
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
        return versions.apply_delta(
            self, added, removed, note, batch_id, delete_entities, refresher, self.on_patch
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
        return versions.refresh(self, self.on_patch, self.on_reset)

    def compact(self) -> dict:
        """Rebuild the CSR from the ``edges`` table and verify it equals base + delta."""
        with self._write_lock:
            t0 = time.time()
            g = self.graph
            fresh = self._build_graph(version=g.version, use_cache=True)
            same = (fresh.base != g.to_csr()).nnz == 0
            # fingerprint changed: rebuilds and re-caches
            idx = None if self._index is None else self._open_index(mmap=self.mmap)
            self._state = (fresh, idx)
            return {
                "version": fresh.version,
                "edges": fresh.n_edges(),
                "matches_delta": bool(same),
                "seconds": round(time.time() - t0, 3),
            }

    def load_pem(
        self, parquet: str | Path, min_count: float = 0, prefix: str | None = None
    ) -> dict:
        """Load anchor statistics (mention, qid, count[, p]) as p(e|m) over normalised keys.

        Mentions are grouped by ``KEY_SQL`` (``sql_key``: case, accents and punctuation folded); per key
        only the raw anchor with most entities is kept, since summing rare variants
        ("bill.", "a-p-p-l-e") distorts the distribution. Only entities in the KB are kept.
        Replaces any previous prior; the in-memory index must be reloaded afterwards.
        ``prefix`` is prepended to the ``qid`` column (default: ``config.node_type``; ``""`` when
        the column already holds full URIs).
        """
        prefix = self.config.node_type if prefix is None else prefix
        return ingest.load_pem(self.con, parquet, min_count, prefix)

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
        prefix = self.config.node_type if prefix is None else prefix
        out = ingest.load_coarse_types(self.con, parquet, prefix)
        self._coarse = None
        return out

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

    def _sql_search_exact(self, queries: Sequence[str], kind: int) -> list[list[tuple[int, str]]]:
        return sql_lookup.search_exact(self.con, queries, kind)

    def _sql_search_tokens(
        self,
        queries: Sequence[str],
        kind: int,
        limit: int = 2000,
        length_window: float | None = None,
    ) -> list[list[tuple[int, str]]]:
        return sql_lookup.search_tokens(self.con, queries, kind, limit, length_window)

    def _sql_entity_facts(self, ids: Iterable[int]) -> dict[int, tuple[int, bool, int]]:
        return sql_lookup.entity_facts(self.con, ids)

    def _sql_prior(self, queries: Sequence[str], k: int) -> list[list[tuple[int, float]]]:
        return sql_lookup.prior(self.con, queries, k)

    def _sql_uris(self, ids: Iterable[int]) -> dict[int, str]:
        return sql_lookup.uris(self.con, ids)

    def in_degree(self, graph: GraphVersion | None = None) -> np.ndarray:
        """In-degree per entity for ``graph`` (default: the current version), cached for one
        version (popularity prior)."""
        g = graph or self.graph
        if getattr(self, "_deg_version", None) != (id(g), g.version):
            self._deg = np.rint(g.matvec_operator().rmatvec(np.ones(g.n))).astype(np.int64)
            self._deg_version = (id(g), g.version)
        return self._deg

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
        q = functools.partial(scalar, self.con)
        has_refresh = q(
            "SELECT count(*) FROM duckdb_columns() WHERE database_name = current_database() "
            "AND schema_name = current_schema() AND table_name = 'versions' AND column_name = 'refreshed'"
        )
        return {
            "entities": self.n_entities(),
            "labels": q("SELECT count(*) FROM labels"),
            "edges_typed": q("SELECT count(*) FROM edges"),
            "graph_edges": self.graph.n_edges(),
            "redirects": q("SELECT count(*) FROM redirects"),
            "version": self.graph.version,
            "refreshed_version": (
                q("SELECT max(version) FROM versions WHERE refreshed IS NOT NULL")
                if has_refresh
                else None
            ),
        }

    def close(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None


class _Pinned(KnowledgeBase):
    """``KnowledgeBase.pinned``: the KB's methods over one fixed (graph, index) pair.

    Not initialised as a KB: attributes it does not set itself (connection, config, locks, caches)
    are the KB's, so it opens nothing and holds nothing beyond the two references."""

    def __init__(self, kb: KnowledgeBase, graph: GraphVersion, index: MemIndex | None) -> None:  # pyright: ignore[reportMissingSuperCall]
        self._kb = kb
        self._state = (graph, index)

    def __getattr__(self, name: str):
        return getattr(self._kb, name)

    @property
    def con(self) -> duckdb.DuckDBPyConnection:
        return self._kb.con

    def pinned(self, graph: GraphVersion | None = None) -> KnowledgeBase:
        g, idx = self._state
        return self if graph is None or graph is g else _Pinned(self._kb, graph, idx)

    def in_degree(self, graph: GraphVersion | None = None) -> np.ndarray:
        return self._kb.in_degree(graph or self.graph)

    def coarse_types(self) -> np.ndarray:
        return self._kb.coarse_types()

    def release_connection(self) -> None:
        self._kb.release_connection()
