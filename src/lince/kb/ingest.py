"""Bulk loading into the KB tables: triples, the CSR graph, the anchor prior and coarse types."""

from __future__ import annotations

import contextlib
import glob
import json
import shutil
import tempfile
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import numpy as np
import scipy.sparse as sp

from lince.core.text import sql_str
from lince.graph.csr import GraphVersion
from lince.kb.schema import (
    ALT,
    DISAMB,
    KEY_SQL,
    LABEL,
    RDF_TYPE,
    RDFS_LABEL,
    REDIRECT,
    SKOS_ALT,
    TOKENS_SQL,
    Config,
)

if TYPE_CHECKING:
    import pyarrow as pa

    from lince.kb.store import KnowledgeBase

# What ingest stores for a given input. Bump it when that changes: the feature cache keys on it,
# because the KB fingerprint is row counts only, and the golden-output test sees only the ingest
# paths the toy KG takes (decisions.md, 2026-12-09, "The feature cache keys on FEATURE_VERSION").
INGEST_VERSION = 1

_COLS = {
    "labels": "entity, kind, label",
    "label_tokens": "entity, kind, label, token",
    "redirects": "src, dst",
    "disamb": "entity, target",
    "types": "entity, type",
    "edges": "src, pred, dst",
}


def _derived_sql(config: Config) -> dict[str, str]:
    """Per KB table, the SELECT over temp table ``raw_ids`` that yields its new rows."""
    nt, et = sql_str(config.node_type), sql_str(config.edge_type)
    return {
        "labels": f"""SELECT DISTINCT sid AS entity,
                   CASE WHEN p = '{RDFS_LABEL}' THEN {LABEL} ELSE {ALT} END AS kind, o AS label,
                   len(list_filter({TOKENS_SQL.format(col="o")}, lambda t: t <> '')) AS ntok,
                   {KEY_SQL.format(col="o")} AS key
            FROM raw_ids WHERE is_lit AND p IN ('{RDFS_LABEL}', '{SKOS_ALT}')""",  # noqa: S608 (constants and sql_str literals)
        "label_tokens": f"""SELECT DISTINCT entity, kind, label, tok AS token FROM (
              SELECT sid AS entity, CASE WHEN p = '{RDFS_LABEL}' THEN {LABEL} ELSE {ALT} END AS kind,
                     o AS label, unnest({TOKENS_SQL.format(col="o")}) AS tok
              FROM raw_ids WHERE is_lit AND p IN ('{RDFS_LABEL}', '{SKOS_ALT}')
            ) WHERE tok <> ''""",  # noqa: S608 (constants and sql_str literals)
        "redirects": f"SELECT DISTINCT sid AS src, oid AS dst FROM raw_ids WHERE p = '{REDIRECT}' AND oid IS NOT NULL",  # noqa: S608 (constants and sql_str literals)
        "disamb": f"SELECT DISTINCT sid AS entity, oid AS target FROM raw_ids WHERE p = '{DISAMB}' AND oid IS NOT NULL",  # noqa: S608 (constants and sql_str literals)
        "types": f"SELECT DISTINCT sid AS entity, o AS type FROM raw_ids WHERE p = '{RDF_TYPE}' AND NOT is_lit",  # noqa: S608 (constants and sql_str literals)
        "edges": f"""SELECT DISTINCT sid AS src, pid AS pred, oid AS dst FROM raw_ids
            WHERE NOT is_lit AND starts_with(p, {et}) AND starts_with(s, {nt})
              AND starts_with(o, {nt})""",  # noqa: S608 (constants and sql_str literals)
    }


_LINKS = f"('{REDIRECT}', '{DISAMB}')"


def add_derived_alt_labels(c: duckdb.DuckDBPyConnection, initial: bool) -> None:
    """Append to ``raw`` the ``rdfs:label`` of each redirect or disambiguation page as a
    ``skos:altLabel`` of its target (``Config.alt_labels_from_redirects``).

    A delta can bring the link and the page's label in different versions, so it also pairs
    new links with stored labels and new labels with stored links."""
    links = f"SELECT s, o FROM raw WHERE NOT is_lit AND p IN {_LINKS}"  # noqa: S608 (constants)
    names = f"SELECT s, o FROM raw WHERE is_lit AND p = '{RDFS_LABEL}'"  # noqa: S608 (constants)
    if not initial:
        links += f"""
            UNION ALL SELECT es.uri, eo.uri
            FROM (SELECT src, dst FROM redirects UNION ALL SELECT entity, target FROM disamb) l(src, dst)
            JOIN entities es ON es.id = l.src JOIN entities eo ON eo.id = l.dst
            WHERE es.uri IN (SELECT s FROM raw WHERE is_lit AND p = '{RDFS_LABEL}')"""  # noqa: S608 (constants)
        names += f"""
            UNION ALL SELECT e.uri, l.label FROM labels l JOIN entities e ON e.id = l.entity
            WHERE l.kind = {LABEL} AND e.uri IN (SELECT s FROM raw WHERE NOT is_lit AND p IN {_LINKS})"""  # noqa: S608 (constants)
    c.execute(f"""
        INSERT INTO raw (s, p, o, is_lit)
        SELECT DISTINCT l.o, '{SKOS_ALT}', n.o, true FROM ({links}) l JOIN ({names}) n ON n.s = l.s
    """)  # noqa: S608 (constants)


def load_from_raw(c: duckdb.DuckDBPyConnection, config: Config, initial: bool) -> None:
    """Insert rows of temp table ``raw`` into the KB tables (dictionary is append-only)."""
    if config.alt_labels_from_redirects:
        add_derived_alt_labels(c, initial)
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
    for table, sql in _derived_sql(config).items():
        if initial:
            c.execute(f"INSERT INTO {table} {sql}")
        else:  # deltas: skip rows that already exist (keeps tables duplicate-free)
            c.execute(
                f"INSERT INTO {table} SELECT n.* FROM ({sql}) n ANTI JOIN {table} USING ({_COLS[table]})"  # noqa: S608 (fixed table names; derived SQL from constants)
            )
    if initial:
        cluster_and_index(c)


def cluster_and_index(c: duckdb.DuckDBPyConnection) -> None:
    """Sort lookup tables by their key (zone maps) and add ART indexes for point lookups."""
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
    # Deltas leave this snapshot unchanged; lookups use it only to order live postings.
    c.execute("""CREATE OR REPLACE TABLE token_df AS
                 SELECT token, count(*) AS df FROM label_tokens GROUP BY token ORDER BY token""")
    c.execute("CREATE INDEX IF NOT EXISTS idx_token_df ON token_df(token)")


def load_graph_snapshot(
    path: Path, fingerprint: dict, mmap: bool
) -> tuple[np.ndarray, np.ndarray] | None:
    fp = path / "fingerprint.json"
    if not fp.exists() or json.loads(fp.read_text()) != fingerprint:
        return None
    mode = "r" if mmap else None
    return np.load(path / "indptr.npy", mmap_mode=mode), np.load(
        path / "indices.npy", mmap_mode=mode
    )


def build_graph(kb: KnowledgeBase, version: int, use_cache: bool = True) -> GraphVersion:
    """CSR from the edges table; memory-maps ``<db>.csr/`` when its fingerprint matches."""
    n = kb.n_entities()
    path = Path(kb.path + ".csr")
    fp = kb.fingerprint() if use_cache and kb.path != ":memory:" else None
    snapshot = load_graph_snapshot(path, fp, kb.mmap) if fp is not None else None
    if snapshot is not None:
        indptr, indices = snapshot
        data = np.ones(len(indices), dtype=np.float32)
        base = sp.csr_matrix((data, indices, indptr), shape=(n, n))
        return GraphVersion(base, n, version)
    src, dst = kb.con.cursor().execute("SELECT DISTINCT src, dst FROM edges").fetchnumpy().values()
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


def pem_query(
    c: duckdb.DuckDBPyConnection, parquet: str | Path, min_count: float, prefix: str
) -> str:
    """The rows of table ``pem`` from anchor statistics (mention, qid, count[, p]) and ``entities``."""
    cols = {
        r[0]
        for r in c.execute(
            f"DESCRIBE SELECT * FROM read_parquet({sql_str(Path(parquet).as_posix())})"  # noqa: S608 (constants and sql_str literals)
        ).fetchall()
    }
    weight = "count" if "count" in cols else "p"
    return f"""
        WITH raw AS (
          SELECT mention, {KEY_SQL.format(col="mention")} AS key, {sql_str(prefix)} || qid AS uri,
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
    """  # noqa: S608 (constants and sql_str literals)


def load_pem(
    c: duckdb.DuckDBPyConnection, parquet: str | Path, min_count: float, prefix: str
) -> dict:
    """Anchor statistics (mention, qid, count[, p]) as table ``pem``: see ``KnowledgeBase.load_pem``."""
    t0 = time.time()
    c.execute(f"CREATE OR REPLACE TABLE pem AS {pem_query(c, parquet, min_count, prefix)}")
    return index_pem(c, t0)


def store_pem(c: duckdb.DuckDBPyConnection, rows: pa.RecordBatchReader) -> None:
    """Table ``pem`` from rows ``pem_query`` gave elsewhere, in their order; ``index_pem`` next."""
    c.register("_pem_rows", rows)
    try:
        c.execute("CREATE OR REPLACE TABLE pem AS SELECT * FROM _pem_rows")
    finally:
        c.unregister("_pem_rows")


def index_pem(c: duckdb.DuckDBPyConnection, t0: float) -> dict:
    """Index table ``pem`` by key; its stats, timed from ``t0``."""
    c.execute("CREATE INDEX IF NOT EXISTS idx_pem_key ON pem(key)")
    n, k = c.execute("SELECT count(*), count(DISTINCT key) FROM pem").fetchone()
    return {"pairs": n, "keys": k, "seconds": round(time.time() - t0, 1)}


def load_coarse_types(c: duckdb.DuckDBPyConnection, parquet: str | Path, prefix: str) -> dict:
    """Load (qid, coarse) with coarse in PER/LOC/ORG/MISC into table ``coarse``."""
    c.execute(f"""
        CREATE OR REPLACE TABLE coarse AS
        SELECT e.id AS entity, any_value(t.coarse) AS coarse
        FROM read_parquet({sql_str(Path(parquet).as_posix())}) t
        JOIN entities e ON e.uri = {sql_str(prefix)} || t.qid
        WHERE t.coarse IN ('PER', 'LOC', 'ORG', 'MISC') GROUP BY e.id""")  # noqa: S608 (constants and sql_str literals)
    return dict(c.execute("SELECT coarse, count(*) FROM coarse GROUP BY ALL").fetchall())


@contextlib.contextmanager
def rust_staged(kb_path: str, files: Sequence[str | Path]) -> Iterator[str]:
    """SELECT (s, p, o, is_lit) over ``files`` staged to Parquet by ``nt_stream`` beside the KB."""
    from lince.kb.nt_stream import write_parquet

    where, prefix = None, ".nt-stage-"
    if kb_path != ":memory:":
        where, prefix = Path(kb_path).parent, f".{Path(kb_path).name}.nt-stage-"
        # Left by a killed ingest of this KB (several GB for a full dump); DuckDB's write
        # lock on the KB file means no live ingest owns them.
        for stale in where.glob(glob.escape(prefix) + "*"):
            shutil.rmtree(stale, ignore_errors=True)
    with tempfile.TemporaryDirectory(dir=where, prefix=prefix) as tmp:
        staged = Path(tmp) / "triples.parquet"
        write_parquet(files, staged)
        yield f"SELECT s, p, o, is_lit FROM read_parquet({sql_str(staged.as_posix())})"  # noqa: S608 (sql_str literal)
