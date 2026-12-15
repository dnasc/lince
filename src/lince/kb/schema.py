"""KB tables, vocabulary URIs, shared SQL fragments, ``Config`` and the DuckDB connection."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import duckdb

if TYPE_CHECKING:
    from lince.kb.mapping import PredicateMap

RDFS_LABEL = "http://www.w3.org/2000/01/rdf-schema#label"
SKOS_ALT = "http://www.w3.org/2004/02/skos/core#altLabel"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
REDIRECT = "http://dbpedia.org/ontology/wikiPageRedirects"
DISAMB = "http://dbpedia.org/ontology/wikiPageDisambiguates"

LABEL, ALT = 0, 1
TYPE_NONE, TYPE_WHITE, TYPE_OTHER = 0, 1, 2

# N-Triples line -> (s, p, o, is_literal). Literal escapes are JSON-compatible,
# so json_extract_string decodes them in bulk (\uXXXX, \", \\, \n, \t).
PARSE_NT = r"""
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

# PARSE_NT plus the literal's language tag, so a mapping can keep only the configured language.
PARSE_NT_LANG = r"""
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
       NOT (t.o LIKE '<%') AS is_lit,
       nullif(regexp_extract(t.o, '"@([A-Za-z0-9-]+)\s*$', 1), '') AS lang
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
CREATE TABLE IF NOT EXISTS kb_meta (key VARCHAR PRIMARY KEY, value VARCHAR);
"""
# Files created before the batch_id column existed: added on the first read-write open.
MIGRATIONS = (
    "ALTER TABLE versions ADD COLUMN IF NOT EXISTS batch_id VARCHAR",
    "ALTER TABLE versions ADD COLUMN IF NOT EXISTS refreshed VARCHAR",
)

# Lucene LiteralAnalyzer equivalent inside DuckDB: letters only, lower-cased, accents stripped.
TOKENS_SQL = r"regexp_split_to_array(strip_accents(lower({col})), '[^\p{{L}}]+')"
# Exact-match key: accents stripped, lower-cased, only letters and digits (see text.label_key).
KEY_SQL = r"regexp_replace(lower(strip_accents({col})), '[^\p{{L}}\p{{N}}]+', '', 'g')"


@dataclass(frozen=True)
class Config:
    node_type: str = "http://dbpedia.org/resource/"
    edge_type: str = "http://dbpedia.org/ontology/"
    description_predicates: tuple[str, ...] = ()  # literals kept per version for dense refresh
    # Set when ingest renamed or filtered predicates: deltas apply the same mapping. None: as is.
    predicates: PredicateMap | None = None
    # The rdfs:label of each redirect and disambiguation page is also an altLabel of the page it
    # points to, at ingest and in deltas: the DBpedia dumps carry no surface forms of their own
    # (decisions.md, 2026-12-14, "The DBpedia profile needs derived altLabels ...").
    alt_labels_from_redirects: bool = False


def connect(path: str, read_only: bool, lock_timeout: float = 0.0) -> duckdb.DuckDBPyConnection:
    """DuckDB allows one read-write process or many read-only ones; retry while another holds it."""
    deadline = time.monotonic() + lock_timeout
    while True:
        try:
            return duckdb.connect(path, read_only=read_only)
        except duckdb.IOException as exc:
            if "lock" not in str(exc).lower() or time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def scalar(con, sql: str):
    return con.execute(sql).fetchone()[0]
