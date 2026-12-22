"""A source's predicates -> the KB's canonical ones: one mapping for ingest and for deltas."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable
from dataclasses import dataclass

from lince.core.text import sql_str
from lince.kb.schema import DISAMB, RDF_TYPE, RDFS_LABEL, REDIRECT, SKOS_ALT, Config, scalar

Uris = tuple[str, ...]


@dataclass(frozen=True)
class PredicateMap:
    """``predicates`` and ``language`` of a project config, as the KB applies them."""

    label: Uris = (RDFS_LABEL,)
    alias: Uris = (SKOS_ALT,)
    description: Uris = ()
    type: Uris = (RDF_TYPE,)
    subclass: Uris = ()
    redirect: Uris = ()
    disambiguation: Uris = ()
    exclude: Uris = ()
    language: str | None = None


def sql_values(values: Iterable[str]) -> str:
    return ", ".join(sql_str(v) for v in values) or "''"


def lang_ok(lang: str | None) -> str:
    """SQL predicate keeping literals in ``lang`` (or a regional variant) and untagged ones."""
    if not lang:
        return "TRUE"
    tag = lang.lower()
    return (
        f"(lang IS NULL OR lower(lang) = {sql_str(tag)} OR lower(lang) LIKE {sql_str(tag + '-%')})"
    )


def rename_sql(m: PredicateMap) -> str:
    q = sql_values
    return (
        f"CASE WHEN p IN ({q(m.label)}) THEN '{RDFS_LABEL}' WHEN p IN ({q(m.alias)}) THEN '{SKOS_ALT}' "
        f"WHEN p IN ({q(m.type + m.subclass)}) THEN '{RDF_TYPE}' "
        f"WHEN p IN ({q(m.redirect)}) THEN '{REDIRECT}' WHEN p IN ({q(m.disambiguation)}) THEN '{DISAMB}' "
        f"ELSE p END"
    )


def canonical_sql(m: PredicateMap, rel: str, keep_descriptions: bool = False) -> str:
    """``rel`` (s, p, o, is_lit, lang) -> the (s, p, o, is_lit) the KB stores: predicates renamed,
    excluded predicates, other-language text and non-text literals dropped.

    ``keep_descriptions`` keeps description literals (in the language) for a delta, which
    records them per version; ingest reads them from the source triples instead."""
    q = sql_values
    textual = m.label + m.alias + m.description
    dropped = m.exclude + (() if keep_descriptions else m.description)
    return f"""
        SELECT s, {rename_sql(m)} AS p, o, is_lit FROM {rel}
        WHERE p NOT IN ({q(dropped)})
          AND (NOT is_lit OR p NOT IN ({q(textual)}) OR {lang_ok(m.language)})
          AND NOT (is_lit AND p NOT IN ({q(textual)}))   -- other literals (dates, numbers) are not used
          AND NOT (NOT is_lit AND p IN ({q(m.label + m.alias)}))
    """  # noqa: S608 (constants and sql_str literals)


def removal_sql(m: PredicateMap, rel: str) -> str:
    """Removed triples: renamed like ``canonical_sql``. Text in another language is dropped
    because labels match without a language: removing ``"Madrid"@en`` would delete the stored
    ``"Madrid"@pt``."""
    textual = m.label + m.alias + m.description
    return f"""
        SELECT s, {rename_sql(m)} AS p, o, is_lit FROM {rel}
        WHERE NOT is_lit OR p NOT IN ({sql_values(textual)}) OR {lang_ok(m.language)}
    """  # noqa: S608 (constants and sql_str literals)


def config_json(config: Config) -> str:
    return json.dumps(dataclasses.asdict(config), sort_keys=True)


def config_from_json(text: str) -> Config:
    d = json.loads(text)
    m = d["predicates"]
    pm = None
    if m is not None:
        uris = {k: tuple(v) for k, v in m.items() if k != "language"}
        pm = PredicateMap(**uris, language=m["language"])
    return Config(
        node_type=d["node_type"],
        edge_type=d["edge_type"],
        description_predicates=tuple(d["description_predicates"]),
        predicates=pm,
        alt_labels_from_redirects=d.get("alt_labels_from_redirects", False),
    )


def stored_config(con) -> Config | None:
    """The config the KB was ingested with: a caller passing the default ``Config()`` (a bare
    ``--kb`` path) still gets the project's namespaces and predicate mapping."""
    if not scalar(con, "SELECT count(*) FROM duckdb_tables() WHERE table_name = 'kb_meta'"):
        return None
    row = con.execute("SELECT value FROM kb_meta WHERE key = 'config'").fetchone()
    return None if row is None else config_from_json(row[0])
