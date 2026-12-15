"""Source adapters: SQL that turns a dataset into the (s, p, o, is_lit) relation."""

from __future__ import annotations

from pathlib import Path

from lince.core.text import sql_list, sql_str
from lince.kb.mapping import PredicateMap
from lince.kb.schema import PARSE_NT_LANG
from lince.kb.store import RDF_TYPE, RDFS_LABEL, Config

WD = "http://www.wikidata.org/entity/"
WDT = "http://www.wikidata.org/prop/direct/"
# instance-of / subclass-of are type facts, not relations (AGDISTIS keeps rdf:type out of the graph)
TYPE_PROPS = ("P31", "P279")
WIKIDATA = Config(
    node_type=WD,
    edge_type=WDT,
    predicates=PredicateMap(type=(RDF_TYPE, *(WDT + p for p in TYPE_PROPS))),
)


def wikidata5m(alias_file: str | Path, triples_files: list[str | Path]) -> str:
    """Wikidata5M: ``Qid<TAB>label<TAB>alias…`` and ``Qh<TAB>Pr<TAB>Qt`` files.

    Every alias becomes ``rdfs:label``: the alias order in Wikidata5M is not
    canonical (Q47551 "Titian" lists "ditiano" first). Run the disambiguator
    with ``Settings(fuzzy_kind=LABEL)`` so the fuzzy second pass reads the
    same aliases.
    """
    trip = sql_list(triples_files)
    alias = sql_str(Path(alias_file).as_posix())
    types = ", ".join(f"'{p}'" for p in TYPE_PROPS)
    return f"""
    WITH al AS (
      SELECT split_part(line, chr(9), 1) AS q,
             string_split(line, chr(9))[2:] AS names
      FROM read_csv({alias}, columns={{'line': 'VARCHAR'}}, delim=chr(1)||chr(2)||chr(3)||chr(4), header=false,
                    quote='', escape='', auto_detect=false, max_line_size=16000000)
    ), names AS (
      SELECT q, unnest(list_distinct(names)) AS name FROM al
    ), tr AS (
      SELECT * FROM read_csv({trip}, columns={{'h': 'VARCHAR', 'r': 'VARCHAR', 't': 'VARCHAR'}},
                             delim='\\t', header=false, quote='', escape='', auto_detect=false)
    )
    SELECT '{WD}' || q AS s, '{RDFS_LABEL}' AS p, name AS o, true AS is_lit
    FROM names WHERE name <> '' AND length(name) <= 100  -- drops wiki-maintenance junk aliases
    UNION ALL
    SELECT '{WD}' || h, CASE WHEN r IN ({types}) THEN '{RDF_TYPE}' ELSE '{WDT}' || r END,
           '{WD}' || t, false
    FROM tr
    """  # noqa: S608 (constants and sql_str literals)


# The DBpedia profile (classic, AGDISTIS-equivalent): namespaces as ``Config()``, plus the
# altLabels derived from redirect and disambiguation pages.
DBPEDIA = Config(alt_labels_from_redirects=True)
# Per-language dump files of a DBpedia release (2016-10 ``core-i18n/en``). The transitive types
# carry the whitelisted superclasses (dbo:Organisation ...); ``instance_types`` alone holds only
# the most specific class. KORE50 HITS 0.264 with both derived inputs, 0.090 without the
# transitive types (docs/spikes/2026-12-14-dbpedia-full-dump.md).
DBPEDIA_DUMPS = (
    "labels",
    "redirects",
    "disambiguations",
    "instance_types",
    "instance_types_transitive",
    "mappingbased_objects",
)


def dbpedia_files(folder: str | Path, lang: str = "en") -> list[Path]:
    """The ``DBPEDIA_DUMPS`` files of ``lang`` in ``folder``, as N-Triples (``.nt``, ``.ttl``,
    either one gzipped). Ingest them with ``DBPEDIA`` as the KB config."""
    root = Path(folder)
    out, missing = [], []
    for name in DBPEDIA_DUMPS:
        stem = f"{name}_{lang}"
        hits = [root / (stem + ext) for ext in (".nt.gz", ".nt", ".ttl.gz", ".ttl")]
        found = [h for h in hits if h.is_file()]
        if found:
            out.append(found[0])
        else:
            missing.append(stem)
    if missing:
        raise FileNotFoundError(
            f"{root}: missing {', '.join(missing)} (.nt[.gz] or .ttl[.gz]; recompress .bz2 to gzip)"
        )
    return out


def ntriples_with_lang(files: list[str | Path]) -> str:
    """N-Triples (gzip ok) as ``(s, p, o, is_lit, lang)``: like ``kb.schema.PARSE_NT`` plus the language tag.

    Used by ``project/sources.py`` so a build can keep only labels in the configured language.
    """
    return PARSE_NT_LANG.format(src=sql_list(files))
