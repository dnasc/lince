"""Source adapters: SQL that turns a dataset into the (s, p, o, is_lit) relation."""

from __future__ import annotations

from pathlib import Path

from .kb import RDF_TYPE, RDFS_LABEL, Config

WD = "http://www.wikidata.org/entity/"
WDT = "http://www.wikidata.org/prop/direct/"
WIKIDATA = Config(node_type=WD, edge_type=WDT)
# instance-of / subclass-of are type facts, not relations (AGDISTIS keeps rdf:type out of the graph)
TYPE_PROPS = ("P31", "P279")


def wikidata5m(alias_file: str | Path, triples_files: list[str | Path]) -> str:
    """Wikidata5M: ``Qid<TAB>label<TAB>alias…`` and ``Qh<TAB>Pr<TAB>Qt`` files.

    Every alias becomes ``rdfs:label``: the alias order in Wikidata5M is not
    canonical (Q47551 "Titian" lists "ditiano" first). Run the disambiguator
    with ``Settings(fuzzy_kind=LABEL)`` so the fuzzy second pass reads the
    same aliases.
    """
    trip = "[" + ", ".join(f"'{Path(f).as_posix()}'" for f in triples_files) + "]"
    alias = Path(alias_file).as_posix()
    types = ", ".join(f"'{p}'" for p in TYPE_PROPS)
    return f"""
    WITH al AS (
      SELECT split_part(line, chr(9), 1) AS q,
             string_split(line, chr(9))[2:] AS names
      FROM read_csv('{alias}', columns={{'line': 'VARCHAR'}}, delim=chr(1)||chr(2)||chr(3)||chr(4), header=false,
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
    """
