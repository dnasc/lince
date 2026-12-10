"""A project's source triples: RDF files or a SQL query -> ``work/triples.parquet`` -> KB rows."""

from __future__ import annotations

import glob
from collections.abc import Iterable, Sequence
from pathlib import Path

from lince.core.text import sql_str
from lince.kb.schema import DISAMB, RDF_TYPE, RDFS_LABEL, REDIRECT, SKOS_ALT
from lince.project.config import ConfigError, KbSource, ProjectConfig

RDF_SYNTAXES = {
    ".ttl": "turtle",
    ".turtle": "turtle",
    ".n3": "n3",
    ".rdf": "xml",
    ".xml": "xml",
    ".jsonld": "json-ld",
    ".json": "json-ld",
    ".trig": "trig",
    ".nq": "nquads",
}


def file_id(path: Path) -> dict:
    st = path.stat()
    out = {"path": str(path), "bytes": st.st_size}
    if st.st_size <= 256 << 20:
        from lince.artefacts.build import sha256_file

        out["sha256"] = sha256_file(path)
    else:
        out["mtime"] = int(st.st_mtime)
    return out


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


def expand_files(patterns: Sequence[str], base: Path) -> list[Path]:
    out: list[Path] = []
    for pat in patterns:
        p = pat if Path(pat).is_absolute() else str(base / pat)
        hits = sorted(glob.glob(p, recursive=True))
        if not hits:
            raise ConfigError(f"kb.files: nothing matches {pat!r} (looked in {base})")
        out += [Path(h) for h in hits]
    return out


def to_ntriples(files: list[Path], work: Path) -> list[str | Path]:
    """N-Triples pass through; Turtle and other RDF syntaxes are converted with rdflib (small KGs)."""
    out: list[str | Path] = []
    for f in files:
        if f.name.lower().endswith((".nt", ".nt.gz")):
            out.append(f)
            continue
        from rdflib import Graph

        fmt = RDF_SYNTAXES.get(f.suffix.lower())
        if fmt is None:
            raise ConfigError(f"{f}: unknown RDF syntax; use .nt, .ttl, .rdf, .jsonld ...")
        g = Graph()
        g.parse(str(f), format=fmt)
        dst = work / "converted" / (f.name + ".nt")
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(g.serialize(format="nt11"), encoding="utf-8")
        out.append(dst)
    return out


def stage_triples(src: KbSource, files: list[Path], work: Path) -> tuple[Path, int]:
    """Write the source triples to ``work/triples.parquet`` as (s, p, o, is_lit, lang); returns
    the file and its row count."""
    import duckdb

    triples = work / "triples.parquet"
    con = duckdb.connect()
    try:
        if src.source == "ntriples":
            from lince.kb.adapters import ntriples_with_lang

            nts = to_ntriples(files, work)
            con.execute(
                f"COPY ({ntriples_with_lang(nts)}) TO {sql_str(triples.as_posix())} (FORMAT parquet)"
            )
        else:
            _copy_sql_source(con, src, triples)
        n = con.execute(
            f"SELECT count(*) FROM read_parquet({sql_str(triples.as_posix())})"  # noqa: S608 (constants and sql_str literals)
        ).fetchone()
    finally:
        con.close()
    return triples, n[0] if n else 0


def _copy_sql_source(con, src: KbSource, triples: Path) -> None:
    for stmt in src.setup:
        con.execute(stmt)
    cols = {r[0].lower() for r in con.execute(f"DESCRIBE {src.sql}").fetchall()}
    missing = {"s", "p", "o", "is_lit"} - cols
    if missing:
        raise ConfigError(
            f"kb.sql must return columns s, p, o, is_lit [, lang]; missing {sorted(missing)}"
        )
    lang = "lang" if "lang" in cols else "NULL::VARCHAR AS lang"
    con.execute(
        f"COPY (SELECT s, p, o, CAST(is_lit AS BOOLEAN) AS is_lit, {lang} FROM ({src.sql})) "  # noqa: S608 (the project's own ingest SQL)
        f"TO {sql_str(triples.as_posix())} (FORMAT parquet)"
    )


def mapping_sql(cfg: ProjectConfig, triples: Path) -> str:
    """Source triples -> the (s, p, o, is_lit) relation the KB ingests: predicates renamed to the
    KB's canonical ones, excluded predicates and other-language labels dropped."""
    pr = cfg.predicates
    q = sql_values
    textual = pr.label + pr.alias + pr.description
    case = (
        f"CASE WHEN p IN ({q(pr.label)}) THEN '{RDFS_LABEL}' WHEN p IN ({q(pr.alias)}) THEN '{SKOS_ALT}' "
        f"WHEN p IN ({q(pr.type + pr.subclass)}) THEN '{RDF_TYPE}' "
        f"WHEN p IN ({q(pr.redirect)}) THEN '{REDIRECT}' WHEN p IN ({q(pr.disambiguation)}) THEN '{DISAMB}' "
        f"ELSE p END"
    )
    return f"""
        SELECT s, {case} AS p, o, is_lit FROM read_parquet({sql_str(triples.as_posix())})
        WHERE p NOT IN ({q(pr.exclude + pr.description)})
          AND (NOT is_lit OR p NOT IN ({q(textual)}) OR {lang_ok(cfg.language)})
          AND NOT (is_lit AND p NOT IN ({q(textual)}))   -- other literals (dates, numbers) are not used
          AND NOT (NOT is_lit AND p IN ({q(pr.label + pr.alias)}))
    """  # noqa: S608 (constants and sql_str literals)


def description_literals(triples: Path, predicates: Sequence[str], lang: str | None) -> list[tuple]:
    """(uri, text) per entity: the first of ``predicates`` that has a literal, longest text first."""
    import duckdb

    order = " ".join(f"WHEN p = {sql_str(p)} THEN {i}" for i, p in enumerate(predicates))
    return (
        duckdb.connect()
        .execute(f"""
        SELECT s, o FROM (SELECT s, o, row_number() OVER (PARTITION BY s ORDER BY CASE {order} END, length(o) DESC) r
                          FROM read_parquet({sql_str(triples.as_posix())}) WHERE is_lit AND p IN ({sql_values(predicates)}) AND {lang_ok(lang)}
                                AND length(trim(o)) > 0) WHERE r = 1""")  # noqa: S608 (constants and sql_str literals)
        .fetchall()
    )
