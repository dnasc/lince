"""SQL lookups over the KB tables: the reference the in-memory ``MemIndex`` must match."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import duckdb

from lince.core.text import domain_whitelist, sql_key, sql_tokens
from lince.kb.schema import TOKENS_SQL, TYPE_NONE, TYPE_OTHER, TYPE_WHITE


def search_exact(
    con: duckdb.DuckDBPyConnection, queries: Sequence[str], kind: int
) -> list[list[tuple[int, str]]]:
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
    res = con.execute(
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


def _token_plan(
    con: duckdb.DuckDBPyConnection, queries: Sequence[str], length_window: float | None
) -> tuple[list, list, list, list, list]:
    """Per answerable query: index, rarest token, all tokens, label length bounds."""
    qtoks = [sorted(set(sql_tokens(q))) for q in queries]
    all_toks = sorted({t for ts in qtoks for t in ts})
    qi_l, rare_l, toks_l, lo_l, hi_l = [], [], [], [], []
    if not all_toks:
        return qi_l, rare_l, toks_l, lo_l, hi_l
    df = dict(
        con.execute(
            "SELECT token, df FROM token_df WHERE token IN (SELECT unnest(?::VARCHAR[]))",
            [all_toks],
        ).fetchall()
    )
    for qi, (q, ts) in enumerate(zip(queries, qtoks, strict=True)):
        if not ts:
            continue
        lo, hi = 0, 1 << 30
        if length_window is not None:
            lo = int(len(q) * (1 - length_window))
            hi = int(len(q) * (1 + length_window)) + 1
        qi_l.append(qi)
        # A token introduced by a delta has no snapshot count. Probe its live postings.
        rare_l.append(min(ts, key=lambda t: df.get(t, 0)))
        toks_l.append(ts)
        lo_l.append(lo)
        hi_l.append(hi)
    return qi_l, rare_l, toks_l, lo_l, hi_l


def search_tokens(
    con: duckdb.DuckDBPyConnection,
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
    # one statement for all mentions: DuckDB's fixed per-query cost (~4-5 ms on a
    # 69M-row posting table) dominates single-mention lookups
    qi_l, rare_l, toks_l, lo_l, hi_l = _token_plan(con, queries, length_window)
    if not qi_l:
        return out
    res = con.execute(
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
            AND list_has_all({TOKENS_SQL.format(col="lt.label")}, q.toks)
        )
        SELECT qi, entity, label FROM hits WHERE r <= {limit} ORDER BY qi, r
    """,  # noqa: S608 (constants and sql_str literals)
        [qi_l, rare_l, toks_l, lo_l, hi_l, kind, sorted(set(rare_l))],
    ).fetchall()
    for qi, e, lab in res:
        out[qi].append((e, lab))
    return out


def entity_facts(
    con: duckdb.DuckDBPyConnection, ids: Iterable[int]
) -> dict[int, tuple[int, bool, int]]:
    """id -> (redirect target or itself, is disambiguation page, type flag)."""
    ids = sorted({int(i) for i in ids})
    if not ids:
        return {}
    # one round trip: redirects (0), disambiguation pages (1), types (2)
    rows = con.execute(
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


def prior(
    con: duckdb.DuckDBPyConnection, queries: Sequence[str], k: int
) -> list[list[tuple[int, float]]]:
    keys = [sql_key(q) for q in queries]
    out: list[list[tuple[int, float]]] = [[] for _ in queries]
    wanted = sorted({x for x in keys if x})
    if not wanted:
        return out
    by_key: dict[str, list[tuple[int, float]]] = {}
    for key, e, p in con.execute(
        "SELECT key, entity, p FROM pem WHERE key IN (SELECT unnest(?::VARCHAR[])) "
        "ORDER BY key, p DESC, entity",
        [wanted],
    ).fetchall():
        by_key.setdefault(key, []).append((e, p))
    return [by_key.get(x, [])[:k] for x in keys]


def prior_evidence(
    con: duckdb.DuckDBPyConnection, queries: Sequence[str], p_min: float
) -> list[float]:
    """Per mention string, the largest ``count`` among its ``pem`` entries with p >= ``p_min``."""
    keys = [sql_key(q) for q in queries]
    wanted = sorted({x for x in keys if x})
    if not wanted:
        return [0.0] * len(queries)
    best = dict(
        con.execute(
            "SELECT key, max(count) FROM pem WHERE key IN (SELECT unnest(?::VARCHAR[])) "
            "AND p >= ? GROUP BY key",
            [wanted, p_min],
        ).fetchall()
    )
    return [float(best.get(x, 0.0)) for x in keys]


def uris(con: duckdb.DuckDBPyConnection, ids: Iterable[int]) -> dict[int, str]:
    ids = sorted({int(i) for i in ids})
    if not ids:
        return {}
    return dict(
        con.execute(
            "SELECT id, uri FROM entities WHERE id IN (SELECT unnest(?::INTEGER[]))", [ids]
        ).fetchall()
    )
