"""Mention prior p(e|m) from alias counts plus an annotated corpus (editorial links, tags).

``p(e|m) = (corpus_count(m, e) + alias_weight * (1 + log1p(in_degree(e))) * [m is a label of e])
/ sum over e'`` per normalised mention key. The alias term gives every label and alias of the KB
a small prior (more popular entities first) so unseen surface forms still rank sensibly; each
corpus observation outweighs it. The result is loaded into the KB table ``pem`` through
``KnowledgeBase.load_pem`` (full URIs, no Wikidata prefix).

The merge runs in DuckDB, since the alias part has one row per distinct label and entity (24M
on Wikidata5M). Keys are ``labels.key`` (``KEY_SQL``), the key that ``load_pem`` stores and that
queries compute with ``sql_key``; ``label_key`` (NFKD) also folds compatibility characters
("ﬁ", "²", fullwidth forms), which these keys keep apart. The representative surface of a key is
the one with the largest summed count (rounded to 1e-9, so a parallel sum cannot break a tie),
ties broken by the smallest string.
"""

from __future__ import annotations

import tempfile
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyarrow as pa

from lince.core.document import Document
from lince.core.text import sql_str
from lince.kb.schema import KEY_SQL
from lince.kb.store import KnowledgeBase

# DuckDB defaults to 80% of RAM and every core, enough to push the 16 GB machine into swap next
# to a loaded KB; at 5M labels RSS ran up to 1.4 GiB over a 5GB limit (synth_scale.md, Prior).
MEMORY_LIMIT = "4GB"
THREADS = 2


def _midpoint(shown: str) -> str:
    """DuckDB shows the limit truncated to one decimal ("2.7 GiB" for 3GB): restore the middle of
    that step, so repeated save and restore does not shrink it."""
    num, unit = shown.split()
    return f"{float(num) + 0.05:.2f}{unit}" if unit != "bytes" else num


@contextmanager
def bounded(kb: KnowledgeBase, memory_limit: str = MEMORY_LIMIT) -> Iterator[None]:
    """Run with ``memory_limit`` and ``THREADS`` set on the KB connection, then restore both."""
    con = kb.con
    old = con.execute(
        "SELECT current_setting('memory_limit'), current_setting('threads')"
    ).fetchall()[0]
    con.execute("SET memory_limit = ?", [memory_limit])
    con.execute(f"SET threads = {THREADS}")
    try:
        yield
    finally:
        con.execute("SET memory_limit = ?", [_midpoint(old[0])])
        con.execute(f"SET threads = {int(old[1])}")


def write_aliases(kb: KnowledgeBase, weight: float, path: str | Path) -> int:
    """Parquet (key, surface, uri, n): every label / alias of the KB with its pseudo-count."""
    con = kb.con.cursor()
    deg = kb.in_degree()
    w = weight * (1.0 + np.log1p(deg.astype(np.float64)))
    con.register("prior_deg", pa.table({"entity": np.arange(len(w), dtype=np.int32), "n": w}))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        return con.execute(f"""
            COPY (
              SELECT l.key, l.label AS surface, e.uri, any_value(d.n) AS n
              FROM labels l JOIN entities e ON e.id = l.entity JOIN prior_deg d ON d.entity = l.entity
              WHERE {weight} > 0
              GROUP BY l.key, l.label, e.uri
            ) TO {sql_str(Path(path).as_posix())} (FORMAT parquet)
        """).fetchall()[0][0]  # noqa: S608 (a float and a sql_str literal)
    finally:
        con.close()


def corpus_counts(docs: Iterable[Document]) -> Counter:
    """(surface, entity URI) -> number of linked mentions; NIL mentions are skipped."""
    c: Counter = Counter()
    for d in docs:
        for m in d.mentions:
            if m.gold:
                c[(m.surface, m.gold)] += 1
    return c


def write_prior(kb: KnowledgeBase, aliases: str | Path, corpus: Counter, path: str | Path) -> int:
    """Parquet (mention, qid = full entity URI, count), one representative mention per key."""
    con = kb.con.cursor()
    rows = pa.table(
        {
            "surface": pa.array([s for s, _ in corpus], pa.string()),
            "uri": pa.array([u for _, u in corpus], pa.string()),
            "n": pa.array(list(corpus.values()), pa.float64()),
        }
    )
    con.register("prior_corpus", rows)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        return con.execute(f"""
            COPY (
              WITH parts AS (
                SELECT key, surface, uri, n, 0 AS part
                FROM read_parquet({sql_str(Path(aliases).as_posix())})
                UNION ALL
                SELECT {KEY_SQL.format(col="surface")}, surface, uri, n, 1 FROM prior_corpus
              ), canon AS (
                SELECT key, first(surface ORDER BY n DESC, surface) AS mention FROM (
                  SELECT key, surface, round(sum(n), 9) AS n
                  FROM parts WHERE key <> '' GROUP BY key, surface)
                GROUP BY key
              ), by_part AS (  -- aliases summed first, then the corpus counts
                SELECT key, uri, part, sum(n) AS n FROM parts WHERE key <> '' GROUP BY key, uri, part
              )
              SELECT canon.mention, b.uri AS qid, sum(b.n ORDER BY b.part) AS count
              FROM by_part b JOIN canon USING (key)
              GROUP BY b.key, canon.mention, b.uri
              ORDER BY b.key, b.uri
            ) TO {sql_str(Path(path).as_posix())} (FORMAT parquet)
        """).fetchall()[0][0]  # noqa: S608 (constants and sql_str literals)
    finally:
        con.close()


def _load(
    kb: KnowledgeBase, docs: Iterable[Document], path: Path, alias_weight: float, aliases: Path
) -> dict:
    cc = corpus_counts(docs)
    n = write_prior(kb, aliases, cc, path)
    out = kb.load_pem(path, prefix="")
    out.update(rows=n, corpus_mentions=int(sum(cc.values())), alias_weight=alias_weight)
    return out


def load_prior(
    kb: KnowledgeBase,
    docs: Iterable[Document],
    path: str | Path,
    alias_weight: float = 0.1,
    memory_limit: str = MEMORY_LIMIT,
) -> dict:
    """Build the merged prior from ``docs`` and load it into ``kb``, under ``memory_limit``.

    Returns the ``load_pem`` stats plus the number of linked mentions that went in. The in-memory
    index must be reloaded afterwards (``kb.load_index(cache=None)``).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        bounded(kb, memory_limit),
        tempfile.TemporaryDirectory(dir=path.parent, prefix=".aliases") as tmp,
    ):
        aliases = Path(tmp) / "aliases.parquet"
        write_aliases(kb, alias_weight, aliases)
        return _load(kb, docs, path, alias_weight, aliases)


def fold_priors(
    kb: KnowledgeBase, doc_sets: Iterable[list[Document]], path: Path, alias_weight: float
) -> Iterator[dict]:
    """``load_prior`` for each document set in turn, with the alias part computed once."""
    aliases = path.with_name(f".{path.stem}_aliases.parquet")
    try:
        with bounded(kb):
            write_aliases(kb, alias_weight, aliases)
        for docs in doc_sets:
            with bounded(kb):
                out = _load(kb, docs, path, alias_weight, aliases)
            yield out
    finally:
        aliases.unlink(missing_ok=True)
