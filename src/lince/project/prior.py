"""Mention prior p(e|m) from alias counts plus an annotated corpus (editorial links, tags).

``p(e|m) = (corpus_count(m, e) + alias_weight * (1 + log1p(in_degree(e))) * [m is a label of e])
/ sum over e'`` per normalised mention key. The alias term gives every label and alias of the KB
a small prior (more popular entities first) so unseen surface forms still rank sensibly; each
corpus observation outweighs it. The result is loaded into the KB table ``pem`` through
``KnowledgeBase.load_pem`` (full URIs, no Wikidata prefix).

The merge runs in DuckDB, since the alias part has one row per distinct label and entity (24M
on Wikidata5M). Keys are ``labels.key`` (``KEY_SQL``), the key that ``load_pem`` stores and that
queries compute with ``sql_key``; compatibility characters ("ﬁ", "²", fullwidth forms) keep
their own key. The representative surface of a key is
the one with the largest summed count (rounded to 1e-9, so a parallel sum cannot break a tie),
ties broken by the smallest string.
"""

from __future__ import annotations

import contextlib
import tempfile
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa

from lince.core.document import Document
from lince.core.text import sql_str
from lince.kb.ingest import index_pem, pem_query, store_pem
from lince.kb.limits import BATCH, MEMORY_LIMIT, Bounded, bounded
from lince.kb.schema import KEY_SQL
from lince.kb.store import KnowledgeBase

# in the prior directory while training holds a cross-fitting fold prior in the KB's pem table
FOLD_PRIOR_MARKER = "fold.active"


def write_aliases(b: Bounded, weight: float, path: str | Path) -> int:
    """Parquet (key, surface, uri, n): every label / alias of the KB with its pseudo-count."""
    deg = b.kb.in_degree()
    w = weight * (1.0 + np.log1p(deg.astype(np.float64)))
    b.con.register("prior_deg", pa.table({"entity": np.arange(len(w), dtype=np.int32), "n": w}))
    b.stream("labels", "SELECT key, label, entity FROM labels")
    b.stream("entities", "SELECT id, uri FROM entities")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return b.con.execute(f"""
        COPY (
          SELECT l.key, l.label AS surface, e.uri, any_value(d.n) AS n
          FROM labels l JOIN entities e ON e.id = l.entity JOIN prior_deg d ON d.entity = l.entity
          WHERE {weight} > 0
          GROUP BY l.key, l.label, e.uri
        ) TO {sql_str(Path(path).as_posix())} (FORMAT parquet)
    """).fetchall()[0][0]  # noqa: S608 (a float and a sql_str literal)


def corpus_counts(docs: Iterable[Document]) -> Counter:
    """(surface, entity URI) -> number of linked mentions; NIL mentions are skipped."""
    c: Counter = Counter()
    for d in docs:
        for m in d.mentions:
            if m.gold:
                c[(m.surface, m.gold)] += 1
    return c


def write_prior(b: Bounded, aliases: str | Path, corpus: Counter, path: str | Path) -> int:
    """Parquet (mention, qid = full entity URI, count), one representative mention per key."""
    rows = pa.table(
        {
            "surface": pa.array([s for s, _ in corpus], pa.string()),
            "uri": pa.array([u for _, u in corpus], pa.string()),
            "n": pa.array(list(corpus.values()), pa.float64()),
        }
    )
    b.con.register("prior_corpus", rows)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return b.con.execute(f"""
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


def _load(
    kb: KnowledgeBase, docs: Iterable[Document], path: Path, aliases: Path, memory_limit: str
) -> dict:
    cc = corpus_counts(docs)
    t0 = time.time()
    with bounded(kb, memory_limit, path.parent) as b:
        n = write_prior(b, aliases, cc, path)
        b.stream("entities", "SELECT id, uri FROM entities")
        rows = b.con.sql(pem_query(b.con, path, 0, "")).to_arrow_reader(BATCH)
        cur = kb.con.cursor()
        try:
            store_pem(cur, rows)
        finally:
            cur.close()
    # after the bounded instance is gone: the ART index cannot spill, so a bound only fails it
    out = index_pem(kb.con, t0)
    out.update(rows=n, corpus_mentions=int(sum(cc.values())))
    return out


def load_prior(
    kb: KnowledgeBase,
    docs: Iterable[Document],
    path: str | Path,
    alias_weight: float = 0.1,
    memory_limit: str = MEMORY_LIMIT,
) -> dict:
    """Build the merged prior from ``docs`` and load it into ``kb``, the merge on ``Bounded``
    instances under ``memory_limit``.

    Returns the ``load_pem`` stats plus the number of linked mentions that went in. The in-memory
    index must be reloaded afterwards (``kb.load_index(cache=None)``).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".aliases") as tmp:
        aliases = Path(tmp) / "aliases.parquet"
        with bounded(kb, memory_limit, path.parent) as b:
            write_aliases(b, alias_weight, aliases)
        return _load(kb, docs, path, aliases, memory_limit) | {"alias_weight": alias_weight}


def fold_priors(
    kb: KnowledgeBase, doc_sets: Iterable[list[Document]], path: Path, alias_weight: float
) -> Iterator[dict]:
    """``load_prior`` for each document set in turn, with the alias part computed once."""
    aliases = path.with_name(f".{path.stem}_aliases.parquet")
    try:
        with bounded(kb, tmp_dir=path.parent) as b:
            write_aliases(b, alias_weight, aliases)
        for docs in doc_sets:
            yield _load(kb, docs, path, aliases, MEMORY_LIMIT) | {"alias_weight": alias_weight}
    finally:
        aliases.unlink(missing_ok=True)


def restore_full_prior(kb: KnowledgeBase, prior_dir: Path) -> None:
    kb.load_pem(prior_dir / "prior.parquet", prefix="")
    (prior_dir / FOLD_PRIOR_MARKER).unlink(missing_ok=True)


@contextlib.contextmanager
def full_prior_after(kb: KnowledgeBase, prior_dir: Path) -> Iterator[None]:
    """Fold priors may replace the KB's ``pem`` inside; the full prior is back on the way out,
    also after an exception. A killed process cannot run that, so the marker stays behind:
    ``Project.kb`` restores the full prior on the next writable open and refuses a read-only one
    (serving) until then."""
    (prior_dir / FOLD_PRIOR_MARKER).touch()
    try:
        yield
    finally:
        restore_full_prior(kb, prior_dir)
        kb.load_index(cache=None)
