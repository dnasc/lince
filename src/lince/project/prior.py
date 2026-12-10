"""Mention prior p(e|m) from alias counts plus an annotated corpus (editorial links, tags).

``p(e|m) = (corpus_count(m, e) + alias_weight * (1 + log1p(in_degree(e))) * [m is a label of e])
/ sum over e'`` per normalised mention key. The alias term gives every label and alias of the KB
a small prior (more popular entities first) so unseen surface forms still rank sensibly; each
corpus observation outweighs it. The result is loaded into the KB table ``pem`` through
``KnowledgeBase.load_pem`` (full URIs, no Wikidata prefix).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from lince.core.document import Document
from lince.core.text import label_key
from lince.kb.store import KnowledgeBase


def alias_counts(kb: KnowledgeBase, weight: float = 0.1) -> dict[tuple[str, str], float]:
    """(label, entity URI) -> pseudo-count from every label / alias in the KB."""
    if weight <= 0:
        return {}
    deg = kb.in_degree()
    rows = (
        kb.con.cursor()
        .execute(
            "SELECT DISTINCT l.label, l.entity, e.uri FROM labels l JOIN entities e ON e.id = l.entity"
        )
        .fetchall()
    )
    return {(label, uri): weight * (1.0 + math.log1p(float(deg[ent]))) for label, ent, uri in rows}


def corpus_counts(docs: Iterable[Document]) -> Counter:
    """(surface, entity URI) -> number of linked mentions; NIL mentions are skipped."""
    c: Counter = Counter()
    for d in docs:
        for m in d.mentions:
            if m.gold:
                c[(m.surface, m.gold)] += 1
    return c


def merge(*parts: dict[tuple[str, str], float]) -> dict[str, dict[str, float]]:
    """Sum counts by normalised key; returns key -> {"mention": representative surface, uri: count}."""
    keys: dict[str, str] = {}  # key -> representative surface (the most frequent / first seen)
    freq: dict[str, Counter] = defaultdict(Counter)
    tot: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for part in parts:
        for (surface, uri), n in part.items():
            k = label_key(surface)
            if not k:
                continue
            tot[k][uri] += n
            freq[k][surface] += n
    for k, f in freq.items():
        keys[k] = f.most_common(1)[0][0]
    return {k: {"mention": keys[k], **tot[k]} for k in tot}


def write_prior(counts: dict[str, dict[str, float]], path: str | Path) -> int:
    """parquet (mention, qid = full entity URI, count); one raw mention per key."""
    m, q, c = [], [], []
    for entry in counts.values():
        mention = entry["mention"]
        for uri, n in entry.items():
            if uri != "mention":
                m.append(mention)
                q.append(uri)
                c.append(float(n))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"mention": m, "qid": q, "count": c}), path)
    return len(m)


def load_prior(
    kb: KnowledgeBase,
    docs: Iterable[Document],
    path: str | Path,
    alias_weight: float = 0.1,
    extra: dict | None = None,
) -> dict:
    """Build the merged prior from ``docs`` (+ ``extra`` counts) and load it into ``kb``.

    Returns the ``load_pem`` stats plus the number of linked mentions that went in. The in-memory
    index must be reloaded afterwards (``kb.load_index(cache=None)``).
    """
    cc = corpus_counts(docs)
    parts = [alias_counts(kb, alias_weight), dict(cc)]
    if extra:
        parts.append(extra)
    n = write_prior(merge(*parts), path)
    out = kb.load_pem(path, prefix="")
    out.update(rows=n, corpus_mentions=int(sum(cc.values())), alias_weight=alias_weight)
    return out
