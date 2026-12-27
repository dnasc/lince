"""Concise bounded description (CBD) index: a bag of tokens per entity, scored with BM25.

MAG's context index (Moussallem et al. 2017) matches the document's named entities against a text
of each candidate built from its own triples. Here that text is the entity's description (first
``desc_chars`` characters, as the dense index reads it) plus the shortest main label of each
out-neighbour. Tokens are the label index's (``kb.schema.TOKENS_SQL``), kept as DuckDB ``hash()``
values so queries need no vocabulary of strings.

Directory layout: ``vocab.npy`` (sorted uint64 token hashes), ``idf.npy`` (float32 per token id),
``indptr.npy`` (int64, entity id -> range), ``tok.npy`` (int32 token ids), ``tf.npy`` (uint8 term
counts, capped at 255), ``dl.npy`` (float32 tokens per entity) and ``card.json``.
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lince.artefacts.build import _merged_descriptions_sql
from lince.core.text import sql_str, sql_tokens
from lince.index.memindex import duck_hash
from lince.kb.publication import atomic_write
from lince.kb.schema import TOKENS_SQL
from lince.kb.store import KnowledgeBase

K1 = 1.2
B = 0.75
MIN_TOKEN_CHARS = 2
DESC_CHARS = 400  # what the dense index encodes
_FILES = ("vocab", "idf", "indptr", "tok", "tf", "dl")
_INDEXES: dict[str, CbdIndex] = {}
_LOCK = threading.Lock()


def _count_tokens(cur, kb: KnowledgeBase, descriptions: str | Path | None, key: str) -> None:
    """Temp table ``_cbd(id, h, tf)``: term counts of each entity's bag."""
    toks = TOKENS_SQL.format(col="text")
    cur.execute(f"""
        CREATE OR REPLACE TEMP TABLE _cbd AS
        WITH main AS (SELECT entity, arg_min(label, length(label)) AS label
                      FROM labels WHERE kind = 0 GROUP BY entity),
        {_merged_descriptions_sql(kb, descriptions, key)},
        nb AS (SELECT DISTINCT src, dst FROM edges WHERE src <> dst),
        docs AS (
            SELECT id, left(text, {DESC_CHARS}) AS text FROM merged WHERE text IS NOT NULL
            UNION ALL
            SELECT nb.src AS id, main.label AS text FROM nb JOIN main ON main.entity = nb.dst),
        t AS (SELECT id, unnest({toks}) AS tok FROM docs)
        SELECT id, hash(tok) AS h, count(*)::INTEGER AS tf FROM t
        WHERE length(tok) >= {MIN_TOKEN_CHARS} GROUP BY id, h""")  # noqa: S608 (constants and sql_str literals)


def _write_postings(cur, out: Path, hashes: np.ndarray, total: int) -> None:
    """``tok.npy`` and ``tf.npy`` streamed in entity order, so memory stays one batch wide."""
    tok = np.lib.format.open_memmap(out / "tok.npy.tmp", mode="w+", dtype=np.int32, shape=(total,))
    tf = np.lib.format.open_memmap(out / "tf.npy.tmp", mode="w+", dtype=np.uint8, shape=(total,))
    pos = 0
    for batch in cur.sql("SELECT id, h, tf FROM _cbd ORDER BY id").to_arrow_reader(1 << 22):
        h = batch.column("h").to_numpy().astype(np.uint64)
        n = len(h)
        tok[pos : pos + n] = np.searchsorted(hashes, h)
        tf[pos : pos + n] = np.minimum(batch.column("tf").to_numpy(), 255)
        pos += n
    tok.flush()
    tf.flush()
    del tok, tf
    for name in ("tok", "tf"):
        (out / f"{name}.npy.tmp").replace(out / f"{name}.npy")


def build_cbd(
    kb: KnowledgeBase,
    descriptions: str | Path | None,
    out: str | Path,
    key: str = "uri",
    memory_limit: str = "3GB",
) -> dict:
    """Write the CBD index of every entity of ``kb`` to ``out``; returns the card."""
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cur = kb.con.cursor()
    cur.execute(f"SET memory_limit = {sql_str(memory_limit)}")
    cur.execute("SET preserve_insertion_order = false")
    _count_tokens(cur, kb, descriptions, key)
    vocab = cur.sql("SELECT h, count(*) AS df FROM _cbd GROUP BY h ORDER BY h").fetchnumpy()
    hashes = vocab["h"].astype(np.uint64)
    df = vocab["df"].astype(np.float64)
    per = cur.sql("SELECT id, count(*) AS n, sum(tf) AS dl FROM _cbd GROUP BY id").fetchnumpy()
    n_rows = kb.n_entities() + 1
    counts = np.zeros(n_rows, dtype=np.int64)
    dl = np.zeros(n_rows, dtype=np.float32)
    counts[per["id"]] = per["n"]
    dl[per["id"]] = per["dl"]
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    n_docs = int((counts > 0).sum())
    idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
    total = int(indptr[-1])
    _write_postings(cur, out, hashes, total)
    cur.execute("DROP TABLE _cbd")
    for name, arr in (("vocab", hashes), ("idf", idf), ("indptr", indptr), ("dl", dl)):
        np.save(out / f"{name}.npy", arr)
    card = {
        "text": f"description (first {DESC_CHARS} chars) + shortest main label of each out-neighbour",
        "tokens": f"TOKENS_SQL, at least {MIN_TOKEN_CHARS} letters, DuckDB hash()",
        "bm25": {"k1": K1, "b": B, "avgdl": float(dl[counts > 0].mean()) if n_docs else 0.0},
        "entities_with_tokens": n_docs,
        "vocab": len(hashes),
        "postings": total,
        "rows": n_rows,
        "kb": {"path": str(kb.path), "fingerprint": kb.fingerprint()},
        "seconds": round(time.time() - t0, 1),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    atomic_write(out / "card.json", json.dumps(card, indent=1))
    return card


@dataclass
class CbdIndex:
    vocab: np.ndarray
    idf: np.ndarray
    indptr: np.ndarray
    tok: np.ndarray
    tf: np.ndarray
    dl: np.ndarray
    card: dict

    @classmethod
    def load(cls, path: str | Path) -> CbdIndex:
        key = str(Path(path).resolve())
        with _LOCK:
            if key not in _INDEXES:
                p = Path(path)
                arrays = {f: np.load(p / f"{f}.npy", mmap_mode="r") for f in _FILES}
                card = json.loads((p / "card.json").read_text())
                _INDEXES[key] = cls(**arrays, card=card)
            return _INDEXES[key]

    def token_ids(self, tokens: list[str]) -> np.ndarray:
        """Token id of each token, -1 when no entity has it."""
        if not tokens or not len(self.vocab):
            return np.full(len(tokens), -1, dtype=np.int64)
        h = duck_hash(tokens)
        pos = np.minimum(np.searchsorted(self.vocab, h), len(self.vocab) - 1)
        return np.where(self.vocab[pos] == h, pos, -1).astype(np.int64)

    def weights(self, ents: np.ndarray, tids: np.ndarray) -> np.ndarray:
        """BM25 term weight of each token id (columns) in each entity's bag (rows)."""
        out = np.zeros((len(ents), len(tids)))
        known = tids >= 0
        if not known.any():
            return out
        order = np.argsort(tids)
        q = tids[order]
        avgdl = self.card["bm25"]["avgdl"] or 1.0
        for r, e in enumerate(ents):
            lo, hi = self.indptr[e], self.indptr[e + 1]
            if lo == hi:
                continue
            t = np.asarray(self.tok[lo:hi])
            at = np.minimum(np.searchsorted(q, t), len(q) - 1)
            hit = q[at] == t
            if not hit.any():
                continue
            f = np.asarray(self.tf[lo:hi][hit], dtype=np.float64)
            norm = K1 * (1 - B + B * float(self.dl[e]) / avgdl)
            w = self.idf[t[hit]] * f * (K1 + 1) / (f + norm)
            cols = order[at[hit]]
            out[r, cols] = w
        return out


def query_counts(surfaces: list[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Tokens of the document's mentions and, per mention, the counts of the OTHER surfaces' tokens.

    Each distinct surface (by its tokens) counts once; a mention's own surface is left out, so the
    score measures the context and not the name. Returns (tokens, per-mention query counts
    (mentions x tokens), the mentions' surface keys)."""
    toks = [tuple(t for t in sql_tokens(s) if len(t) >= MIN_TOKEN_CHARS) for s in surfaces]
    keys = list(dict.fromkeys(toks))
    vocab = list(dict.fromkeys(t for k in keys for t in k))
    col = {t: i for i, t in enumerate(vocab)}
    per_key = np.zeros((len(keys), len(vocab)))
    for i, k in enumerate(keys):
        for t, c in Counter(k).items():
            per_key[i, col[t]] = c
    own = np.array([keys.index(k) for k in toks], dtype=np.int64)
    q = per_key.sum(0)[None, :] - per_key[own] if len(keys) else np.zeros((len(toks), 0))
    return vocab, q, own


def cbd_columns(
    index: CbdIndex, surfaces: list[str], cm: np.ndarray, ent: np.ndarray, groups
) -> dict[str, np.ndarray]:
    m = len(ent)
    vocab, q, _ = query_counts(surfaces)
    score = np.zeros(m)
    if vocab:
        u, inv = np.unique(ent, return_inverse=True)
        w = index.weights(u, index.token_ids(vocab))
        score = np.einsum("ij,ij->i", w[inv], q[cm])
    rank = np.empty(m)
    gap = np.empty(m)
    for lo, hi in groups:
        s = score[lo:hi]
        rank[lo:hi] = (s[None, :] > s[:, None]).sum(1)
        gap[lo:hi] = s.max() - s
    return {"cbd_bm25": score, "cbd_rank": rank, "cbd_gap": gap}
