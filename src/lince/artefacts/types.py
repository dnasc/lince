"""General fine-grained entity typing: type vocabulary, per-entity multi-hot, mention typer.

Replaces the dataset-specific "team" flag. Three pieces:

* ``ancestor_closure`` / ``build_vocab``: Wikidata classes (P31 instance-of plus P279 ancestors up to a
  few hops) pruned to a vocabulary of frequent, non-generic classes; every entity gets a sparse
  multi-hot over it (CSR ``indptr`` / ``indices``, saved by ``scripts/build_types.py``).
* ``TypeIndex``: loads that CSR and answers "which vocabulary types does entity e have".
* ``MentionTyper``: a one-hidden-layer MLP (numpy weights, ``scripts/train_typer.py``) that maps the
  static-embedding features of a mention in context to p(type | mention, context) over the vocabulary.

``type_columns`` turns p(type | context) and the candidates' type sets into ranker features.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np

if TYPE_CHECKING:
    from lince.kb.store import KnowledgeBase

# classes that say nothing about what a mention is (entity, abstract object, ...)
GENERIC = frozenset(
    {"Q35120", "Q488383", "Q4406616", "Q16686448", "Q7184903", "Q151885", "Q24229398"}
)

TYPE_FEATURES = (
    "type_n",
    "type_sum",
    "type_mean",
    "type_cos",
    "type_ll",
    "type_max",
    "type_ll_gap",
    "type_cos_gap",
)

_WS = re.compile(r"\s+")


def ancestor_closure(
    parents: dict[str, list[str]], classes: Iterable[str], hops: int = 4
) -> dict[str, frozenset[str]]:
    """class -> itself plus all P279 ancestors within ``hops`` steps (cycle safe)."""
    out: dict[str, frozenset[str]] = {}
    for c in classes:
        seen = {c}
        frontier = [c]
        for _ in range(hops):
            nxt = []
            for x in frontier:
                for p in parents.get(x, ()):
                    if p not in seen:
                        seen.add(p)
                        nxt.append(p)
            frontier = nxt
            if not frontier:
                break
        out[c] = frozenset(seen)
    return out


def instance_types(
    kb: KnowledgeBase,
) -> tuple[list[tuple[int, str]], dict[str, list[str]], set[str]]:
    all_rows = (
        kb.con.cursor()
        .execute("SELECT t.entity, e.uri, t.type FROM types t JOIN entities e ON e.id = t.entity")
        .fetchall()
    )
    parents: dict[str, list[str]] = {}
    for _, uri, typ in all_rows:
        parents.setdefault(uri, []).append(typ)
    class_uris = {typ for _, _, typ in all_rows}
    rows = [(e, typ) for e, uri, typ in all_rows if uri not in class_uris]  # instances only
    return rows, parents, class_uris


def build_vocab(
    entity_classes: Iterable[tuple[int, str]],
    closure: dict[str, frozenset[str]],
    n_entities: int,
    size: int = 1500,
    min_count: int = 200,
    max_frac: float = 0.35,
    generic: frozenset[str] = GENERIC,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(vocab, indptr, indices): CSR multi-hot per entity id (rows 0..n_entities) over the vocabulary.

    ``entity_classes`` are (entity id, P31 class) pairs. An entity's types are its classes plus their
    closure. Classes covering more than ``max_frac`` of the typed entities or fewer than ``min_count``
    entities, and ``generic`` ones, are dropped; the ``size`` most frequent survive (ties by class id).
    """
    direct: dict[int, set[str]] = {}
    for e, c in entity_classes:
        direct.setdefault(e, set()).add(c)
    full: dict[int, set[str]] = {}
    count: dict[str, int] = {}
    for e, cs in direct.items():
        s: set[str] = set()
        for c in cs:
            s |= closure.get(c, {c})
        s -= generic
        full[e] = s
        for c in s:
            count[c] = count.get(c, 0) + 1
    typed = max(1, len(full))
    keep = sorted(
        (c for c, n in count.items() if n >= min_count and n <= max_frac * typed),
        key=lambda c: (-count[c], c),
    )[:size]
    ix = {c: i for i, c in enumerate(keep)}
    indptr = np.zeros(n_entities + 2, dtype=np.int64)
    rows: list[list[int]] = [[] for _ in range(n_entities + 1)]
    for e, s in full.items():
        if 0 <= e <= n_entities:
            rows[e] = sorted(ix[c] for c in s if c in ix)
    for e, r in enumerate(rows):
        indptr[e + 1] = indptr[e] + len(r)
    indices = np.fromiter(
        (i for r in rows for i in r),
        dtype=np.int16 if len(keep) < 32768 else np.int32,
        count=int(indptr[n_entities + 1]),
    )
    return keep, indptr, indices


def built_by_script(path: str | Path) -> bool:
    """Whether ``path`` holds an index from ``scripts/build_types.py`` (bare Q-ids, P279 ancestors
    read from a file outside the KB), whose rows the KB alone cannot recompute."""
    try:
        source = json.loads((Path(path) / "card.json").read_text()).get("source")
    except (OSError, ValueError):
        return False
    return isinstance(source, dict) and "P279" in source


class TypeIndex:
    """Entity -> vocabulary types (CSR). ``dir`` holds vocab.json, indptr.npy, indices.npy."""

    _shared: ClassVar[dict[str, TypeIndex]] = {}

    def __init__(self, vocab: list[str], indptr: np.ndarray, indices: np.ndarray):
        self.vocab, self.indptr, self.indices = vocab, indptr, indices
        self.k = len(vocab)
        self.overrides: dict[int, np.ndarray] = {}  # rows refreshed after a delta

    @classmethod
    def shared(cls, path: str | Path) -> TypeIndex:
        """One loaded copy per directory, so that a delta's refreshed rows reach every user."""
        key = str(Path(path).resolve())
        if key not in cls._shared:
            cls._shared[key] = cls.load(path)
        return cls._shared[key]

    @classmethod
    def shared_if_loaded(cls, path: str | Path) -> TypeIndex | None:
        return cls._shared.get(str(Path(path).resolve()))

    @classmethod
    def forget_shared(cls) -> None:
        cls._shared.clear()

    def patch(self, ids: list[int], rows: list[list[int]]) -> None:
        self.overrides = {
            **self.overrides,
            **{int(i): np.asarray(r, dtype=np.int64) for i, r in zip(ids, rows, strict=True)},
        }

    @classmethod
    def load(cls, path: str | Path) -> TypeIndex:
        p = Path(path)
        return cls(
            json.loads((p / "vocab.json").read_text()),
            np.load(p / "indptr.npy"),
            np.load(p / "indices.npy"),
        )

    def types(self, e: int) -> np.ndarray:
        if e in self.overrides:
            return self.overrides[e]
        if e + 1 >= len(self.indptr):
            return self.indices[:0]
        return self.indices[self.indptr[e] : self.indptr[e + 1]]

    def dense(self, ents: np.ndarray) -> np.ndarray:
        """(len(ents), K) float32 multi-hot."""
        out = np.zeros((len(ents), self.k), dtype=np.float32)
        for r, e in enumerate(ents):
            out[r, self.types(int(e))] = 1.0
        return out


def mention_texts(
    text: str, start: int, end: int, window: int = 150, near: int = 6
) -> tuple[str, str, str, str]:
    """Strings the typer embeds: window around the mention, the surface, nearest left / right words."""
    left, right = text[max(0, start - window) : start], text[end : end + window]
    if start - window > 0 and " " in left:
        left = left[left.index(" ") + 1 :]
    if end + window < len(text) and " " in right:
        right = right[: right.rindex(" ")]
    surface = text[start:end]
    win = _WS.sub(" ", f"{left}{surface}{right}").strip()
    lw = _WS.sub(" ", left).split()
    rw = _WS.sub(" ", right).split()
    return win, _WS.sub(" ", surface).strip(), " ".join(lw[-near:]), " ".join(rw[:near])


def encode_mentions(enc, items: list[tuple[str, int, int]], window: int = 150) -> np.ndarray:
    """(n, 4*dim) float32 typer input for (text, start, end) mentions: 4 batched encoder calls."""
    if not items:
        return np.zeros((0, 4 * enc.dim), dtype=np.float32)
    parts = [mention_texts(t, s, e, window) for t, s, e in items]
    return np.hstack([enc.encode([p[i] or " " for p in parts]) for i in range(4)])


class MentionTyper:
    """x -> relu(x W1 + b1) W2 + b2 -> sigmoid, over the type vocabulary (weights from train_typer.py)."""

    def __init__(self, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray, card: dict):
        self.w1, self.b1, self.w2, self.b2 = (a.astype(np.float32) for a in (w1, b1, w2, b2))
        self.card = card

    @classmethod
    def load(cls, path: str | Path) -> MentionTyper:
        p = Path(path)
        z = np.load(p / "weights.npz")
        return cls(z["w1"], z["b1"], z["w2"], z["b2"], json.loads((p / "card.json").read_text()))

    def predict(self, x: np.ndarray) -> np.ndarray:
        """(n, K) probabilities."""
        h = np.maximum(x @ self.w1 + self.b1, 0.0)
        z = h @ self.w2 + self.b2
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def type_columns(
    prob: np.ndarray, cm: np.ndarray, ent: np.ndarray, index: TypeIndex, groups
) -> dict[str, np.ndarray]:
    """Ranker features for candidate pairs.

    ``prob`` is (n_mentions, K) p(type | mention, context); ``cm``/``ent`` give each pair's mention
    and entity; ``groups`` are the (lo, hi) row ranges per mention. Entities without vocabulary
    types get ``type_n`` = 0 and -1 elsewhere (unknown, not a mismatch). Features:
    sum / mean / max of p over the candidate's types, cosine between p and the type set,
    ``type_ll`` = mean over the candidate's types of log p - log(1-p) corrected by the log-odds of
    missing types (a Bernoulli log-likelihood per class, normalised by the set size), and the gaps of
    ``type_ll`` / ``type_cos`` to the best candidate of the mention.
    """
    m = len(ent)
    cols = {k: np.full(m, -1.0) for k in TYPE_FEATURES}
    cols["type_n"] = np.zeros(m)
    eps = 1e-4
    p = np.clip(prob, eps, 1 - eps)
    logit = np.log(p) - np.log1p(-p)  # (M, K)
    base = np.log1p(-p).sum(1)  # all-types-absent log-likelihood per mention
    pnorm = np.sqrt((prob**2).sum(1)) + 1e-9
    for r in range(m):
        t = index.types(int(ent[r]))
        if len(t) == 0:
            continue
        i = int(cm[r])
        pi = prob[i, t]
        cols["type_n"][r] = len(t)
        cols["type_sum"][r] = pi.sum()
        cols["type_mean"][r] = pi.mean()
        cols["type_max"][r] = pi.max()
        cols["type_cos"][r] = pi.sum() / (pnorm[i] * np.sqrt(len(t)))
        cols["type_ll"][r] = (base[i] + logit[i, t].sum()) / np.sqrt(len(t))
    for lo, hi in groups:
        for src, dst in (("type_ll", "type_ll_gap"), ("type_cos", "type_cos_gap")):
            v = cols[src][lo:hi]
            known = cols["type_n"][lo:hi] > 0
            if known.any():
                best = v[known].max()
                cols[dst][lo:hi] = np.where(known, best - v, -1.0)
    return cols
