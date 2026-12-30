"""Dense context features: mention-in-context vs entity-description embeddings.

The entity matrix is aligned with KB entity ids (row = id, zero row = no description), stored
as float16 L2-normalised vectors in ``<dir>/vectors.npy`` with a card ``<dir>/card.json``
(encoder name, dimensions, KB fingerprint). Queries are encoded online with the same encoder.

Retrieval is name-constrained: the caller passes the entities whose labels contain the
mention tokens (from the token postings) and gets them ranked by context similarity, so
"Steve" in a sentence about the iPhone reaches Steve Jobs without an ANN over all entities.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lince.core.document import Document, Mention
from lince.core.env import MmapEnv, read

_ENCODERS: dict[str, Encoder] = {}
_INDEXES: dict[str, DenseIndex] = {}
_LOAD_LOCK = threading.Lock()
# default load mode for DenseIndex.load(mmap=None): set by ``set_mmap`` or LINCE_MMAP=1
_MMAP_DEFAULT: bool | None = None
try:  # LINCE_NO_RUST=1 forces the Python path, as in memindex
    _RUST = None if os.environ.get("LINCE_NO_RUST") == "1" else __import__("lince_core")
except ImportError:
    _RUST = None


def set_mmap(on: bool) -> None:
    global _MMAP_DEFAULT
    _MMAP_DEFAULT = on


def mmap_default() -> bool:
    return _MMAP_DEFAULT if _MMAP_DEFAULT is not None else read(MmapEnv).mmap


class Encoder:
    """model2vec static models (``minishlab/…``) or sentence-transformers models."""

    def __init__(
        self, name: str, device: str | None = None, max_seq: int = 128, fp16: bool = False
    ):
        self.name = name
        self._dim = 0
        if name.startswith("hash:"):  # offline bag-of-words hashing encoder (tests, toy example)
            self._dim = int(name.split(":", 1)[1])
            self._m2v = self._st = None
        elif name.startswith("minishlab/"):
            from model2vec import StaticModel

            self._m2v = StaticModel.from_pretrained(name)
            self._st = None
        else:
            from sentence_transformers import SentenceTransformer

            self._st = SentenceTransformer(name, device=device)
            self._st.max_seq_length = max_seq
            if fp16:
                self._st.half()
            self._m2v = None

    def encode(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self._dim:
            v = _hash_encode(texts, self._dim)
        elif self._m2v is not None:  # model2vec 0.12 ignores batch_size and warns
            v = np.asarray(self._m2v.encode(texts), dtype=np.float32)
        else:
            v = self._st.encode(
                texts, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=False
            ).astype(np.float32)
        n = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.maximum(n, 1e-12)

    @property
    def dim(self) -> int:
        if self._dim:
            return self._dim
        if self._m2v is not None:
            return int(self._m2v.dim)
        return int(self._st.get_embedding_dimension())


def _hash_encode(texts: list[str], dim: int) -> np.ndarray:
    """Signed hashed bag of accent-folded words and word bigrams (no model download, deterministic)."""
    import unicodedata
    import zlib

    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        folded = "".join(
            c for c in unicodedata.normalize("NFKD", t.lower()) if not unicodedata.combining(c)
        )
        words = re.findall(r"[a-z0-9]+", folded)
        for tok in words + [f"{a}_{b}" for a, b in itertools.pairwise(words)]:
            h = zlib.crc32(tok.encode())
            out[i, h % dim] += 1.0 if (h >> 16) & 1 else -1.0
    return out


def lane_dot(rows: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Row-wise dot products of ``rows`` with ``q`` (one vector, or one per row) in float32, summed in
    the order of the Rust engine's ``dot``: 8 lanes along the row, then the lanes in turn.

    A BLAS or einsum sum follows the SIMD width (AVX2 on x86-64, NEON on arm64), so candidates whose
    similarities tie exactly in real numbers got different ``dense_rank`` per platform (#301)."""
    v = np.asarray(rows, dtype=np.float32)
    q = np.broadcast_to(np.asarray(q, dtype=np.float32), v.shape)
    n, d = v.shape
    main = d - d % 8
    acc = np.zeros((n, 8), dtype=np.float32)
    for k in range(0, main, 8):
        acc += v[:, k : k + 8] * q[:, k : k + 8]
    out = np.zeros(n, dtype=np.float32)
    for j in range(8):
        out += acc[:, j]
    for k in range(main, d):
        out += v[:, k] * q[:, k]
    return out


def dense_dot(vectors: np.ndarray, ids: np.ndarray, q: np.ndarray) -> np.ndarray:
    """``lane_dot(vectors[ids], q)``, bit for bit, through the Rust kernel when it is there: 0.7 ms for
    20000 given rows of 256 against 5.4 ms for ``lane_dot`` and 0.55 ms for ``@``. Vectorised numpy in
    the same order stays above 4 ms: the lane order rules out a BLAS or pairwise sum (#303)."""
    ids = np.asarray(ids, dtype=np.int64)
    plain = isinstance(vectors, np.ndarray) and vectors.flags.c_contiguous
    if _RUST is not None and plain and vectors.dtype == np.float16:
        q2 = np.ascontiguousarray(np.atleast_2d(q), dtype=np.float32)
        return _RUST.dense_dot(vectors, ids, q2)
    return lane_dot(vectors[ids], q)


def encoder(name: str, max_seq: int = 128) -> Encoder:
    key = f"{name}@{max_seq}"
    if key not in _ENCODERS:
        with _LOAD_LOCK:
            if key not in _ENCODERS:
                _ENCODERS[key] = Encoder(name, max_seq=max_seq)
    return _ENCODERS[key]


@dataclass(frozen=True)
class DenseIndex:
    vectors: np.ndarray  # (n_entities + 1, d) float16, L2-normalised; zero rows = no description
    has: np.ndarray  # bool per entity id
    card: dict

    @property
    def model(self) -> str:
        return self.card["model"]

    @classmethod
    def load(cls, path: str | Path, mmap: bool | None = None) -> DenseIndex:
        """``mmap=True`` maps the vectors read-only (shared via the page cache; see ``prewarm``)."""
        mmap = mmap_default() if mmap is None else mmap
        key = f"{Path(path).resolve()}|mmap={int(mmap)}"
        if key in _INDEXES:
            return _INDEXES[key]
        with _LOAD_LOCK:
            if key not in _INDEXES:
                p = Path(path)
                mode = "r" if mmap else None  # RAM by default: cold mmap pages fault on random rows
                vec = np.load(p / "vectors.npy", mmap_mode=mode)
                _INDEXES[key] = cls(
                    vec,
                    np.load(p / "has.npy", mmap_mode=mode),
                    json.loads((p / "card.json").read_text()),
                )
        return _INDEXES[key]

    def prewarm(self) -> float:
        from lince.index.memindex import prewarm

        return prewarm([self.vectors, self.has])

    def similarity(self, q: np.ndarray, ids: np.ndarray) -> np.ndarray:
        """Cosine of one query vector against entity rows (0 for entities without description)."""
        if len(ids) == 0:
            return np.zeros(0, dtype=np.float32)
        return dense_dot(self.vectors, ids, q)

    def encode_text(self, text: str) -> np.ndarray:
        """One unit vector for a whole text (the document context)."""
        return encoder(self.model, self.card.get("max_seq", 128)).encode([_WS.sub(" ", text)])[0]

    def encode_mentions(self, doc: Document, chars: int = 150) -> np.ndarray:
        enc = encoder(self.model, self.card.get("max_seq", 128))
        return enc.encode([context_window(doc, m, chars) for m in doc.mentions])


_WS = re.compile(r"\s+")


def context_window(doc: Document, m: Mention, chars: int = 150) -> str:
    """The mention with up to ``chars`` characters each side, cut at word boundaries."""
    left = doc.text[max(0, m.start - chars) : m.start]
    right = doc.text[m.end : m.end + chars]
    if m.start - chars > 0 and " " in left:
        left = left[left.index(" ") + 1 :]
    if m.end + chars < len(doc.text) and " " in right:
        right = right[: right.rindex(" ")]
    return _WS.sub(" ", f"{left}{doc.text[m.start : m.end]}{right}").strip()
