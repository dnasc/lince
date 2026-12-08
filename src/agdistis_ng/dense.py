"""Dense context features: mention-in-context vs entity-description embeddings.

The entity matrix is aligned with KB entity ids (row = id, zero row = no description), stored
as float16 L2-normalised vectors in ``<dir>/vectors.npy`` with a card ``<dir>/card.json``
(encoder name, dimensions, KB fingerprint). Queries are encoded online with the same encoder.

Retrieval is name-constrained: the caller passes the entities whose labels contain the
mention tokens (from the token postings) and gets them ranked by context similarity, so
"Steve" in a sentence about the iPhone reaches Steve Jobs without an ANN over all entities.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .nif import Document, Mention

_ENCODERS: dict[str, Encoder] = {}
_INDEXES: dict[str, DenseIndex] = {}
_LOAD_LOCK = threading.Lock()


class Encoder:
    """model2vec static models (``minishlab/…``) or sentence-transformers models."""

    def __init__(self, name: str, device: str | None = None, max_seq: int = 128, fp16: bool = False):
        self.name = name
        if name.startswith("minishlab/"):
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
        if self._m2v is not None:
            v = np.asarray(self._m2v.encode(texts, batch_size=batch_size), dtype=np.float32)
        else:
            v = self._st.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                                normalize_embeddings=False).astype(np.float32)
        n = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.maximum(n, 1e-12)

    @property
    def dim(self) -> int:
        if self._m2v is not None:
            return int(self._m2v.dim)
        return int(self._st.get_embedding_dimension())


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
    has: np.ndarray      # bool per entity id
    card: dict

    @property
    def model(self) -> str:
        return self.card["model"]

    @classmethod
    def load(cls, path: str | Path) -> DenseIndex:
        key = str(Path(path).resolve())
        if key in _INDEXES:
            return _INDEXES[key]
        with _LOAD_LOCK:
            if key not in _INDEXES:
                p = Path(path)
                vec = np.load(p / "vectors.npy")  # into RAM: random row access on mmap faults pages
                _INDEXES[key] = cls(vec, np.load(p / "has.npy"), json.loads((p / "card.json").read_text()))
        return _INDEXES[key]

    def similarity(self, q: np.ndarray, ids: np.ndarray) -> np.ndarray:
        """Cosine of one query vector against entity rows (0 for entities without description)."""
        if len(ids) == 0:
            return np.zeros(0, dtype=np.float32)
        return self.vectors[ids].astype(np.float32) @ q

    def encode_mentions(self, doc: Document, chars: int = 150) -> np.ndarray:
        enc = encoder(self.model, self.card.get("max_seq", 128))
        return enc.encode([context_window(doc, m, chars) for m in doc.mentions])


_WS = re.compile(r"\s+")


def context_window(doc: Document, m: Mention, chars: int = 150) -> str:
    """The mention with up to ``chars`` characters each side, cut at word boundaries."""
    left = doc.text[max(0, m.start - chars):m.start]
    right = doc.text[m.end:m.end + chars]
    if m.start - chars > 0 and " " in left:
        left = left[left.index(" ") + 1:]
    if m.end + chars < len(doc.text) and " " in right:
        right = right[:right.rindex(" ")]
    return _WS.sub(" ", f"{left}{doc.text[m.start:m.end]}{right}").strip()
