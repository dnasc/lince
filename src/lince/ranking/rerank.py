"""Cross-encoder reranking of uncertain mentions (prototype).

The CatBoost ranker's top score is well calibrated, so a cross-encoder (mention in context x
candidate description) only needs to run on mentions whose top score is below a threshold.
This module holds the pure pieces (input formatting, gating, score combination, candidate
text) plus a thin ``CrossEncoder`` wrapper; nothing here is imported by the core pipeline.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

START, END = "[START]", "[END]"


def doc_title(text: str, max_chars: int = 120) -> str:
    """First line / sentence of the document: it often names the sport or topic."""
    head = text[: max_chars * 3].split("\n", 1)[0]
    m = re.search(r"\s[.!?]\s", head)
    if m:
        head = head[: m.start() + 2]
    return head.strip()[:max_chars]


def mention_text(text: str, start: int, end: int, window: int = 300, title: bool = True) -> str:
    """Mention marked with [START]/[END] inside a ~``window``-char excerpt, prefixed by the title.

    The excerpt is centred on the mention and cut at word boundaries; the title is dropped when
    the excerpt already contains the document start.
    """
    if not (0 <= start < end <= len(text)):
        raise ValueError(f"bad span ({start}, {end}) for text of length {len(text)}")
    half = max(0, (window - (end - start)) // 2)
    lo, hi = max(0, start - half), min(len(text), end + half)
    if lo > 0:
        sp = text.find(" ", lo, start)
        lo = sp + 1 if sp >= 0 else lo
    if hi < len(text):
        sp = text.rfind(" ", end, hi)
        hi = sp if sp >= 0 else hi
    marked = f"{text[lo:start]}{START} {text[start:end]} {END}{text[end:hi]}".strip()
    if title and lo > 0:
        t = doc_title(text)
        if t:
            return f"{t} | {marked}"
    return marked


def candidate_text(label: str | None, description: str | None, max_chars: int = 300) -> str:
    label = (label or "").strip()
    desc = (description or "").strip()
    if len(desc) > max_chars:
        cut = desc.rfind(" ", 0, max_chars)
        desc = desc[: cut if cut > 0 else max_chars]
    if label and desc:
        return desc if desc.startswith(label) else f"{label}: {desc}"
    return label or desc or "(no description)"


def pick_label(labels: Sequence[str], description: str | None) -> str:
    """The KB has an unordered alias set; the canonical name is the longest alias that starts the
    description (Wikipedia leads begin with the title). Empty when none does."""
    desc = description or ""
    best = ""
    for lb in labels:
        if len(lb) >= 3 and len(lb) > len(best) and desc.startswith(lb):
            best = lb
    return best


def build_pairs(mention: str, candidates: Sequence[str]) -> list[tuple[str, str]]:
    return [(mention, c) for c in candidates]


# ----- gating and combination -----------------------------------------------------------------


def gate(top_scores: Sequence[float], threshold: float) -> list[int]:
    """Indices of mentions whose top ranker score is below ``threshold`` (uncertain ones)."""
    return [i for i, s in enumerate(top_scores) if s < threshold]


def combine(ranker: Sequence[float], ce: Sequence[float], w: float) -> list[float]:
    return [r + w * c for r, c in zip(ranker, ce, strict=True)]


def argmax(xs: Sequence[float]) -> int:
    best, bi = -math.inf, 0
    for i, x in enumerate(xs):
        if x > best:
            best, bi = x, i
    return bi


def rerank_choice(
    ranker: Sequence[float], ce: Sequence[float] | None, w: float, threshold: float
) -> int:
    """Index of the chosen candidate. ``ranker`` is sorted desc by convention but not required;
    ``ce`` is None (or the gate closed) to keep the ranker's top."""
    if not ranker:
        raise ValueError("no candidates")
    top = argmax(ranker)
    if ce is None or ranker[top] >= threshold:
        return top
    return argmax(combine(ranker, ce, w))


@dataclass
class CrossEncoder:
    """Thin wrapper over sentence_transformers.CrossEncoder (lazy import)."""

    path: str
    device: str | None = None
    max_length: int = 256
    batch_size: int = 32

    def __post_init__(self) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(self.path, device=self.device, max_length=self.max_length)

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Raw logits (identity activation) for each (mention text, candidate text)."""
        import torch

        if not pairs:
            return []
        out = self.model.predict(
            list(pairs),
            batch_size=self.batch_size,
            activation_fn=torch.nn.Identity(),
            show_progress_bar=False,
        )
        return [float(x) for x in out]
