"""Which mentions of a document name the same entity (#272 spike): two rules and a pairwise model.

``links`` maps a mention to the longer mention it borrows candidates from, with a score; the
candidate generator (``Settings.coref_links``) uses it instead of rewriting the mention.

- ``tokens`` rule: a mention whose folded tokens are the last tokens of a longer mention
  ("Clinton", "Bill Clinton"); the nearest longer mention before it wins, else the nearest after;
  when both carry an NER tag the longer one must be a person.
- ``model``: a CatBoost classifier over the pair features of ``pair_features``, written from their
  definitions (token suffix/prefix, Jaccard, acronym, character trigram Dice, NER tags, distance,
  order, casing, shared top prior entity). The longer mention of the best pair above the threshold
  is the link.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from lince.core.document import Mention

PAIR_FEATURES = (
    "n_tok_short",
    "n_tok_long",
    "same",
    "suffix",
    "prefix",
    "jaccard",
    "acronym",
    "trigram",
    "tag_short",
    "tag_long",
    "mention_gap",
    "char_gap",
    "long_first",
    "caps_short",
    "caps_long",
    "has_top",
    "same_top",
)
# NER tags as the engine codes them (rust engine::tag_codes): numeric, so the Rust GBDT reads them
TAG_CODES = {"PER": 1, "LOC": 2, "ORG": 3, "MISC": 4}


def fold(text: str) -> str:
    """Lower case, accents stripped, every run of non letters/digits to one space."""
    out: list[str] = []
    gap = False
    for c in unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text).lower()):
        cat = unicodedata.category(c)
        if cat[0] == "M":
            continue
        if cat[0] in "LN":
            if gap and out:
                out.append(" ")
            out.append(c)
            gap = False
        else:
            gap = True
    return "".join(out)


def _trigrams(s: str) -> set[str]:
    p = f"  {s} "
    return {p[k : k + 3] for k in range(len(p) - 2)}


def _dice(a: str, b: str) -> float:
    ta, tb = _trigrams(a), _trigrams(b)
    return 2 * len(ta & tb) / (len(ta) + len(tb))


def _acronym(short: str, long_toks: list[str]) -> bool:
    letters = "".join(c for c in short if c.isalpha())
    return (
        len(long_toks) >= 2
        and len(letters) >= 2
        and letters.isupper()
        and letters.lower() == "".join(t[0] for t in long_toks)
    )


@dataclass(frozen=True)
class _M:
    pos: int
    surface: str
    toks: list[str]
    tag: int
    start: int
    end: int
    top: int


def _views(mentions: Sequence[Mention], top: Sequence[int]) -> list[_M]:
    return [
        _M(
            k,
            m.surface,
            fold(m.surface).split(),
            TAG_CODES.get(m.tag or "", 0),
            m.start,
            m.end,
            top[k],
        )
        for k, m in enumerate(mentions)
    ]


def _order(a: _M, b: _M) -> tuple[_M, _M]:
    return (a, b) if (len(a.toks), -a.pos) <= (len(b.toks), -b.pos) else (b, a)


def _features(a: _M, b: _M) -> list[float]:
    s, lo = _order(a, b)
    n = len(s.toks)
    first, second = (a, b) if a.pos < b.pos else (b, a)
    union = set(s.toks) | set(lo.toks)
    return [
        float(n),
        float(len(lo.toks)),
        float(s.toks == lo.toks),
        float(0 < n < len(lo.toks) and lo.toks[-n:] == s.toks),
        float(0 < n < len(lo.toks) and lo.toks[:n] == s.toks),
        len(set(s.toks) & set(lo.toks)) / max(1, len(union)),
        float(_acronym(s.surface, lo.toks)),
        _dice(" ".join(s.toks), " ".join(lo.toks)),
        float(s.tag),
        float(lo.tag),
        float(abs(a.pos - b.pos)),
        math.log1p(max(0, second.start - first.end)),
        float(lo.pos < s.pos),
        float(s.surface.isupper()),
        float(lo.surface.isupper()),
        float(s.top >= 0 and lo.top >= 0),
        float(s.top >= 0 and s.top == lo.top),
    ]


def pair_features(
    mentions: Sequence[Mention], top: Sequence[int]
) -> tuple[list[tuple[int, int]], list[list[float]]]:
    """Every pair (i < j) of the document and its features; ``top`` is each mention's top prior
    entity (-1 when it has none)."""
    v = _views(mentions, top)
    pairs = [(i, j) for i in range(len(v)) for j in range(i + 1, len(v))]
    return pairs, [_features(v[i], v[j]) for i, j in pairs]


def token_links(mentions: Sequence[Mention]) -> dict[int, tuple[int, float]]:
    toks = [fold(m.surface).split() for m in mentions]
    tags = [TAG_CODES.get(m.tag or "", 0) for m in mentions]
    out: dict[int, tuple[int, float]] = {}
    for i, ti in enumerate(toks):
        best: tuple[tuple[int, int], int] | None = None
        for j, tj in enumerate(toks):
            if not ti or len(tj) <= len(ti) or tj[-len(ti) :] != ti:
                continue
            if tags[i] and tags[j] and tags[j] != TAG_CODES["PER"]:
                continue
            key = (int(j < i), -abs(j - i))
            if best is None or key > best[0]:
                best = (key, j)
        if best is not None:
            out[i] = (best[1], 1.0)
    return out


def model_links(
    mentions: Sequence[Mention], top: Sequence[int], model, threshold: float
) -> dict[int, tuple[int, float]]:
    pairs, x = pair_features(mentions, top)
    if not pairs:
        return {}
    p = link_probability(model, x)
    ntok = [len(fold(m.surface).split()) for m in mentions]
    out: dict[int, tuple[int, float]] = {}
    for (i, j), pij in zip(pairs, p, strict=True):
        if pij < threshold or ntok[i] == ntok[j]:
            continue
        short, long_ = (i, j) if ntok[i] < ntok[j] else (j, i)
        if short not in out or pij > out[short][1]:
            out[short] = (long_, float(pij))
    return out


def logistic(r: float) -> float:
    """Stable for any raw score; the expression (and libm's exp) the Rust engine uses."""
    if r >= 0.0:
        return 1.0 / (1.0 + math.exp(-r))
    e = math.exp(r)
    return e / (1.0 + e)


def link_probability(model, x: list[list[float]]) -> list[float]:
    raw = model.predict(x, prediction_type="RawFormulaVal")
    return [logistic(float(r)) for r in raw]


def load_pair_model(path: str):
    from catboost import CatBoostClassifier

    model = CatBoostClassifier()
    model.load_model(path)
    width, cats = len(model.feature_names_ or ()), len(model.get_cat_feature_indices())
    if cats or width != len(PAIR_FEATURES):
        raise ValueError(
            f"{path}: a pair model has {len(PAIR_FEATURES)} float features and no categorical ones "
            f"(has {width}, {cats} categorical)"
        )
    return model
