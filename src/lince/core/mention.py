"""Lince's own mention normalisation (#271), written from the behaviour below; the Rust engine
(``rust/lince_core/src/mention.rs``) follows the same definitions.

- ``clean``: the form a mention is looked up with. Unicode NFKC, typographic apostrophes and
  quotes to ``'`` and ``"``, dashes to ``-``, runs of whitespace to one space, stripped. Case and
  inner punctuation stay: the KB's exact key (``text.sql_key``) folds them, so "NEW YORK" finds
  "New York" without guessing a casing.
- ``fold``: the form two labels are compared in: lower case, accents stripped, every run of
  characters that are not letters or digits to one space.
- ``ngram_similarity``: Kondrak's n-gram similarity (Kondrak 2005, "N-gram similarity and
  distance", NGRAM-SIM with affixing): n-1 copies of a pad symbol before each string, positional
  n-gram overlap scored by a longest-common-subsequence recursion, normalised by the longer string.
- ``without_possessive``: "Germany's" -> "Germany", the retry when a label finds nothing.
"""

from __future__ import annotations

import unicodedata
from functools import lru_cache

_PUNCT = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2033": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
    }
)
PAD = "\0"


def clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).translate(_PUNCT).split())


@lru_cache(maxsize=200_000)
def fold(text: str) -> str:
    out: list[str] = []
    gap = False
    for c in unicodedata.normalize("NFD", clean(text).lower()):
        cat = unicodedata.category(c)
        if cat in ("Mn", "Mc", "Me"):
            continue
        if cat[0] in "LN":
            if gap and out:
                out.append(" ")
            out.append(c)
            gap = False
        else:
            gap = True
    return unicodedata.normalize("NFC", "".join(out))


@lru_cache(maxsize=200_000)
def ngram_similarity(a: str, b: str, n: int = 3) -> float:
    """NGRAM-SIM of ``a`` and ``b`` in [0, 1]; 1 only for equal strings."""
    k, m = len(a), len(b)
    if k == 0 or m == 0:
        return float(k == m)
    pa, pb = PAD * (n - 1) + a, PAD * (n - 1) + b
    # the recursion in matched positions (integers), divided by n at the end: exact in any language
    prev = [0] * (m + 1)
    for i in range(1, k + 1):
        cur = [0] * (m + 1)
        for j in range(1, m + 1):
            same = sum(pa[i - 1 + u] == pb[j - 1 + u] for u in range(n))
            cur[j] = max(prev[j], cur[j - 1], prev[j - 1] + same)
        prev = cur
    return prev[m] / (n * max(k, m))


def without_possessive(label: str) -> str | None:
    for suffix in ("'s", "'S"):
        if label.endswith(suffix) and len(label) > len(suffix):
            return label[: -len(suffix)]
    return None
