"""Label normalisation, string similarity and the DuckDB-side key normalisation.

The mention and label normalisation is being reimplemented from a behaviour specification (#271):
the functions that raise ``NotImplementedError`` are the ones to write.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from pathlib import Path


def preprocess(label: str) -> str:
    raise NotImplementedError("#271: reimplement from the specification")


# ----- DuckDB-side normalisation (what built the index and the prior table) -------------------
# The index stores DuckDB hash() of `lower(strip_accents(label))` keys (non letters/digits
# removed) and of `strip_accents(lower(label))` tokens (split on non-letters). Queries must
# normalise the same way, or compatibility characters ("1ª", "½", Hangul) never match.
# strip_accents = utf8proc STABLE|COMPOSE|STRIPMARK: NFD, drop Mn/Mc/Me, NFC.
# lower = per code point simple lowercase (first char of Python's full mapping).


def _strip_accents(s: str) -> str:
    if s.isascii():
        return s
    d = unicodedata.normalize("NFD", s)
    return unicodedata.normalize(
        "NFC", "".join(c for c in d if unicodedata.category(c) not in ("Mn", "Mc", "Me"))
    )


def _lower(s: str) -> str:
    if s.isascii():
        return s.lower()
    return "".join((c.lower() or c)[0] for c in s)


def sql_key(text: str) -> str:
    """``regexp_replace(lower(strip_accents(x)), '[^\\p{L}\\p{N}]+', '', 'g')`` in DuckDB.

    The exact-match key: ``kb.schema.KEY_SQL`` in Python. Canonical decomposition only, so
    compatibility characters keep their form ("ﬁsh" stays "ﬁsh", "m²" stays "m²") and symbols
    such as "™" drop out; the KB's ``labels.key``, the prior and the index all hold this key.
    """
    return "".join(c for c in _lower(_strip_accents(text)) if unicodedata.category(c)[0] in "LN")


def sql_tokens(text: str) -> list[str]:
    """Non-empty parts of ``regexp_split_to_array(strip_accents(lower(x)), '[^\\p{L}]+')``."""
    out, cur = [], []
    for c in _strip_accents(_lower(text)):
        if unicodedata.category(c)[0] == "L":
            cur.append(c)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def ngram_similarity(source: str, target: str, n: int = 3) -> float:
    raise NotImplementedError("#271: reimplement from the specification")


def clean_corporation_affix(label: str) -> str:
    raise NotImplementedError("#271: reimplement from the specification")


def domain_whitelist() -> frozenset[str]:
    raise NotImplementedError("#271: reimplement from the specification")


def heuristic_expansion(seen: list[str], label: str) -> str:
    raise NotImplementedError("#271: reimplement from the specification")


def sql_str(value: object) -> str:
    """A DuckDB string literal for a path or config value: paths may contain quotes."""
    return "'" + str(value).replace("'", "''") + "'"


def sql_list(values: Iterable[str | Path]) -> str:
    """``['a', 'b']``: the file list DuckDB readers take."""
    return "[" + ", ".join(sql_str(Path(v).as_posix()) for v in values) + "]"


MAX_DESCRIPTION_CHARS = 400


def truncate_description(text: str, max_chars: int = MAX_DESCRIPTION_CHARS) -> str:
    """Cut at ``max_chars``, preferring a word boundary."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    if text[max_chars] != " ":
        i = cut.rfind(" ")
        if i > max_chars // 2:
            cut = cut[:i]
    return cut.rstrip()
