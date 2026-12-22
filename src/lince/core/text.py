"""Label normalisation, string similarity and the DuckDB-side key normalisation.

Mention labels go through name expansion, corporate affix removal and ``preprocess``; KB labels
through ``preprocess`` only. ``ngram_similarity`` compares the two. ``lince_core`` (Rust) holds a
copy of each that must return the same values.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path

_DROPPED = str.maketrans({"#": None, ",": None, ".": None, "_": " ", "-": " "})
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")


def preprocess(label: str) -> str:
    s = label.strip().translate(_DROPPED)
    if len(s) > 4 and s == s.upper():
        s = s[0].upper() + s[1:].lower()
    if len(s) > 4 and s == s.lower():
        s = s[0].upper() + s[1:]
    if " " not in s:
        s = _CAMEL.sub(" ", s).strip()
    return s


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


_PAD = "\0"


def ngram_similarity(source: str, target: str, n: int = 3) -> float:
    """1 - NGRAM-DIST / max length (Kondrak 2005, "N-Gram Similarity and Distance", SPIRE),
    with n - 1 leading pads and positional n-gram costs. A position where both n-grams hold a
    pad is left out of the cost's denominator, so a short prefix mismatch weighs more."""
    k, m = len(source), len(target)
    if not k or not m:
        return 1.0 if k == m else 0.0
    if k < n or m < n:
        return sum(a == b for a, b in zip(source, target, strict=False)) / max(k, m)
    pad = _PAD * (n - 1)
    sp, tp = pad + source, pad + target
    sg = [sp[i : i + n] for i in range(k)]
    tg = [tp[j : j + n] for j in range(m)]
    prev = [float(j) for j in range(m + 1)]
    for i in range(1, k + 1):
        a = sg[i - 1]
        cur = [float(i)] + [0.0] * m
        for j in range(1, m + 1):
            b = tg[j - 1]
            if a == b:
                cost = 0.0
            else:
                diff = both = 0
                for x, y in zip(a, b, strict=True):
                    if x != y:
                        diff += 1
                    elif x == _PAD:
                        both += 1
                cost = diff / (n - both)
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = cur
    return 1.0 - prev[m] / max(k, m)


# Checked in this order, each once: "Apple Corp Ltd" loses " Ltd" only.
CORPORATION_AFFIXES = (" corp", " Corp", " ltd", " Ltd", " inc", " Inc", " co", " Co")


def clean_corporation_affix(label: str) -> str:
    for affix in CORPORATION_AFFIXES:
        if label.endswith(affix):
            label = label[: -len(affix)]
    return label.strip()


# Type URIs an entity may carry and stay a candidate when ``common_entities`` is off.
DOMAIN_WHITELIST = frozenset(
    {
        "http://dbpedia.org/ontology/Place",
        "http://dbpedia.org/ontology/Person",
        "http://dbpedia.org/ontology/Organisation",
        "http://dbpedia.org/class/yago/YagoGeoEntity",
        "http://xmlns.com/foaf/0.1/Person",
        "http://dbpedia.org/ontology/WrittenWork",
    }
)


def domain_whitelist() -> frozenset[str]:
    return DOMAIN_WHITELIST


def heuristic_expansion(seen: list[str], label: str) -> str:
    """The shortest remembered label that strictly contains ``label`` (first remembered on ties);
    otherwise ``label`` itself, remembered. Call in processing order: longest mention first."""
    best = None
    for r in seen:
        if label in r and r != label and (best is None or len(r) < len(best)):
            best = r
    if best is not None:
        return best
    if label not in seen:
        seen.append(label)
    return label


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
