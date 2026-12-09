"""Label normalisation and string similarity, ported from AGDISTIS.

Each function names the Java code it reproduces, so behaviour can be checked
line by line. Deliberate departures are marked ``DEPARTURE``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from functools import lru_cache
from importlib import resources
from pathlib import Path

_CAMEL = re.compile(r"(?<=[a-z])([A-Z])")
_LETTERS = re.compile(r"[^\W\d_]+", re.UNICODE)


def preprocess(label: str) -> str:
    """``util/PreprocessingNLP.Preprocessing``.

    DEPARTURE: ``Word2num`` (English number words to digits) is skipped. The
    Java parser returns the label unchanged unless it is made only of number
    words, which named-entity mentions almost never are.
    """
    label = label.strip()
    for ch in "#,.":
        label = label.replace(ch, "")
    label = label.replace("_", " ").replace("-", " ")
    if label == label.upper() and len(label) > 4:
        label = label[:1].upper() + label[1:].lower()
    if label == label.lower() and len(label) > 4:
        label = label[:1].upper() + label[1:]
    if " " not in label:
        label = _CAMEL.sub(r" \1", label).strip()
    return label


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
    """``regexp_replace(lower(strip_accents(x)), '[^\\p{L}\\p{N}]+', '', 'g')`` in DuckDB."""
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


def tokens(text: str) -> list[str]:
    """Lucene 4.4 ``LowerCaseTokenizer`` + ``ASCIIFoldingFilter`` (``util/LiteralAnalyzer``).

    Tokens are maximal runs of letters, lower-cased and folded to ASCII. Digits
    and punctuation split tokens and are dropped, as in Lucene.
    """
    out = []
    for tok in _LETTERS.findall(text):
        folded = unicodedata.normalize("NFKD", tok.lower())
        folded = "".join(c for c in folded if not unicodedata.combining(c))
        if folded:
            out.append(folded)
    return out


_NON_ALNUM = re.compile(r"[\W_]+", re.UNICODE)


def label_key(text: str) -> str:
    """Exact-match key: accents stripped, lower-cased, letters and digits only.

    Must agree with ``kb.schema.KEY_SQL``. Equal ``preprocess`` outputs imply equal keys.
    """
    folded = unicodedata.normalize("NFKD", text)
    folded = "".join(c for c in folded if not unicodedata.combining(c)).lower()
    return _NON_ALNUM.sub("", folded)


@lru_cache(maxsize=200_000)
def ngram_similarity(source: str, target: str, n: int = 3) -> float:
    """Lucene ``spell.NGramDistance(n).getDistance`` (Kondrak's n-gram edit similarity).

    Returns 1.0 for identical strings and values towards 0.0 as they diverge.
    AGDISTIS uses n = 3 (``ngramDistance`` in agdistis.properties).
    """
    sl, tl = len(source), len(target)
    if sl == 0 or tl == 0:
        return 1.0 if sl == tl else 0.0
    if sl < n or tl < n:
        cost = sum(1 for i in range(min(sl, tl)) if source[i] == target[i])
        return cost / max(sl, tl)

    pad = "\0" * (n - 1)
    sa = pad + source
    p = [float(i) for i in range(sl + 1)]
    d = [0.0] * (sl + 1)
    for j in range(1, tl + 1):
        t_j = "\x00" * (n - j) + target[:j] if j < n else target[j - n : j]
        d[0] = float(j)
        for i in range(1, sl + 1):
            cost = 0
            tn = n
            for ni in range(n):
                a = sa[i - 1 + ni]
                if a != t_j[ni]:
                    cost += 1
                elif a == "\0":
                    tn -= 1
            ec = cost / tn
            d[i] = min(d[i - 1] + 1, p[i] + 1, p[i - 1] + ec)
        p, d = d, p
    return 1.0 - p[sl] / max(tl, sl)


@lru_cache(maxsize=1)
def corporation_affixes() -> tuple[str, ...]:
    raw = resources.files("lince.core").joinpath("corporationAffixes.txt").read_text()
    return tuple(line for line in raw.split("\n") if line)


def clean_corporation_affix(label: str) -> str:
    """``algorithm/CorporationAffixCleaner.cleanLabelsfromCorporationIdentifier``.

    The Java code iterates a ``HashSet``, so the affix order is arbitrary; the
    file order is used here. The result is the same unless two affixes stack.
    """
    for affix in corporation_affixes():
        if label.endswith(affix):
            label = label[: label.rfind(affix)]
    return label.strip()


@lru_cache(maxsize=1)
def domain_whitelist() -> frozenset[str]:
    raw = resources.files("lince.core").joinpath("whiteList.txt").read_text()
    return frozenset(line.strip() for line in raw.split("\n") if line.strip())


def heuristic_expansion(seen: list[str], label: str) -> str:
    """``CandidateUtil.heuristicExpansion``: "Obama" -> "Barack Obama" when both occur.

    Mentions are visited longest first. A label contained in an earlier, longer
    label is replaced by the shortest such label; otherwise it is remembered.

    DEPARTURE: Java keeps ``seen`` in a ``HashSet`` and its tie-break depends on
    iteration order and on reference equality (``tmp != label``). Here ``seen``
    keeps insertion order and the shortest containing label wins, which is the
    stated intent of the Java comment ("take the shortest possible expansion").
    """
    best: str | None = None
    for key in seen:
        if label in key and key != label and (best is None or len(key) < len(best)):
            best = key
    if best is None:
        if label not in seen:
            seen.append(label)
        return label
    return best


def label_variants(label: str) -> list[str]:
    """The label forms AGDISTIS may query for one mention, in query order.

    Used to build KB subsets that contain every label the algorithm can look up.
    """
    base = preprocess(clean_corporation_affix(label))
    out = [base]
    if base.endswith("'s"):
        out.append(base[: base.rfind("'s")])
    elif base.endswith("s"):
        out.append(base[: base.rfind("s")])
    return out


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
