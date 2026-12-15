"""Lancaster (Paice/Husk) stemmer, the last fallback of AGDISTIS's label search (``util/Stemming``).

Paice, "Another Stemmer", SIGIR Forum 24(3), 1990. The rule table is the original one, as in
smile's ``LancasterStemmer`` (what AGDISTIS calls) and NLTK's ``default_rule_tuple``. Each rule is
the reversed ending, ``*`` (only on an unchanged word), the number of letters to remove, the
letters to append, and ``>`` (continue) or ``.`` (stop). The rule table and the
acceptability test are taken from NLTK's ``nltk/stem/lancaster.py`` (Apache-2.0).
"""

from __future__ import annotations

import functools
import re

_RULES = [
    "ai*2.",
    "a*1.",
    "bb1.",
    "city3s.",
    "ci2>",
    "cn1t>",
    "dd1.",
    "dei3y>",
    "deec2ss.",
    "dee1.",
    "de2>",
    "dooh4>",
    "e1>",
    "feil1v.",
    "fi2>",
    "gni3>",
    "gai3y.",
    "ga2>",
    "gg1.",
    "ht*2.",
    "hsiug5ct.",
    "hsi3>",
    "i*1.",
    "i1y>",
    "ji1d.",
    "juf1s.",
    "ju1d.",
    "jo1d.",
    "jeh1r.",
    "jrev1t.",
    "jsim2t.",
    "jn1d.",
    "j1s.",
    "lbaifi6.",
    "lbai4y.",
    "lba3>",
    "lbi3.",
    "lib2l>",
    "lc1.",
    "lufi4y.",
    "luf3>",
    "lu2.",
    "lai3>",
    "lau3>",
    "la2>",
    "ll1.",
    "mui3.",
    "mu*2.",
    "msi3>",
    "mm1.",
    "nois4j>",
    "noix4ct.",
    "noi3>",
    "nai3>",
    "na2>",
    "nee0.",
    "ne2>",
    "nn1.",
    "pihs4>",
    "pp1.",
    "re2>",
    "rae0.",
    "ra2.",
    "ro2>",
    "ru2>",
    "rr1.",
    "rt1>",
    "rei3y>",
    "sei3y>",
    "sis2.",
    "si2>",
    "ssen4>",
    "ss0.",
    "suo3>",
    "su*2.",
    "s*1>",
    "s0.",
    "tacilp4y.",
    "ta2>",
    "tnem4>",
    "tne3>",
    "tna3>",
    "tpir2b.",
    "tpro2b.",
    "tcud1.",
    "tpmus2.",
    "tpec2iv.",
    "tulo2v.",
    "tsis0.",
    "tsi3>",
    "tt1.",
    "uqi3.",
    "ugo1.",
    "vis3j>",
    "vie0.",
    "vi2>",
    "ylb1>",
    "yli3y>",
    "ylp0.",
    "yl2>",
    "ygo1.",
    "yhp1.",
    "ymo1.",
    "ypo1.",
    "yti3>",
    "yte3>",
    "ytl2.",
    "yrtsi5.",
    "yra3>",
    "yro3>",
    "yfi3.",
    "ycn2t>",
    "yca3>",
    "zi2>",
    "zy1s.",
]
_RULE = re.compile(r"^([a-z]+)(\*?)(\d)([a-z]*)([>.])$")


def _parse() -> dict[str, list[tuple[str, bool, int, str, bool]]]:
    table: dict[str, list[tuple[str, bool, int, str, bool]]] = {}
    for rule in _RULES:
        m = _RULE.match(rule)
        assert m, rule  # noqa: S101
        end, intact, n, add, cont = m.groups()
        table.setdefault(end[0], []).append((end[::-1], intact == "*", int(n), add, cont == ">"))
    return table


_TABLE = _parse()
_VOWELS = "aeiouy"


def _acceptable(word: str, remove: int) -> bool:
    rest = len(word) - remove
    if word[0] in _VOWELS:
        return rest >= 2
    return rest >= 3 and (word[1] in _VOWELS or word[2] in _VOWELS)


@functools.lru_cache(maxsize=100_000)
def lancaster(word: str) -> str:
    word = word.lower()
    intact = word
    while word and word[-1] in _TABLE:
        for end, only_intact, remove, add, cont in _TABLE[word[-1]]:
            if not word.endswith(end) or (only_intact and word != intact):
                continue
            if _acceptable(word, remove):
                word = word[: len(word) - remove] + add
                if cont:
                    break
                return word
        else:
            return word
    return word


def stem_label(label: str) -> str:
    """``Stemming.stemming``: every token stemmed, joined by spaces, punctuation dropped.

    DEPARTURE: no Stanford lemma before the stem (it needs the CoreNLP models); Lancaster already
    folds the regular plural and verb endings the lemma would.
    """
    return " ".join(lancaster(t) for t in re.findall(r"[^\W_]+", label))
