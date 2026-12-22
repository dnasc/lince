"""Lince's own mention normalisation (``Settings.mention_norm = "lince"``, #271)."""

import pytest

from lince.core.document import Document, Mention
from lince.core.mention import clean, fold, ngram_similarity, without_possessive
from lince.core.settings import Settings
from lince.ranking.disambiguate import Disambiguator
from tests.test_kb import R
from tests.test_pinned_state import make_kb


def test_clean_keeps_case_and_unifies_unicode_forms():
    assert clean("  ﬁnal\u2019s \u2013 NEW\tYORK ") == "final's - NEW YORK"


def test_fold_compares_case_accents_and_punctuation_away():
    assert fold("Emperor  TAISHŌ") == "emperor taisho"
    assert fold("U.S.-led") == "u s led"
    assert fold("...") == ""


def test_ngram_similarity_follows_kondraks_definition():
    assert ngram_similarity("berlin", "berlin") == 1.0
    assert ngram_similarity("", "") == 1.0 and ngram_similarity("a", "") == 0.0
    # padded n-grams of "abc"/"abd" match 3 + 3 + 2 of 9 positions
    assert ngram_similarity("abc", "abd") == pytest.approx(8 / 9)
    assert ngram_similarity("abc", "abd") == ngram_similarity("abd", "abc")
    assert ngram_similarity("berlin", "berlins") > ngram_similarity("berlin", "merlin")
    assert ngram_similarity("ab", "abcdef") == pytest.approx(6 / 18)


def test_only_a_possessive_is_dropped():
    assert without_possessive("Germany's") == "Germany"
    assert without_possessive("'s") is None
    assert without_possessive("Wales") is None


def test_lince_needs_name_expansion_off():
    with pytest.raises(ValueError, match="leaves name expansion to coref"):
        Settings(mention_norm="lince")
    with pytest.raises(ValueError, match="mention_norm: unknown"):
        Settings(mention_norm="other")


@pytest.fixture
def kb(tmp_path):
    kb = make_kb(tmp_path)
    yield kb
    kb.close()


def _cands(kb, surface: str, **kw) -> set[str]:
    s = Settings(heuristic_expansion=False, common_entities=True, mention_norm="lince", **kw)
    doc = Document("d", surface, [Mention(0, len(surface), surface)])
    per, _, _ = Disambiguator(kb, s)._candidates(doc)
    return set(kb.uris(per[0]).values())


def test_lince_finds_labels_whatever_their_case_and_possessive(kb):
    assert R + "Berlin" in _cands(kb, "BERLIN")
    assert R + "Germany" in _cands(kb, "Germany\u2019s")
    assert R + "Emperor_Taishō" in _cands(kb, "emperor taisho")
