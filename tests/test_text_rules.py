"""Pinned values of the mention-label rules and the n-gram similarity (#271), in Python and Rust."""

import pytest

from lince.core import text as T
from lince.index.candidates import is_acronym

core = pytest.importorskip("lince_core")
IMPLS = [pytest.param(T, id="py"), pytest.param(core, id="rs")]

PREPROCESS = [
    ("  U.S. ", "US"),
    ("U.S.A.", "USA"),
    ("EUROPEAN UNION", "European union"),
    ("european union", "European union"),
    ("NATO", "NATO"),
    ("ABCDE", "Abcde"),
    ("abcde", "Abcde"),
    ("abcd", "abcd"),
    ("ABC12", "Abc12"),
    ("12345", "12345"),
    ("AB-CDE", "Ab cde"),
    ("Barack_Obama", "Barack Obama"),
    ("U-2", "U 2"),
    ("abc_def", "Abc def"),
    ("#1,000.5", "10005"),
    ("iPhone", "i Phone"),
    ("McDonald's", "Mc Donald's"),
    ("AlexanderTheGreat", "Alexander The Great"),
    ("HelloWorld Again", "HelloWorld Again"),
    ("naïveTest", "naïve Test"),
    ("aÉb", "aÉb"),
    ("aB\u00a0cD", "a B\u00a0c D"),
    ("x\tY", "x\tY"),
    (" eBay", "e Bay"),
    ("ÉCOLE NORMALE", "École normale"),
    ("Straße", "Straße"),
    ("ǆungla", "Ǆungla"),
    ("ΣΊΣΥΦΟΣ", "Σίσυφος"),
    ("_", " "),
    ("\x1fiPod\x1c", "i Pod"),
]

AFFIX = [
    ("Apple Inc", "Apple"),
    ("Apple  Inc", "Apple"),
    ("Apple Inc.", "Apple Inc."),
    ("Apple Inc ", "Apple Inc"),
    ("Apple Corp Ltd", "Apple Corp"),
    ("Ltd Co", "Ltd"),
    (" Co", ""),
    ("Costco", "Costco"),
]

NGRAM = [
    ("", "", 1.0),
    ("", "x", 0.0),
    ("ab", "ba", 0.0),
    ("ab", "abcdef", 0.3333333333333333),
    ("\0ab", "ab", 0.0),
    # an n-gram pair that is padding on both sides costs 0 (the old code divided by zero)
    ("\0abc", "\0abd", 0.9166666666666666),
    ("\0ab", "\0ab", 1.0),
    ("abc", "abd", 0.8888888888888888),
    ("aaa", "aaaa", 0.75),
    ("Berlin", "Merlin", 0.6944444444444444),
    ("Paris", "paris", 0.6333333333333333),
    ("Sao Paulo", "São Paulo", 0.8703703703703703),
    ("Washington", "Washingtn", 0.8666666666666667),
    ("Obama", "Barack Obama", 0.33333333333333337),
    ("Bayern", "Bayern Munich", 0.46153846153846156),
]


@pytest.mark.parametrize("m", IMPLS)
@pytest.mark.parametrize(("raw", "want"), PREPROCESS)
def test_preprocess(m, raw, want):
    assert m.preprocess(raw) == want


@pytest.mark.parametrize("m", IMPLS)
@pytest.mark.parametrize(("raw", "want"), AFFIX)
def test_clean_corporation_affix(m, raw, want):
    assert m.clean_corporation_affix(raw) == want


@pytest.mark.parametrize("m", IMPLS)
@pytest.mark.parametrize(("a", "b", "want"), NGRAM)
def test_ngram_similarity_bits(m, a, b, want):
    assert m.ngram_similarity(a, b) == want
    assert m.ngram_similarity(b, a) == want


@pytest.mark.parametrize("m", IMPLS)
def test_heuristic_expansion_takes_the_shortest_container(m):
    seen: list[str] = []
    got = [
        m.heuristic_expansion(seen, t)
        for t in ["Barack H Obama", "Obama Jr", "Obama", "Bama", "Bama", "US", "U"]
    ]
    assert got == ["Barack H Obama", "Obama Jr", "Obama Jr", "Bama", "Bama", "US", "US"]
    assert seen == ["Barack H Obama", "Obama Jr", "Bama", "US"]


def test_domain_whitelist_holds_the_dbpedia_domain_types():
    white = T.domain_whitelist()
    assert len(white) == 6 and "http://dbpedia.org/ontology/Place" in white


def test_is_acronym():
    assert is_acronym("NATO") and not is_acronym("NATOS") and not is_acronym("12")
