"""MAG candidate rules on a synthetic KB: acronym-first alias lookup and the stem fallback."""

import dataclasses

import pytest

from lince.core.document import Document
from lince.core.stem import lancaster, stem_label
from lince.engines.annotate import rust_blockers
from lince.features.cache import extraction_settings
from lince.index.candidates import is_acronym
from lince.kb.store import KnowledgeBase
from lince.ranking.disambiguate import Disambiguator, Settings
from tests.test_kb import ALT, LABEL, TYPE, O, R, nt

KB = [
    (R + "UN_(band)", LABEL, "@UN"),
    (R + "UN_(band)", TYPE, O + "Organisation"),
    (R + "United_Nations", LABEL, "@United Nations"),
    (R + "United_Nations", ALT, "@UN"),
    (R + "United_Nations", TYPE, O + "Organisation"),
    (R + "Unesco", LABEL, "@Unesco"),
    (R + "Unesco", ALT, "@Un"),
    (R + "Unesco", TYPE, O + "Organisation"),
    (R + "NATO", LABEL, "@NATO"),
    (R + "NATO", TYPE, O + "Organisation"),
    (R + "Tibet", LABEL, "@Tibet"),
    (R + "Tibet", ALT, "@Tibet"),
    (R + "Tibet", TYPE, O + "Place"),
    (R + "Germ", LABEL, "@Germ"),
    (R + "Germ", ALT, "@Germ"),
    (R + "Germ", TYPE, O + "Place"),
    (R + "Tibet", O + "partOf", R + "Germ"),
]


@pytest.fixture(params=["sql", "memindex"])
def kb(tmp_path, request):
    f = tmp_path / "kb.nt"
    f.write_text(nt(KB), encoding="utf-8")
    k = KnowledgeBase(tmp_path / "kb.duckdb")
    k.ingest([f])
    if request.param == "memindex":
        k.load_index()
    yield k
    k.close()


def cands(kb, text, **kw) -> dict[str, set[str]]:
    doc = Document.from_annotated(text)
    per_mention, _, _ = Disambiguator(kb, Settings(**kw)).candidates_only(doc)
    uris = kb.uris(e for c in per_mention for e in c)
    return {m.surface: {uris[e] for e in c} for m, c in zip(doc.mentions, per_mention, strict=True)}


def test_acronym_first_takes_the_all_caps_alias_and_skips_the_label_search(kb):
    text = "<entity>UN</entity> met."
    assert cands(kb, text) == {"UN": {R + "UN_(band)"}}
    # the alias "Un" of Unesco has the same key but is not an acronym
    assert cands(kb, text, acronym=True) == {"UN": {R + "United_Nations"}}


def test_acronym_rule_falls_back_to_the_label_search_when_no_alias_matches(kb):
    assert cands(kb, "<entity>NATO</entity>.", acronym=True) == {"NATO": {R + "NATO"}}


def test_is_acronym_follows_mag():
    assert is_acronym("UN") and is_acronym("U.S.") and is_acronym("FC1")
    assert not is_acronym("Un") and not is_acronym("NASAX") and not is_acronym("1996")


def test_stem_fallback_keeps_java_similarity_filter(kb):
    # "German" stems to "germ"; the hit "Germ" is filtered against "German" (sim 0.67 < 0.87)
    assert cands(kb, "<entity>German</entity>.", stem_fallback=True) == {"German": set()}
    # with a looser threshold the stemmed search is what finds "Tibet" (sim 0.71)
    text = "<entity>Tibetan</entity>."
    assert cands(kb, text, threshold_trigram=0.7) == {"Tibetan": set()}
    got = cands(kb, text, threshold_trigram=0.7, stem_fallback=True)
    assert got == {"Tibetan": {R + "Tibet"}}


def test_lancaster_matches_the_paice_husk_reference():
    # NLTK's LancasterStemmer doctests, same rule table
    cases = {
        "maximum": "maxim",
        "presumably": "presum",
        "multiply": "multiply",
        "provision": "provid",
        "owed": "ow",
        "ear": "ear",
        "saying": "say",
        "crying": "cry",
        "string": "string",
        "meant": "meant",
        "cement": "cem",
    }
    assert {w: lancaster(w) for w in cases} == cases
    assert stem_label("Olympic Games, 1996") == "olymp gam 1996"
    assert stem_label("...") == ""


def test_both_rules_default_off_and_keep_old_cache_keys():
    s = Settings()
    assert not s.acronym and not s.stem_fallback
    assert "acronym" not in extraction_settings(s)
    on = extraction_settings(dataclasses.replace(s, acronym=True, stem_fallback=True))
    assert on["acronym"] and on["stem_fallback"]


def test_rust_engine_refuses_the_mag_rules():
    s = Settings(algorithm="ranker", graph_mode="fast")
    assert rust_blockers(s) == []
    assert rust_blockers(dataclasses.replace(s, acronym=True, stem_fallback=True)) == [
        "acronym is set",
        "stem_fallback is set",
    ]
