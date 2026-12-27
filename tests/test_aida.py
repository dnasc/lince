import pytest

from lince.corpus.aida import to_document


def test_offsets_and_nil():
    text = "Japan beat Syria near Zzyzx ."
    ents = [
        {"start": 0, "end": 5, "qid": 17},
        {"start": 11, "end": 16, "qid": 858},
        {"start": 22, "end": 27, "qid": None},
    ]
    d = to_document(7, text, ents)
    assert d.id == "7"
    assert [m.surface for m in d.mentions] == ["Japan", "Syria", "Zzyzx"]
    assert all(d.text[m.start : m.end] == m.surface for m in d.mentions)
    assert d.mentions[0].gold == "http://www.wikidata.org/entity/Q17"
    assert d.mentions[2].gold is None


def test_no_entities():
    assert to_document(1, "x", None).mentions == []


def test_bad_split():
    from lince.corpus.aida import read_aida

    with pytest.raises(ValueError):
        read_aida("nope")
