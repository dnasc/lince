from lince.ranking.rerank import (
    START,
    candidate_text,
    combine,
    doc_title,
    gate,
    mention_text,
    pick_label,
    rerank_choice,
)

TEXT = (
    "SOCCER - JAPAN GET LUCKY WIN . Japan began the defence of their Asian Cup title with a win. "
    * 5
)


def test_title_stops_at_sentence():
    assert doc_title(TEXT) == "SOCCER - JAPAN GET LUCKY WIN ."
    assert doc_title("no sentence break here", 10) == "no sentenc"


def test_mention_marked_and_windowed():
    s = TEXT.index("Asian Cup")
    out = mention_text(TEXT, s, s + 9, window=100)
    assert f"{START} Asian Cup [END]" in out
    assert out.startswith("SOCCER - JAPAN GET LUCKY WIN . |")
    assert len(out) < 100 + 60 + 20


def test_no_title_when_excerpt_starts_at_doc_start():
    out = mention_text("Japan won the cup", 0, 5, window=300)
    assert out == "[START] Japan [END] won the cup"


def test_bad_span():
    import pytest

    with pytest.raises(ValueError):
        mention_text("abc", 2, 9)


def test_candidate_text():
    assert candidate_text("Pakistan", "Pakistan is a country.") == "Pakistan is a country."
    assert candidate_text("Pak", "A country.") == "Pak: A country."
    assert candidate_text("", None) == "(no description)"
    assert len(candidate_text("x", "word " * 200, max_chars=50)) <= 55


def test_pick_label():
    assert (
        pick_label(["Russia", "Russian Federation", "ru"], "Russia (Russian: ...) is a country")
        == "Russia"
    )
    assert pick_label(["foo"], "bar") == ""


def test_gate():
    assert gate([0.5, 3.0, 2.0, 9.0], 2.5) == [0, 2]
    assert gate([], 1.0) == []


def test_combine_and_choice():
    assert combine([1.0, 0.5], [0.0, 2.0], 0.5) == [1.0, 1.5]
    # gate open (top < t): CE flips the decision
    assert rerank_choice([1.0, 0.5], [0.0, 2.0], w=0.5, threshold=2.0) == 1
    # gate closed: ranker stays
    assert rerank_choice([3.0, 0.5], [0.0, 9.0], w=1.0, threshold=2.0) == 0
    # no CE scores: ranker stays
    assert rerank_choice([1.0, 0.5], None, w=1.0, threshold=2.0) == 0
    # w = 0 never changes the ranker's choice
    assert rerank_choice([1.0, 0.5], [0.0, 9.0], w=0.0, threshold=2.0) == 0
