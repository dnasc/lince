import importlib.util
import json
import sys
from pathlib import Path

import pytest
from bench.evaluate import gerbil_d2kb, read_docs, reference_gold

ROOT = Path(__file__).resolve().parents[1]
Q = "http://www.wikidata.org/entity/"


def _script(name: str):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_micro_f1_equals_accuracy_over_all_mentions_when_every_span_is_answered() -> None:
    pairs = [
        (Q + "Q1", Q + "Q1"),  # KB hit
        (Q + "Q2", Q + "Q3"),  # wrong entity
        (Q + "Q4", None),  # left NIL, gold in KB
        (None, None),  # NIL recognised
        (None, Q + "Q5"),  # NIL linked anyway
    ]
    scores = gerbil_d2kb(pairs)
    assert scores["micro"] == {"tp": 2, "fp": 3, "fn": 3, "p": 0.4, "r": 0.4, "f1": 0.4}
    assert scores["in_kb"] == {"tp": 1, "fp": 2, "fn": 2, "p": 0.3333, "r": 0.3333, "f1": 0.3333}
    assert scores["ee"] == {"tp": 1, "fp": 1, "fn": 1, "p": 0.5, "r": 0.5, "f1": 0.5}


def test_in_kb_precision_rises_when_the_linker_abstains_instead_of_guessing() -> None:
    scores = gerbil_d2kb([(Q + "Q1", Q + "Q1"), (Q + "Q2", None), (Q + "Q3", None)])
    assert scores["in_kb"] == {"tp": 1, "fp": 0, "fn": 2, "p": 1.0, "r": 0.3333, "f1": 0.5}
    assert scores["micro"]["f1"] == 0.3333


def test_empty_input_scores_zero() -> None:
    assert gerbil_d2kb([])["micro"] == {"tp": 0, "fp": 0, "fn": 0, "p": 0.0, "r": 0.0, "f1": 0.0}


def test_reference_gold_is_wikidata_or_the_linkers_kb() -> None:
    assert reference_gold(Q + "Q1", True, set()) == Q + "Q1"
    assert reference_gold("http://aksw.org/notInWiki/X", True, set()) is None
    assert reference_gold(None, True, set()) is None
    assert reference_gold("kb:a", False, {"kb:a"}) == "kb:a"
    assert reference_gold("kb:b", False, {"kb:a"}) is None


def test_read_docs_reads_annotated_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    path.write_text(
        json.dumps(
            {"id": "d", "text": "Paris", "mentions": [{"start": 0, "end": 5, "entity": None}]}
        )
        + "\n"
    )
    [doc] = read_docs(str(path))
    assert doc.mentions[0].gold is None


def _problem(*instances: tuple[str, int, int, str]) -> str:
    body = "".join(
        f"<ReferenceInstance>\n\t<SurfaceForm>\n\t\t{s}\n\t</SurfaceForm>\n"
        f"\t<Offset>\n{o}\n</Offset>\n<Length>\n{n}\n</Length>\n"
        f"<ChosenAnnotation>\n{a}\n</ChosenAnnotation>\n</ReferenceInstance>\n"
        for s, o, n, a in instances
    )
    return f"<ReferenceProblem>\n<ReferenceFileName>\nd1\n</ReferenceFileName>\n{body}</ReferenceProblem>"


def test_wikification_reader_keeps_crlf_offsets_and_marks_null_as_nil(tmp_path: Path) -> None:
    prep = _script("prepare_ood_corpora")
    problems, texts = tmp_path / "Problems", tmp_path / "RawTexts"
    problems.mkdir()
    texts.mkdir()
    (texts / "d1").write_bytes("AT&T\r\nCaf\xe9 in Paris".encode("cp1252"))
    (problems / "d1").write_bytes(
        _problem(
            ("AT&T", 0, 4, "http://en.wikipedia.org/wiki/AT%26T"),
            ("Paris", 14, 5, "http://en.wikipedia.org/wiki/Paris"),
            ("Café", 6, 4, "*null*"),
            ("Lyon", 14, 4, "http://en.wikipedia.org/wiki/Lyon"),  # offset off the surface
        ).encode("cp1252")
    )
    (problems / ".svn").mkdir()
    docs, dropped = prep.read_wikification(problems, texts)
    assert dropped == 1
    [doc] = docs
    assert [(m["surface"], m["gold"]) for m in doc["mentions"]] == [
        ("AT&T", "http://en.wikipedia.org/wiki/AT%26T"),
        ("Paris", "http://en.wikipedia.org/wiki/Paris"),
        ("Café", None),
    ]
    mapped = prep.to_wikidata(docs, {"AT&T": "Q35476", "Paris": ""})
    assert [m["entity"] for m in mapped[0]["mentions"]] == [Q + "Q35476", None, None]


def test_wikification_reader_rejects_an_instance_without_offset(tmp_path: Path) -> None:
    prep = _script("prepare_ood_corpora")
    (tmp_path / "P").mkdir()
    (tmp_path / "T").mkdir()
    (tmp_path / "T" / "d").write_text("x")
    (tmp_path / "P" / "d").write_text(
        "<ReferenceInstance><SurfaceForm>x</SurfaceForm></ReferenceInstance>"
    )
    with pytest.raises(ValueError, match="Offset"):
        prep.read_wikification(tmp_path / "P", tmp_path / "T")


def test_titles_come_from_wikipedia_and_dbpedia_uris_only() -> None:
    prep = _script("prepare_ood_corpora")
    assert prep.title("http://dbpedia.org/resource/New_York_City") == "New York City"
    assert prep.title("http://en.wikipedia.org/wiki/AT%26T") == "AT&T"
    assert prep.title("http://aksw.org/notInWiki/X") is None


def test_strict_variant_scores_an_unlinked_mention_as_a_miss_only() -> None:
    pairs = [
        (Q + "Q1", Q + "Q1"),
        (Q + "Q2", Q + "Q3"),
        (Q + "Q4", None),
        (None, None),
        (None, Q + "Q5"),
    ]
    strict = gerbil_d2kb(pairs)["strict"]
    assert strict["micro"] == {"tp": 1, "fp": 2, "fn": 4, "p": 0.3333, "r": 0.2, "f1": 0.25}
    assert strict["in_kb"] == gerbil_d2kb(pairs)["in_kb"]
    assert strict["ee"] == {"tp": 0, "fp": 0, "fn": 2, "p": 0.0, "r": 0.0, "f1": 0.0}


class _Response:
    def __init__(self, payload: dict) -> None:
        self.body = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def read(self, *args) -> bytes:
        return self.body


def test_titles_to_qids_credits_every_title_that_reaches_a_page(monkeypatch) -> None:
    mapping = _script("map_gold_wikidata")
    payload = {
        "query": {
            "normalized": [{"from": "paris", "to": "Paris"}],
            "redirects": [
                {"from": "Atlanta, Georgia", "to": "Atlanta"},
                {"from": "Paris", "to": "Paris, France"},
            ],
            "pages": [
                {"title": "Atlanta", "pageprops": {"wikibase_item": "Q23556"}},
                {"title": "Paris, France", "pageprops": {"wikibase_item": "Q90"}},
                {"title": "Nowhere", "missing": True},
            ],
        }
    }
    monkeypatch.setattr(mapping.urllib.request, "urlopen", lambda *a, **k: _Response(payload))
    monkeypatch.setattr(mapping.time, "sleep", lambda s: None)
    assert mapping.titles_to_qids(["Atlanta", "Atlanta, Georgia", "paris", "Nowhere"]) == {
        "Atlanta": "Q23556",
        "Atlanta, Georgia": "Q23556",
        "paris": "Q90",
    }
