"""Error categories and confidence tables of bench/error_split.py, on synthetic dump rows."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from lince.core.document import Document, Mention

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def es(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "bench"))
    return importlib.import_module("error_split")


def cand(q, scores, prior=0.1, logpr=1.0):
    return [q, list(scores), prior, logpr, 0.0, 0.0, 0.0, 0.0, 0]


def rec(**kw):
    r = {
        "doc": "d",
        "start": 0,
        "surface": "Leeds",
        "gold": "Qg",
        "pred": ["Qp"],
        "cands": [cand("Qp", [2.0]), cand("Qg", [1.0])],
        "gold_in_pool": True,
        "gold_in_kept": True,
        "gold_coarse": "LOC",
        "gold_desc": "",
        "cand_coarse": {"Qp": "LOC", "Qg": "LOC"},
        "cand_desc": {},
        "score_adj": False,
    }
    return r | kw


def cat(es, r, others=()):
    return es.category(r, 0, [*others, r])


def test_recall_categories_and_correct(es):
    assert cat(es, rec(pred=["Qg"])) is None
    assert cat(es, rec(gold_in_pool=False, gold_in_kept=False, cands=[])) == "no_candidate"
    assert cat(es, rec(gold_in_kept=False, cands=[cand("Qp", [1.0])])) == "pruned"


def test_coref_needs_an_earlier_longer_mention_linked_to_the_gold(es):
    long = rec(start=0, surface="Leeds United", pred=["Qg"])
    assert cat(es, rec(start=20), [long]) == "coref"
    assert cat(es, rec(start=20), [long | {"pred": ["Qx"]}]) != "coref"
    assert cat(es, rec(start=20), [long | {"start": 40}]) != "coref"
    assert cat(es, rec(start=20), [long | {"surface": "Leeds"}]) != "coref"


def test_team_vs_team_and_metonymy(es):
    teams = {"Qp": "Leeds United is a football club", "Qg": "Leeds Rhinos rugby team"}
    assert cat(es, rec(gold_coarse="ORG", gold_desc=teams["Qg"], cand_desc=teams)) == (
        "team_vs_team"
    )
    place_gold = rec(cand_coarse={"Qp": "ORG"}, cand_desc={"Qp": teams["Qp"]})
    assert cat(es, place_gold) == "metonymy"
    team_gold = rec(gold_coarse="ORG", gold_desc=teams["Qg"])
    assert cat(es, team_gold) == "metonymy"
    company = rec(gold_coarse="ORG", gold_desc=teams["Qg"], cand_coarse={"Qp": "ORG"})
    assert cat(es, company) != "metonymy"


def test_a_person_described_by_their_club_is_no_team(es):
    assert not es.is_team("an English football player for Leeds United club", "PER")
    assert es.is_team("Leeds United F.C. is a club", "ORG")
    assert not es.is_team(None, "ORG")


def test_type_mismatch_popular_and_other(es):
    assert cat(es, rec(cand_coarse={"Qp": "PER"})) == "type_mismatch"
    assert cat(es, rec(cand_coarse={"Qp": "NONE"})) != "type_mismatch"
    by_prior = rec(cands=[cand("Qp", [2.0], prior=0.5), cand("Qg", [1.0], prior=0.2)])
    assert cat(es, by_prior) == "popular"
    by_pr = rec(cands=[cand("Qp", [2.0], logpr=3.0), cand("Qg", [1.0], logpr=1.5)])
    assert cat(es, by_pr) == "popular"
    assert cat(es, rec()) == "other"


def test_score_adjacent_marks_results_rows(es):
    text = "Leeds 2 Chelsea 1 , said the manager of Arsenal on Friday in a long statement ."
    spans = [("Leeds", 0), ("Chelsea", 8), ("Arsenal", 40)]
    doc = Document("d", text, [Mention(s, s + len(w), w) for w, s in spans])
    assert [es.score_adjacent(doc, i) for i in range(3)] == [True, True, False]
    doc.mentions.reverse()
    assert [es.score_adjacent(doc, i) for i in range(3)] == [False, True, True]


def test_category_table_counts_per_model(es):
    recs = [
        rec(pred=["Qg", "Qg"], cands=[cand("Qp", [1.0, 1.0]), cand("Qg", [2.0, 2.0])]),
        rec(pred=["Qp", "Qg"], cands=[cand("Qp", [2.0, 1.0]), cand("Qg", [1.5, 2.0])]),
        rec(pred=[None, None], cands=[], gold_in_pool=False, gold_in_kept=False, score_adj=True),
    ]
    out = es.category_table(recs)
    rows = {line.split(" | ")[0].strip("| "): line for line in out.splitlines()}
    assert rows["no_candidate"] == "| no_candidate | 1 | 1 | 75.0% | +33.33 | 0 | 1 |"
    assert rows["other"] == "| other | 1 | 0 | 25.0% | +16.67 | 1 | 0 |"
    assert rows["total"] == "| total | 2 | 1 | 100.0% | +50.00 | 1 | 1 |"


def gate_recs(n=20):
    """Top score k for mention k; the lowest four are wrong, two of them with the gold scored."""
    out = []
    for k in range(n):
        wrong = k < 4
        out.append(
            rec(
                pred=["Qp" if wrong else "Qg"],
                cands=[cand("Qp", [float(k)]), *([cand("Qg", [k - 0.5])] if k % 2 else [])],
                gold_in_kept=bool(k % 2) or not wrong,
                gold_in_pool=bool(k % 2) or not wrong,
            )
        )
    return out


def test_decile_and_gate_tables(es):
    recs = gate_recs()
    dec = es.decile_table(recs).splitlines()
    assert dec[2] == "| 1 | [0.00, 1.00] | 2 | 0.000 | 2 | 1 |"
    assert dec[4] == "| 3 | [4.00, 5.00] | 2 | 1.000 | 0 | 0 |"
    cuts = es.share_cuts(recs, 0, (0.1, 0.2))
    assert cuts == [("10% (t 2.00)", 2.0), ("20% (t 4.00)", 4.0)]
    gate = es.gate_table(recs, 0, es.top_score, cuts).splitlines()
    assert gate[2] == "| 10% (t 2.00) | 10.0% | 0.000 | 2 | 50.0% | 1 | +5.00 | 0.889 |"
    assert gate[3] == "| 20% (t 4.00) | 20.0% | 0.000 | 4 | 100.0% | 2 | +10.00 | 1.000 |"
    none = es.gate_table(recs, 0, es.top_score, [("-", -1.0)]).splitlines()
    assert none[2] == "| - | 0.0% | - | 0 | 0.0% | 0 | +0.00 | 0.800 |"


def test_margin(es):
    assert es.margin(rec(), 0) == 1.0
    assert es.margin(rec(cands=[cand("Qp", [2.0])]), 0) == float("inf")
    assert es.margin(rec(cands=[]), 0) == float("-inf")
    assert es.top_score(rec(cands=[]), 0) == float("-inf")


def test_confidence_report_prints_every_table(es, capsys):
    es.confidence_report(
        [
            r | {"pred": r["pred"] * 2, "cands": [[c[0], c[1] * 2, *c[2:]] for c in r["cands"]]}
            for r in gate_recs()
        ]
    )
    out = capsys.readouterr().out
    assert "top-score deciles (model 0)" in out
    assert "(model 1)" in out
    assert "gate on margin" in out
