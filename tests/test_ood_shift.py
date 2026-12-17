"""Pairwise SHAP attribution and shift statistics of bench/ood_shift.py, on synthetic rows."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ood(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    return importlib.import_module("bench.ood_shift")


def test_segments_split_contiguous_mentions(ood):
    assert ood.segments(["a:0", "a:0", "a:1", "b:0", "b:0"]) == [(0, 2), (2, 3), (3, 5)]
    assert ood.segments([]) == []


def test_argmax_correct_counts_gold_on_top(ood):
    scores = np.array([0.9, 0.1, 0.2, 0.8, 0.5])
    y = np.array([1, 0, 1, 0, 0])
    assert ood.argmax_correct(scores, y, [(0, 2), (2, 4), (4, 5)]) == 1


def test_group_sums_and_share(ood):
    shap = np.array([[1.0, -2.0, 3.0], [-1.0, 0.0, 1.0]])
    names, gs = ood.group_sums(shap, ["a1", "b1", "a2"], lambda c: c[0])
    assert names == ["a", "b"]
    assert gs.tolist() == [[4.0, -2.0], [0.0, 0.0]]
    assert ood.abs_share(gs).tolist() == pytest.approx([2 / 3, 1 / 3])
    assert ood.abs_share(np.zeros((2, 2))).tolist() == [0.0, 0.0]


def test_pairwise_errors_and_correct_links(ood):
    # mention 1: wrong (row 1 on top, gold row 0); mention 2: right, runner-up row 3;
    # mention 3: no gold row, skipped; mention 4: one candidate, no runner-up
    scores = np.array([1.0, 2.0, 3.0, 1.0, 5.0, 4.0])
    y = np.array([1, 0, 1, 0, 0, 1])
    gs = np.array([[0.5, 0.5], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    pw = ood.pairwise(scores, gs, y, [(0, 2), (2, 4), (4, 5), (5, 6)])
    assert [d.tolist() for d in pw["err"]] == [[1.5, -0.5]]
    assert pw["err_gap"] == [1.0]
    assert [d.tolist() for d in pw["ok"]] == [[2.0, 0.0]]
    assert pw["ok_gap"] == [2.0]
    assert ood.decisive(pw["err"], pw["err_gap"], 2).tolist() == [1, 0]
    assert ood.decisive(pw["ok"], pw["ok_gap"], 2).tolist() == [0, 0]
    assert ood.decisive([], [], 3).tolist() == [0, 0, 0]


def test_smd_is_zero_on_flat_columns(ood):
    a = np.array([[0.0, 1.0], [2.0, 1.0]])
    b = np.array([[2.0, 1.0], [4.0, 1.0]])
    assert ood.smd(a, b).tolist() == [2.0, 0.0]


def test_shift_table_orders_by_largest_shift(ood):
    gold = {
        "ref": np.array([[0.0, 0.0], [2.0, 1.0]]),
        "ood": np.array([[0.0, 4.0], [2.0, 5.0]]),
    }
    out = ood.shift_table(gold, ["ref", "ood"], ["a", "b"], lambda c: c.upper(), top=1)
    assert out.splitlines()[-1] == "| b | B | +8.00 |"


def cand(q, score, prior=0.1):
    return [q, [score], prior, 1.0, 0.0, 0.0, 0.0, 0.0, 0]


def rec(start, pred, cands, **kw):
    r = {
        "doc": "d",
        "start": start,
        "mi": start,
        "surface": "Leeds",
        "in_kb": True,
        "gold": "Qg",
        "pred": [pred],
        "cands": cands,
        "gold_in_pool": True,
        "gold_in_kept": True,
        "gold_s1_rank": 1,
        "gold_coarse": "LOC",
        "gold_desc": "",
        "cand_coarse": {"Qp": "LOC", "Qg": "LOC"},
        "cand_desc": {},
    }
    return r | kw


def test_dump_rows_split_and_confidence(ood):
    recs = [
        rec(0, "Qg", [cand("Qg", 5.0), cand("Qp", 1.0)]),
        rec(1, "Qg", [cand("Qg", 3.0), cand("Qp", 1.0)]),
        rec(2, "Qp", [cand("Qp", 4.0), cand("Qg", 2.0)]),
        rec(3, "Qp", [cand("Qp", 0.5)], gold_in_pool=False, gold_in_kept=False),
        rec(4, "Qp", [], gold_in_kept=False, gold_s1_rank=12, surface="Acme Corp"),
        rec(5, None, [], in_kb=False, gold=None),
    ]
    ref: dict = {}
    split, conf = ood.dump_rows("c", recs, 0, ref)
    assert split == ["c", 0, 5, 2, 2, 1, "66.7%"]
    # the confident cut is the median top score of correct links (4.0): the ranking error (top
    # 4.0, margin 2) and the no-candidate one (top 0.5, single candidate) are the scored errors
    assert conf == ["c", 0, 2, "4.00", "2.25", "50.0%", "100.0%"]
    assert ref == {0: [5.0, 3.0]}


def test_recall_misses_and_suffixes(ood):
    recs = [
        rec(0, "Qp", [], gold_in_pool=False, gold_in_kept=False, surface="J.P. Morgan and Co Inc "),
        rec(1, "Qp", [], gold_in_pool=False, gold_in_kept=False, surface="Salomon International"),
        rec(2, "Qp", [], gold_in_pool=False, gold_in_kept=False, surface="Alex. Brown Inc ABSB"),
        rec(3, "Qp", [], gold_in_kept=False, gold_s1_rank=12),
        rec(4, "Qg", [cand("Qg", 1.0)]),
    ]
    m = ood.recall_misses(recs)
    assert (m["no_candidate"], m["pruned"], m["pruned_ranks"]) == (3, 1, [12])
    assert m["suffix"] == ["J.P. Morgan and Co Inc"]


def test_table_renders_markdown(ood):
    assert ood.table(["a", "b"], [[1, "x"]]) == "| a | b |\n|---|---|\n| 1 | x |"
