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


def test_table_renders_markdown(ood):
    assert ood.table(["a", "b"], [[1, "x"]]) == "| a | b |\n|---|---|\n| 1 | x |"
