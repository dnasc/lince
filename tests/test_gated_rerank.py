"""The replay and the selection rule of bench/gated_rerank.py, on synthetic dump rows."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def gr(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "bench"))
    return importlib.import_module("gated_rerank")


def row(top: float, second: float, ce_gold: float, gold="g", in_kb=True, n=2):
    cands = [["p", top], ["g", second]][:n]
    return {
        "gold": gold,
        "in_kb": in_kb,
        "cands": [cands],
        "n_cands": [n],
        "ce": {"p": 0.0, "g": ce_gold} if n > 1 else {},
    }


def test_pick_follows_the_served_gate(gr):
    r = row(1.0, 0.5, 2.0)
    assert gr.pick(r, 0, t=0.5, w=1.0) == "p"
    assert gr.pick(r, 0, t=2.0, w=1.0) == "g"
    assert gr.pick(r, 0, t=2.0, w=0.1) == "p"
    assert gr.pick(row(1.0, 0.5, 9.0, n=1), 0, t=9.0, w=1.0) == "p"
    assert gr.pick({"cands": [[]], "n_cands": [0], "ce": {}}, 0, 9.0, 1.0) is None


def test_accuracy_gated_share_and_cut(gr):
    rows = [row(1.0, 0.5, 2.0), row(3.0, 0.0, 0.0, gold="p"), row(5.0, 0.0, 0.0, in_kb=False)]
    assert gr.accuracy(rows, 0, float("-inf"), 0.0) == 50.0
    assert gr.accuracy(rows, 0, 2.0, 1.0) == 100.0
    assert gr.gated(rows, 0, 2.0) == pytest.approx(100 / 3)
    assert gr.cut(rows, 0, 0.0) == 1.0
    assert gr.cut(rows, 0, 0.5) == 3.0


def test_choose_grid_picks_on_testa_and_applies_the_adoption_rule(gr):
    # Testa: one in three mentions is fixable by the CE at any weight >= 0.5 once gated.
    testa = [row(1.0, 0.7, 1.0), row(5.0, 0.0, 0.0, gold="p"), row(6.0, 0.0, 0.0, gold="p")]
    ood = [row(1.0, 0.7, -5.0, gold="p")]
    res = gr.choose_grid({"testa": testa, "kore50": ood}, 1)
    c = res["chosen"]
    assert c["testa_gain"] == pytest.approx(100 / 3, abs=1e-3)
    # A cut puts int(share * n) mentions below it: 0.4 is the first share that gates one of three.
    assert c["share"] == 0.4
    assert c["w"] == 0.5
    assert res["corpora"]["testa"][0]["gated"] == 100.0
    assert res["ood_pooled_gain"] == 0.0
    assert res["adopt"] is True
    hurt = [row(1.0, 0.7, 1.0, gold="p")]
    assert gr.choose_grid({"testa": testa, "reuters128": hurt}, 1)["adopt"] is False


def test_no_testa_gain_is_not_adopted(gr):
    testa = [row(1.0, 0.7, -1.0, gold="p"), row(5.0, 0.0, 0.0, gold="p")]
    res = gr.choose_grid({"testa": testa}, 1)
    assert res["chosen"]["testa_gain"] == 0.0
    assert res["adopt"] is False
