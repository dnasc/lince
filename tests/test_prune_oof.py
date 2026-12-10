"""Out-of-fold stage-1 scores for the stage1 group's training rows (#87)."""

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from lince.experiments import runner
from lince.experiments.prune_oof import fit_bundle, oof_table
from lince.experiments.second_stage import doc_folds
from lince.experiments.spec import ExperimentError, parse_experiment
from lince.features.cache import Table
from lince.ranking.disambiguate import Settings
from lince.ranking.modelcard import model_card_path
from lince.ranking.prune import check_stage1_training

COLS = ("a", "b")


def _table(docs: dict[str, int], fill=lambda d, i: (float(i), 0.0)) -> Table:
    """One mention per document, ``docs[d]`` candidates, the first is the gold."""
    xs, ys, groups, keys, segs = [], [], [], [], []
    for d, n in docs.items():
        segs.append((len(ys), len(ys) + n, [(0, e) for e in range(n)]))
        for i in range(n):
            xs.append(fill(d, i))
            ys.append(int(i == 0))
            groups.append(f"{d}:0")
            keys.append((d, 0, "g"))
    meta = {
        "key": {"split": "train", "tag_dropout": 0.3},
        "slice": {},
        "group_fps": {"stage1": "x"},
    }
    return Table(np.array(xs), np.array(ys), groups, keys, segs, COLS, len(docs), len(docs), meta)


def _parent(tmp_path: Path) -> Path:
    parent = tmp_path / "prune.cbm"
    parent.write_bytes(b"shipped model")
    card = {"features": list(COLS), "stage": "cheap", "settings": {"prune_k": 2}, "kge": None}
    Path(model_card_path(str(parent))).write_text(json.dumps(card))
    return parent


def test_fit_bundle_holds_each_document_out_of_its_fold_model(tmp_path):
    rng = np.random.default_rng(0)
    train = _table({f"d{i}": 3 for i in range(7)}, lambda d, i: (-i + rng.random(), rng.random()))
    parent = _parent(tmp_path)
    params = {"loss": "Logloss", "depth": 2, "learning_rate": 0.3, "seed": 0, "threads": 1}
    out = tmp_path / "oof"
    card, oof = fit_bundle(train, str(parent), out, 3, 5, params, extra={"check": {"x": 1}})
    assert card["oof_for"] == ["train"] and card["check"] == {"x": 1}
    assert (
        card["models_sha256"]["fold2.cbm"]
        == hashlib.sha256((out / "fold2.cbm").read_bytes()).hexdigest()
    )
    assert card["tag_dropout"] == 0.3
    assert card["parent_sha256"] == hashlib.sha256(b"shipped model").hexdigest()
    assert json.loads((out / "card.json").read_text()) == card
    fold = doc_folds(train, 3)
    for f, docs in enumerate(card["held_out"]):  # the fold scheme of second_stage, by document id
        assert docs == [
            k[0] for (lo, _, _), k in zip(train.segs, train.keys[::3], strict=True) if fold[lo] == f
        ]
    assert sorted(d for docs in card["held_out"] for d in docs) == sorted(f"d{i}" for i in range(7))
    fcard = json.loads((out / "fold1.cbm.json").read_text())
    assert fcard["features"] == list(COLS) and fcard["fold"] == 1
    assert fcard["train"]["iterations"] == 5 and fcard["train"]["early_stopping"] is None
    assert fcard["train"]["pairs"] == int((fold != 1).sum())
    assert oof.shape == (21,) and np.isfinite(oof).all()


class FoldStore:
    """``table`` returns the train table as the prune model at ``prune_model_path`` would cut it:
    fold ``k`` keeps ``k + 1`` candidates per document and writes ``k`` into column ``b``."""

    def __init__(self, docs, extra_doc=None):
        self.docs, self.extra_doc, self.calls = docs, extra_doc, []

    def table(self, s, split, tag_dropout, cache=True):
        self.calls.append((s.prune_model_path, split, tag_dropout, cache))
        k = int(Path(s.prune_model_path).stem[-1])
        docs = dict.fromkeys(self.docs, k + 1)
        if self.extra_doc and k == 1:
            docs[self.extra_doc] = 1
        t = _table(docs, lambda d, i: (float(i), float(k)))
        t.meta["key"] = {"fold model": s.prune_model_path}
        return t


def _bundle(b: Path, held_out, tag_dropout=0.3) -> Path:
    b.mkdir()
    models = [f"fold{f}.cbm" for f in range(len(held_out))]
    for m in models:
        (b / m).write_bytes(m.encode())
    card = {
        "oof_for": ["train"],
        "models": models,
        "models_sha256": {m: hashlib.sha256(m.encode()).hexdigest() for m in models},
        "tag_dropout": tag_dropout,
        "held_out": held_out,
    }
    (b / "card.json").write_text(json.dumps(card))
    return b


def test_oof_table_takes_each_document_from_the_model_that_held_it_out(tmp_path):
    docs = ["d0", "d1", "d2", "d3", "d4"]
    bundle = _bundle(tmp_path / "bundle", [["d0", "d3"], ["d1", "d4"], ["d2"]])
    store = FoldStore(docs)
    s = Settings(prune_model_path="full.cbm", stage1_score=True)
    t = oof_table(store, s, "train", 0.3, str(bundle), cache=False)
    assert [c[0] for c in store.calls] == [str(bundle / f"fold{f}.cbm") for f in range(3)]
    assert {c[1:] for c in store.calls} == {("train", 0.3, False)}
    by_doc = {t.keys[lo][0]: (hi - lo, set(t.X[lo:hi, 1])) for lo, hi, _ in t.segs}
    assert by_doc == {
        "d0": (1, {0}),
        "d1": (2, {1}),
        "d2": (3, {2}),
        "d3": (1, {0}),
        "d4": (2, {1}),
    }
    assert [t.keys[lo][0] for lo, _, _ in t.segs] == docs  # the split's document order
    assert len(t.y) == len(t.groups) == len(t.keys) == 9 and t.y.sum() == 5
    assert t.segs[-1][1] == 9 and t.meta["group_fps"] == {"stage1": "x"}
    assert len(t.meta["key"]["folds"]) == 3 and t.meta["key"]["prune_oof"]

    with pytest.raises(ValueError, match="not 'testa'"):
        oof_table(store, s, "testa", 0.0, str(bundle))
    with pytest.raises(ValueError, match="other documents"):
        oof_table(FoldStore(docs, extra_doc="d9"), s, "train", 0.3, str(bundle))
    with pytest.raises(ValueError, match="tag dropout 0.3, the train table asks for 0.0"):
        oof_table(store, s, "train", 0.0, str(bundle))
    lost = _bundle(tmp_path / "lost", [["d0"]])
    with pytest.raises(ValueError, match="in no fold"):
        oof_table(FoldStore(["d0", "d1"]), s, "train", 0.3, str(lost))
    with pytest.raises(ValueError, match="no fold models"):
        oof_table(store, s, "train", 0.3, str(_bundle(tmp_path / "empty", [])))
    (lost / "fold0.cbm").write_bytes(b"another model")  # swapped after the card was written
    with pytest.raises(ValueError, match="not the fold model"):
        oof_table(FoldStore(["d0"]), s, "train", 0.3, str(lost))
    (lost / "fold0.cbm").unlink()
    with pytest.raises(ValueError, match="missing or not the fold model"):
        check_stage1_training(
            Settings(prune_model_path="p.cbm", stage1_score=True), "train", prune_oof=str(lost)
        )


def test_guard_accepts_a_bundle_fitted_for_the_prune_model(tmp_path):
    parent = _parent(tmp_path)
    s = Settings(prune_model_path=str(parent), stage1_score=True)
    with pytest.raises(ValueError, match="card.json missing"):
        check_stage1_training(s, "train", prune_oof=str(tmp_path / "nowhere"))
    b = tmp_path / "b"
    b.mkdir()
    (b / "card.json").write_text(json.dumps({"oof_for": ["train"], "parent_sha256": "other"}))
    with pytest.raises(ValueError, match="another prune model"):
        check_stage1_training(s, "train", prune_oof=str(b))
    sha = hashlib.sha256(parent.read_bytes()).hexdigest()
    (b / "card.json").write_text(json.dumps({"oof_for": ["testa"], "parent_sha256": sha}))
    with pytest.raises(ValueError, match="'train' in oof_for"):
        check_stage1_training(s, "train", prune_oof=str(b))
    (b / "card.json").write_text(json.dumps({"oof_for": ["train"], "parent_sha256": sha}))
    check_stage1_training(s, "train", prune_oof=str(b))
    with pytest.raises(ValueError, match="another prune model"):
        check_stage1_training(
            dataclasses.replace(s, prune_model_path=None), "train", prune_oof=str(b)
        )


def test_runner_builds_the_train_table_from_the_bundle(tmp_path, monkeypatch):
    parent = _parent(tmp_path)
    b = tmp_path / "b"
    b.mkdir()
    sha = hashlib.sha256(parent.read_bytes()).hexdigest()
    (b / "card.json").write_text(json.dumps({"oof_for": ["train"], "parent_sha256": sha}))
    raw = {
        "name": "x",
        "base": {"settings": {"prune_model_path": str(parent)}},
        "variants": [{"name": "oof", "change": "+stage1", "prune_oof": str(b)}],
    }
    exp = parse_experiment(raw)
    base, oof = exp.variants
    assert oof.prune_oof == str(b) and base.prune_oof is None
    assert oof.extraction != base.extraction and oof.noop_of is None

    class StopError(Exception):
        pass

    calls = []

    def fake_oof_table(store, s, split, td, bundle, cache):
        calls.append((s.stage1_score, split, td, bundle))
        raise StopError

    class Store:
        def table(self, *a, **k):
            return None

    monkeypatch.setattr(runner, "oof_table", fake_oof_table)
    monkeypatch.setattr(runner._Session, "run", lambda *a: {})
    monkeypatch.setattr(runner, "GroupTables", lambda *a: None)
    with pytest.raises(StopError):
        runner.run_experiment(exp, kb=object(), store=Store(), work_dir=tmp_path)  # pyright: ignore[reportArgumentType]
    assert calls == [(True, "train", 0.3, str(b))]

    raw["base"] = {}
    with pytest.raises(ExperimentError, match="prune_oof needs prune_model_path"):
        parse_experiment(raw)
