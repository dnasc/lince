"""Content-hash feature cache, experiment YAML parsing, and an end-to-end run on the toy KG."""

import dataclasses
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest

from lince.experiments.report import AIDA_PRIOR_NOTE, render_markdown
from lince.experiments.runner import run_experiment
from lince.experiments.second_stage import doc_folds, oof_scores
from lince.experiments.spec import ExperimentError, load_experiment, parse_experiment
from lince.features import cache
from lince.features.cache import FeatureStore, Table
from lince.features.registry import SECOND_COLUMNS, feature_columns, switch_off, switch_on
from lince.project.builder import build_project
from lince.project.project import Project
from lince.project.training import build_prior, train_project
from lince.ranking.disambiguate import Settings
from lince.ranking.prune import check_stage1_training

TOY = Path(__file__).parent.parent / "examples" / "toy_kg"


class FakeKB:
    def fingerprint(self):
        return {"version": 0, "entities": 10}


@pytest.fixture
def store(tmp_path, monkeypatch):
    corpus = tmp_path / "c.jsonl"
    corpus.write_text('{"id": "d", "text": "x", "mentions": []}\n')
    calls = []

    def fake_extract(self, s, spec, tag_dropout, stage, parts):
        calls.append(s)
        cols = feature_columns(dataclasses.replace(s, drop_features=()))
        x = np.arange(4 * len(cols), dtype=float).reshape(4, len(cols))
        return Table(
            x,
            np.array([1, 0, 1, 0]),
            ["a:0", "a:0", "a:1", "a:1"],
            [],
            [],
            cols,
            2,
            2,
            {
                "key": parts,
                "slice": cache.slice_settings(dataclasses.replace(s, drop_features=())),
                "group_fps": cache.group_fps(s),
            },
        )

    monkeypatch.setattr(FeatureStore, "_extract", fake_extract)
    st = FeatureStore(FakeKB(), root=tmp_path / "cache", log=lambda *_: None)
    st.calls, st.corpus = calls, str(corpus)
    return st


def test_key_changes_with_contents_not_mtime(store, tmp_path, monkeypatch):
    s = Settings()
    k0 = store.key(s, store.corpus)[0]
    assert store.key(s, store.corpus)[0] == k0
    Path(store.corpus).touch()  # mtime only
    assert store.key(s, store.corpus)[0] == k0
    # the extraction code enters as its version and golden digest (tests/test_feature_golden.py),
    # the KB build as INGEST_VERSION; no source text
    parts = store.key(s, store.corpus)[1]
    assert parts["feature_version"] == cache.FEATURE_VERSION and "source" not in parts
    assert parts["feature_digest"] == cache.FEATURE_DIGESTS[cache.FEATURE_VERSION]
    v = cache.FEATURE_VERSION
    monkeypatch.setattr(cache, "FEATURE_DIGESTS", {**cache.FEATURE_DIGESTS, v + 1: "new"})
    monkeypatch.setattr(cache, "FEATURE_VERSION", v + 1)
    assert store.key(s, store.corpus)[0] != k0
    monkeypatch.undo()
    monkeypatch.setattr(cache, "FEATURE_DIGESTS", {v: "edited in place"})
    assert store.key(s, store.corpus)[0] != k0  # an overwritten pin still moves the key
    monkeypatch.undo()
    monkeypatch.setattr(cache, "INGEST_VERSION", cache.INGEST_VERSION + 1)
    assert store.key(s, store.corpus)[0] != k0
    monkeypatch.undo()
    # corpus content, KB, candidate-shaping settings, dropout, stage
    Path(store.corpus).write_text('{"id": "e", "text": "y", "mentions": []}\n')
    assert store.key(s, store.corpus)[0] != k0
    k1 = store.key(s, store.corpus)[0]
    assert store.key(dataclasses.replace(s, prior_k=7), store.corpus)[0] != k1
    assert store.key(s, store.corpus, tag_dropout=0.3)[0] != k1
    assert store.key(s, store.corpus, stage="cheap")[0] != k1
    store._fp = {"version": 1, "entities": 10}
    assert store.key(s, store.corpus)[0] != k1
    store._fp = None
    # sliceable groups, drops and the model do NOT change the key
    same = dataclasses.replace(
        s,
        team_path="t",
        type_path="y",
        gnn_path="g",
        doc_context=True,
        graph_extra=("pr",),
        drop_features=("-graph",),
        model_path="m.cbm",
    )
    assert store.key(same, store.corpus)[0] == k1


def test_cache_entry_does_not_name_a_module(store):
    """FEATURE_VERSION survives a move of ``Table``, so the entry must not pickle its module path."""
    s = Settings()
    t = store.table(s, store.corpus)
    names = []

    class Spy(pickle.Unpickler):
        def find_class(self, module, name):
            names.append(module)
            return super().find_class(module, name)

    with store.path(s, store.corpus).open("rb") as f:
        Spy(f).load()
    assert names and not [m for m in names if m.split(".")[0] == "lince"]
    store.stats["hit"] = 0
    again = store.table(s, store.corpus)
    assert store.stats["hit"] == 1 and isinstance(again, Table)
    assert np.array_equal(again.X, t.X) and again.columns == t.columns and again.meta == t.meta


@pytest.mark.parametrize(
    "damage",
    [
        lambda raw: raw[: len(raw) // 2],  # truncated
        lambda raw: b"not a pickle",
        lambda raw: pickle.dumps({"X": 1}),  # other fields
        lambda raw: pickle.dumps(["a", "list"]),
    ],
)
def test_an_unreadable_entry_is_a_miss(store, damage):
    s = Settings()
    store.table(s, store.corpus)
    f = store.path(s, store.corpus)
    f.write_bytes(damage(f.read_bytes()))
    logged = []
    store.log = logged.append
    t = store.table(s, store.corpus)
    assert store.stats["extract"] == 2 and t.columns
    assert any("unreadable cache entry" in m for m in logged)
    store.table(s, store.corpus)
    assert store.stats["extract"] == 2  # the rewritten entry is read again


def test_ablation_variants_reuse_the_superset_table(store, tmp_path):
    full = Settings(team_path="t", type_path="y", graph_extra=("pr", "ppr"))
    t1 = store.table(full, store.corpus)
    assert len(store.calls) == 1
    for variant in (
        switch_off(full, "graph"),
        switch_off(full, "types"),
        dataclasses.replace(full, graph_extra=("pr",)),
        Settings(),
        full,
    ):
        t = store.table(variant, store.corpus)
        assert t.columns == t1.columns  # same entry, sliced by the caller
        sub = feature_columns(variant)
        assert t.select(sub).shape == (4, len(sub))
    assert len(store.calls) == 1 and store.stats["extract"] == 1
    # a group the entry lacks forces ONE extraction of the union, which then serves both
    wider = dataclasses.replace(full, gnn_path="g")
    t2 = store.table(wider, store.corpus)
    assert len(store.calls) == 2 and set(t1.columns) < set(t2.columns)
    assert (
        store.calls[1].team_path == "t" and store.calls[1].gnn_path == "g"
    )  # union, not just the new group
    store.table(full, store.corpus)
    store.table(wider, store.corpus)
    assert len(store.calls) == 2
    # a changed artefact (new card) is a miss for its group
    art = tmp_path / "gnn"
    art.mkdir()
    (art / "card.json").write_text('{"v": 1}')
    g1 = dataclasses.replace(full, gnn_path=str(art))
    store.table(g1, store.corpus)
    n = len(store.calls)
    store.table(g1, store.corpus)
    assert len(store.calls) == n
    (art / "card.json").write_text('{"v": 2}')
    store.table(g1, store.corpus)
    assert len(store.calls) == n + 1


def test_stage1_group_is_a_slice_of_the_same_entry(store, monkeypatch):
    """Switching the stage1 group on keeps the key (tables without it stay valid); the entry that
    lacks it is extracted once as the union; a new GROUP_DIGESTS value re-extracts it."""
    s = Settings(prune_model_path="p.cbm")
    on = switch_on(s, "stage1")
    assert on.stage1_score and store.key(on, store.corpus)[0] == store.key(s, store.corpus)[0]
    store.table(s, store.corpus)
    t = store.table(on, store.corpus)
    assert len(store.calls) == 2 and t.columns[-2:] == ("stage1_score", "stage1_gap")
    store.table(s, store.corpus)
    store.table(on, store.corpus)
    assert len(store.calls) == 2
    monkeypatch.setitem(cache.GROUP_DIGESTS, "stage1", "changed")
    store.table(on, store.corpus)
    assert len(store.calls) == 3


def test_stage1_training_needs_out_of_fold_prune_scores(store, tmp_path):
    """#87: the stage1 group is refused for training unless the prune model's card declares its
    scores out-of-fold for the training split; the experiment refuses before touching the KB."""
    prune = tmp_path / "prune.cbm"
    card = Path(str(prune) + ".json")
    s = Settings(prune_model_path=str(prune), stage1_score=True)
    with pytest.raises(ValueError, match="#87"):
        check_stage1_training(s, "train")  # no card at all
    for declared in ({}, {"oof_for": ["testa"]}):
        card.write_text(json.dumps(declared))
        with pytest.raises(ValueError, match="'train' in oof_for"):
            check_stage1_training(s, "train")
    check_stage1_training(s, "train", allow_in_sample=True)
    check_stage1_training(dataclasses.replace(s, stage1_score=False), "train")
    card.write_text(json.dumps({"oof_for": ["train"]}))
    check_stage1_training(s, "train")
    card.write_text("{}")
    exp = parse_experiment(
        {
            "name": "x",
            "base": {"settings": {"prune_model_path": str(prune)}},
            "variants": ["+stage1"],
        }
    )
    with pytest.raises(ValueError, match="#87"):
        run_experiment(exp, kb=FakeKB(), store=store, work_dir=tmp_path)
    assert store.calls == []


def test_parse_variants_and_noops():
    raw = {
        "name": "t",
        "base": {"settings": {"team_path": "t", "gnn_path": "g", "graph_extra": ["pr", "ppr"]}},
        "variants": [
            "-graph",
            "-gnn -team",
            "-coref",
            "+mw",
            {"name": "ll", "change": "-team", "loss": "Logloss"},
            {"name": "k", "settings": {"prior_k": 5}},
        ],
        "seeds": [0, 1, 2],
    }
    exp = parse_experiment(raw)
    by = {v.name: v for v in exp.variants}
    assert next(v.name for v in exp.variants) == "base" and exp.seeds == [0, 1, 2]
    assert exp.base.graph_extra == ("pr", "ppr") and exp.splits.select == "testa"
    assert len(by["-graph"].columns) < len(by["base"].columns)
    assert not set(by["-gnn -team"].columns) & set(
        feature_columns(Settings(team_path="t", gnn_path="g"))
    ) - set(feature_columns(Settings()))
    assert by["-coref"].noop_of == "base"  # coref is off in the base
    assert (
        by["+mw"].settings.graph_extra == ("pr", "mw", "ppr")
        and by["+mw"].extraction == by["base"].extraction
    )
    assert by["ll"].noop_of is None and by["ll"].loss == "Logloss"
    assert by["k"].extraction != by["base"].extraction  # other candidates: its own extraction
    assert exp.config_hash == parse_experiment(json.loads(json.dumps(raw))).config_hash


@pytest.mark.parametrize(
    ("select", "pem", "noted"),
    [("testa", 16_081_769, True), ("testa", 0, False), ("dev.jsonl", 16_081_769, False)],
)
def test_results_note_the_unverified_prior_when_aida_meets_a_pem(select, pem, noted):
    exp = parse_experiment({"name": "t", "base": {}, "seeds": [0]})
    res = {
        "corpora": [select],
        "ood": [],
        "tag_dropout": 0.3,
        "catboost": {},
        "variants": [{"name": "base", "noop": None, "n_features": 1, "acc": {}}],
        "meta": {
            "commit": "abc",
            "dirty": False,
            "created": "now",
            "seeds": [0],
            "seconds": 1.0,
            "cache": {},
            "kb": {"pem": pem},
            "splits": {"train": "train", "select": select, "report": []},
        },
    }
    assert (AIDA_PRIOR_NOTE in render_markdown(exp, res)) is noted


def test_parse_second_pass_variants():
    exp = parse_experiment(
        {
            "name": "x",
            "second_folds": 3,
            "variants": [
                {"name": "all", "second_pass": True},
                {"name": "some", "second_pass": ["p1", "s1"]},
            ],
        }
    )
    by = {v.name: v for v in exp.variants}
    assert exp.second_folds == 3 and by["base"].second == ()
    assert by["all"].second == SECOND_COLUMNS and by["all"].noop_of is None  # same columns as base
    assert by["some"].second == ("s1", "p1")  # registry order
    with pytest.raises(ExperimentError, match="unknown second-pass columns"):
        parse_experiment({"name": "x", "variants": [{"name": "a", "second_pass": ["nope"]}]})


def test_oof_scores_never_use_a_model_that_saw_the_document():
    segs = [(2 * i, 2 * i + 2, [(0, 1), (0, 2)]) for i in range(7)]
    tab = Table(
        np.arange(14.0).reshape(14, 1),
        np.tile([1, 0], 7),
        [f"d{i}:0" for i in range(7) for _ in range(2)],
        [],
        segs,
        ("a",),
        7,
        7,
        {},
    )
    fold = doc_folds(tab, 3)
    assert sorted(set(fold)) == [0, 1, 2] and all(len(set(fold[lo:hi])) == 1 for lo, hi, _ in segs)

    class Model:
        def __init__(self, seen):
            self.seen = seen

        def predict(self, x, prediction_type=None):
            assert not set(x[:, 0]) & self.seen  # scores only rows outside the training rows
            return x[:, 0] * 0 + len(self.seen)

    out = oof_scores(tab, ["a"], 3, lambda x, y, g: Model(set(x[:, 0])))
    assert out.shape == (14,) and (out > 0).all()
    assert out[0] == 14 - (fold == 0).sum()


def test_parse_errors():
    with pytest.raises(ExperimentError, match="unknown Settings"):
        parse_experiment({"name": "x", "base": {"settings": {"nope": 1}}})
    with pytest.raises(ExperimentError, match="bogus: unknown key"):
        parse_experiment({"name": "x", "bogus": 1})
    with pytest.raises(ExperimentError, match="must start with"):
        parse_experiment({"name": "x", "variants": [{"name": "a", "change": "graph"}]})
    with pytest.raises(ValueError, match="unknown feature group"):
        parse_experiment({"name": "x", "variants": ["-nonsense"]})
    with pytest.raises(ExperimentError, match="duplicate"):
        parse_experiment({"name": "x", "variants": ["-graph", "-graph"]})


def test_adaptive_overrides_use_inherited_bounds():
    exp = parse_experiment(
        {
            "name": "adaptive",
            "base": {"settings": {"prune_min": 1, "prune_k": 4, "coref": True}},
            "variants": [{"name": "adaptive", "settings": {"prune_max": 8, "coref": False}}],
        }
    )
    fixed, adaptive = (v.settings for v in exp.variants)
    assert fixed.coref and fixed.prune_max is None
    assert not adaptive.coref
    assert (adaptive.prune_min, adaptive.prune_k, adaptive.prune_max) == (1, 4, 8)


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ({"base": {"settings": {"prune_max": 1}}}, "base:.*prune_min <= prune_k <= prune_max"),
        ({"base": {"settings": {"prune_max": "bad"}}}, "Settings field 'prune_max'"),
        ({"base": {"settings": {"prune_max": "30"}}}, "Settings field 'prune_max'"),
        ({"base": {"settings": {"prune_max": 30.0}}}, "Settings field 'prune_max'"),
        ({"base": {"settings": {"prune_min": True}}}, "Settings field 'prune_min'"),
        (
            {"variants": [{"name": "small", "settings": {"prune_max": 4}}]},
            "variant 'small':.*prune_min <= prune_k <= prune_max",
        ),
        (
            {"variants": [{"name": "combined", "change": "+coref", "settings": {"prune_max": 30}}]},
            "variant 'combined':.*cannot be combined with coreference",
        ),
        (
            {"base": {"settings": {"prune_max": 30, "coref": True}}},
            "base:.*cannot be combined with coreference",
        ),
    ],
)
def test_invalid_adaptive_experiment_settings(raw, match):
    with pytest.raises(ExperimentError, match=match):
        parse_experiment({"name": "adaptive", **raw})


def test_ablation_d_yaml_resolves_without_artefacts():
    """The committed experiment parses; with a card present the base is config D (52 features)."""
    exp_file = Path(__file__).parent.parent / "experiments" / "ablation_d.yaml"
    raw = __import__("yaml").safe_load(exp_file.read_text())
    assert raw["name"] == "ablation_d" and raw["base"]["card"].endswith("ranker_combo_D_s0.cbm")
    assert [v for v in raw["variants"] if v.startswith("-")] == [
        "-graph",
        "-gnn",
        "-types",
        "-team",
        "-coref",
        "-doc_context",
    ]
    card = Path(raw["base"]["card"])
    if card.with_name(card.name + ".json").exists():
        exp = load_experiment(exp_file)
        assert len(exp.variants[0].columns) == 52
        assert {v.name for v in exp.variants if v.noop_of} == {"-coref", "-doc_context"}


# ----- end to end on the toy KG ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def trained_toy(tmp_path_factory) -> Project:
    root = tmp_path_factory.mktemp("toy_exp") / "project"
    proj, _ = build_project(TOY / "config.yaml", root, log=lambda _m: None)
    train, dev = TOY / "corpus" / "train.jsonl", TOY / "corpus" / "dev.jsonl"
    build_prior(proj, [train])
    train_project(proj, train, dev, log=lambda _m: None, iterations=60, prior_folds=2, threads=2)
    return Project.open(proj.root)


def test_toy_experiment_end_to_end(trained_toy, tmp_path):
    c = TOY / "corpus"
    raw = {
        "name": "toy_ablation",
        "project": str(trained_toy.root),
        "base": {},
        "variants": ["-kge", "-graph", "-coref"],
        "seeds": [0, 1],
        "splits": {
            "train": str(c / "train.jsonl"),
            "select": str(c / "dev.jsonl"),
            "report": [str(c / "test.jsonl")],
        },
        "catboost": {"iterations": 40, "threads": 2},
        "tag_dropout": 0.0,
    }
    yml = tmp_path / "toy.yaml"
    import yaml

    yml.write_text(yaml.safe_dump(raw))
    exp = load_experiment(yml)
    assert [v.name for v in exp.variants] == ["base", "-kge", "-graph", "-coref"]
    assert exp.variants[3].noop_of == "base" and len(exp.variants[2].columns) < len(
        exp.variants[0].columns
    )
    res = run_experiment(
        exp,
        out_dir=tmp_path / "out",
        work_dir=tmp_path / "work",
        cache_root=tmp_path / "fc",
        log=lambda *_: None,
    )
    assert (tmp_path / "out" / "results.md").exists() and (
        tmp_path / "out" / "results.json"
    ).exists()
    names = [v["name"] for v in res["variants"]]
    assert names == ["base", "-kge", "-graph", "-coref"]
    corpora = res["corpora"]
    assert corpora == [str(c / "dev.jsonl"), str(c / "test.jsonl")]
    base = res["variants"][0]
    assert len(base["runs"]) == 2 and 0.0 < base["acc"][corpora[1]]["mean"] <= 100.0
    assert res["variants"][1]["acc"][corpora[1]]["delta"] == pytest.approx(
        res["variants"][1]["acc"][corpora[1]]["mean"] - base["acc"][corpora[1]]["mean"]
    )
    assert res["variants"][3]["noop"] == "base" and not res["variants"][3]["runs"]
    md = (tmp_path / "out" / "results.md").read_text()
    assert "(select)" in md and "(report)" in md and "= base (no-op)" in md
    # features were extracted once per split for the three candidate-equivalent variants
    assert (
        res["meta"]["cache"]["extract"] == 3
    )  # train, dev (early stopping = eval at dropout 0), test
    # second run: finished runs and tables are cached
    res2 = run_experiment(
        exp,
        out_dir=tmp_path / "out",
        work_dir=tmp_path / "work",
        cache_root=tmp_path / "fc",
        log=lambda *_: None,
    )
    assert res2["variants"][0]["acc"] == base["acc"]
    shutil.rmtree(tmp_path / "work")
    assert render_markdown(exp, res2).startswith("# Experiment toy_ablation")
    assert switch_on(Settings(), "coref").coref and "coref_has" not in feature_columns(Settings())


def test_toy_second_stage_end_to_end(trained_toy, tmp_path):
    c = TOY / "corpus"
    raw = {
        "name": "toy_second",
        "project": str(trained_toy.root),
        "base": {},
        "variants": [
            {"name": "+second", "second_pass": True},
            {"name": "+cheap", "second_pass": ["s1", "p1"]},
        ],
        "seeds": [0],
        "second_folds": 2,
        "splits": {
            "train": str(c / "train.jsonl"),
            "select": str(c / "dev.jsonl"),
            "report": [str(c / "test.jsonl")],
        },
        "catboost": {"iterations": 30, "threads": 2},
        "tag_dropout": 0.0,
    }
    exp = parse_experiment(raw, tmp_path / "toy_second.yaml")
    kw = {"work_dir": tmp_path / "work", "cache_root": tmp_path / "fc", "log": lambda *_: None}
    res = run_experiment(exp, out_dir=tmp_path / "out", **kw)
    base, full, cheap = res["variants"]
    assert base["n_features"] + len(SECOND_COLUMNS) == full["n_features"]
    assert cheap["n_features"] == base["n_features"] + 2 and cheap["added"] == ["s1", "p1"]
    run = full["runs"][0]
    assert run["n_features"] == full["n_features"] and run["acc_first"].keys() == run["acc"].keys()
    assert 0.0 < full["acc"][res["corpora"][1]]["mean"] <= 100.0
    assert full["latency"]["second_p50_ms"] > 0 and full["first_stage_acc"]
    md = (tmp_path / "out" / "results.md").read_text()
    assert "Second-stage variants" in md and "p50 ms/doc added" in md
    # finished runs are cached, second stage included
    assert (
        run_experiment(exp, out_dir=tmp_path / "out", **kw)["variants"][1]["runs"] == full["runs"]
    )
