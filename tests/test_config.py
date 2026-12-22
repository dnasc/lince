"""Typed configs: every config file in the repo validates; typos and wrong types fail by name."""

import ast
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from lince.cli.main import main
from lince.core import settings as core_settings
from lince.core.env import EnvError, MmapEnv, ThreadsEnv, WorkerEnv, read
from lince.core.settings import Settings
from lince.experiments.config import ExperimentConfig
from lince.experiments.runner import run_catboost, run_ident
from lince.experiments.spec import ExperimentError, load_experiment, parse_experiment
from lince.features import cache as featcache
from lince.kb.schema import ALT
from lince.project.config import (
    ConfigError,
    ProjectConfig,
    config_hash,
    load_config,
    resolve_config,
)
from lince.project.project import Project, ProjectError

ROOT = Path(__file__).resolve().parents[1]
PROJECT_CONFIGS = sorted((ROOT / "examples").glob("**/config.yaml"))
EXPERIMENT_CONFIGS = sorted((ROOT / "experiments").glob("*.yaml"))
CARD = ROOT / "tests" / "fixtures" / "ranker_combo_D_s0.cbm"  # the settings block of that card
KB = {"kb": {"files": ["a.nt"]}}


def test_the_repo_has_configs_to_check():
    assert PROJECT_CONFIGS and len(EXPERIMENT_CONFIGS) >= 2


@pytest.mark.parametrize("path", PROJECT_CONFIGS, ids=lambda p: p.parent.name)
def test_every_project_config_validates(path):
    cfg, base = load_config(path)
    assert base == path.parent and cfg.kb.files


@pytest.mark.parametrize("path", EXPERIMENT_CONFIGS, ids=lambda p: p.stem)
def test_every_experiment_config_validates(path):
    cfg = ExperimentConfig.model_validate(yaml.safe_load(path.read_text()))
    assert cfg.name == path.stem and cfg.variants


def test_toy_config_hash_is_pinned():
    """The manifest stores the resolved config and its hash: built projects must not look changed."""
    cfg, _ = load_config(ROOT / "examples" / "toy_kg" / "config.yaml")
    assert config_hash(cfg) == "581d041a22e7543bee8178564aece6e09a397dcc84d10627db13f3ddca0de16b"
    assert ProjectConfig.from_stored(cfg.as_json(), "m") == cfg  # Project re-reads it


def test_project_config_defaults_and_expansion():
    cfg = resolve_config({**KB, "predicates": {"description": "dct:description"}, "encoder": "x"})
    assert cfg.predicates.description == ("http://purl.org/dc/terms/description",)
    assert cfg.encoder.model == "x" and cfg.encoder.max_seq == 128
    assert cfg.prefixes["rdfs"] == "http://www.w3.org/2000/01/rdf-schema#"
    assert cfg.train.prune == "auto" and cfg.profiles.quality.k == 5
    assert resolve_config({"kb": {"source": "sql", "sql": "SELECT 1"}}).kb.files == ()


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({**KB, "lenguage": "pt"}, "x.yaml: lenguage: unknown key"),
        ({**KB, "train": {"iteratons": 9}}, "x.yaml: train.iteratons: unknown key"),
        ({**KB, "train": {"iterations": "many"}}, "x.yaml: train.iterations: expected an integer"),
        ({**KB, "fastrp": {"dim": 64.0}}, "fastrp.dim: expected an integer, got 64.0"),
        ({**KB, "prior": {"alias_weight": "0.1"}}, "prior.alias_weight: expected a number"),
        (
            {**KB, "train": {"prune": "sometimes"}},
            "train.prune: Input should be True, False or 'auto'",
        ),
        (
            {**KB, "coarse_types": {"PERSON": ["urn:x"]}},
            "coarse_types: tags must be PER/ORG/LOC/MISC, got ['PERSON']",
        ),
        ({**KB, "predicates": {"label": ["nope:label"]}}, "predicates: cannot expand 'nope:label'"),
        ({**KB, "predicates": {"label": []}}, "predicates.label: needs at least one predicate"),
        ({}, "x.yaml: (top level): kb.files is empty"),
        ({"kb": {"source": "sql"}}, "kb.sql is empty"),
        (
            {"kb": {"source": "jdbc", "files": ["a"]}},
            "kb.source: Input should be 'ntriples' or 'sql'",
        ),
    ],
)
def test_project_config_errors_name_the_key_and_the_file(raw, message):
    with pytest.raises(ConfigError) as err:
        resolve_config(raw, "x.yaml")
    assert message in str(err.value)


def test_project_numbers_keep_the_type_written():
    raw = {
        "train": {"learning_rate": 1, "tag_dropout": 0},
        "prior": {"alias_weight": 1},
        "fine_types": {"max_frac": 1},
        "fastrp": {"weights": [1, 2]},
        "profiles": {"quality": {"threshold": 1, "weight": 2}},
    }
    dumped = resolve_config({**KB, **raw}).as_json()
    t, q = dumped["train"], dumped["profiles"]["quality"]
    got = [t["learning_rate"], t["tag_dropout"], dumped["prior"]["alias_weight"]]
    got += [
        dumped["fine_types"]["max_frac"],
        dumped["fastrp"]["weights"],
        q["threshold"],
        q["weight"],
    ]
    assert json.dumps(got) == "[1, 0, 1, 1, [1, 2], 1, 2]"


def test_load_config_reads_json_and_rejects_a_non_mapping(tmp_path):
    (tmp_path / "c.json").write_text(json.dumps(KB))
    assert load_config(tmp_path / "c.json")[0].kb.files == ("a.nt",)
    (tmp_path / "c.yaml").write_text("- a\n- b\n")
    with pytest.raises(ConfigError, match="c.yaml: expected a mapping"):
        load_config(tmp_path / "c.yaml")
    (tmp_path / "typo.yaml").write_text("kb: {files: [a.nt], sorce: sql}\n")
    with pytest.raises(ConfigError, match=r"typo.yaml: kb.sorce: unknown key"):
        load_config(tmp_path / "typo.yaml")


def test_a_built_project_opens_with_keys_and_numbers_build_rejects(tmp_path):
    stored = {**KB, "bogus": 1, "profiles": {"fast": {}}, "fastrp": {"dim": 64.0}}
    (tmp_path / "manifest.json").write_text(json.dumps({"config": stored}))
    with pytest.warns(UserWarning, match="does not know: bogus, profiles.fast"):
        proj = Project(tmp_path)
    assert proj.config.fastrp.dim == 64 and proj.config.profiles.quality.k == 5
    (tmp_path / "manifest.json").write_text(json.dumps({"config": {**KB, "train": {"depth": "x"}}}))
    with pytest.raises(ProjectError, match=r"stored config does not validate.*train\.depth"):
        Project(tmp_path)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"description": "no name"}, "name: Field required"),
        ({"name": "x", "bogus": 1}, "x.yaml: bogus: unknown key"),
        ({"name": "x", "catboost": {"dept": 8}}, "catboost.dept: unknown key"),
        (
            {"name": "x", "catboost": {"iterations": 1.5}},
            "catboost.iterations: expected an integer",
        ),
        ({"name": "x", "variants": [{"name": "a", "catbost": {}}]}, "variants.0.catbost"),
        (
            {"name": "x", "base": {"settings": {"prior_kk": 5}}},
            "unknown Settings fields: ['prior_kk']",
        ),
        ({"name": "x", "base": {"settings": {"prior_k": "many"}}}, "Settings field 'prior_k'"),
        ({"name": "x", "variants": [{"settings": {"beta": "x"}}]}, "Settings field 'beta'"),
        ({"name": "x", "seeds": ["zero"]}, "seeds.0: expected an integer, got 'zero'"),
        ({"name": "x", "variants": [3]}, "expected a string or a mapping"),
        ({"name": "x", "base": {"profile": "slow"}}, "base.profile"),
    ],
)
def test_experiment_config_errors_name_the_key_and_the_file(raw, message):
    with pytest.raises(ExperimentError) as err:
        parse_experiment(raw, "x.yaml")
    assert message in str(err.value)


def test_experiment_nulls_mean_defaults_and_report_may_be_one_split():
    cfg = ExperimentConfig.model_validate(
        {
            "name": "x",
            "base": None,
            "variants": None,
            "splits": {"report": "testb"},
            "catboost": None,
        }
    )
    assert cfg.splits.report == ("testb",) and cfg.splits.select == "testa"
    assert cfg.catboost.iterations == 1500 and cfg.base.settings == {} and cfg.variants == ()
    ops = ExperimentConfig.model_validate({"name": "x", "variants": [{"ops": "-a,+b"}]})
    assert ops.variants[0].op_list() == ("-a", "+b")


def test_variant_catboost_overrides_merge_over_the_experiment_defaults(tmp_path):
    f = tmp_path / "e.yaml"
    f.write_text("name: e\nvariants:\n  - {name: deep, catboost: {depth: 8}}\n")
    exp = load_experiment(f)
    deep = next(v for v in exp.variants if v.name == "deep")
    assert deep.catboost == {"depth": 8} and deep.noop_of is None
    assert run_catboost(exp, deep).depth == 8


def test_settings_overrides_keep_the_value_given():
    exp = parse_experiment({"name": "x", "base": {"settings": {"beta": 2, "graph_extra": ["pr"]}}})
    assert exp.base.beta == 2 and isinstance(exp.base.beta, int)  # same cache key as written
    assert exp.base.graph_extra == ("pr",)


DRY_RUN = {
    "norm_ablation": """\
base: 52 features, extraction group 14622b70c4
no_expansion: 52 features, extraction group bc6611b2ee
no_affix: 52 features, extraction group 373812c713
no_preprocess: 52 features, extraction group 3603c1f45d
no_fuzzy: 52 features, extraction group 1de04d1120
none: 52 features, extraction group 2ad10a7642
""",
    "coref_ship": """\
base: 52 features, extraction group 4970f6ceac
model: 59 features, extraction group 588ce792c9
""",
    "coref_spike": """\
base: 52 features, extraction group 14622b70c4
none: 52 features, extraction group bc6611b2ee
tokens: 58 features, extraction group 0f799d8bbb
model: 59 features, extraction group 0e41c3102e
base_model: 59 features, extraction group 420f1862af
""",
    **dict.fromkeys(
        ("prior_none", "prior_wiki"),
        """\
base: 52 features, extraction group 4970f6ceac
noprune: 52 features, extraction group 14622b70c4
""",
    ),
    "prior_alias": """\
base: 52 features, extraction group 4970f6ceac
noprune: 52 features, extraction group 14622b70c4
gate_off: 52 features, extraction group 2cad28265c
""",
    **dict.fromkeys(
        ("gate175_alias", "gate175_alias_train"),
        """\
base: 52 features, extraction group 14622b70c4
gate_off: 52 features, extraction group 2cad28265c
""",
    ),
    "prior_alias_train": """\
base: 52 features, extraction group 4970f6ceac
noprune: 52 features, extraction group 14622b70c4
gate_off: 52 features, extraction group 2cad28265c
""",
    "prior_refined": """\
base: 52 features, extraction group 4970f6ceac
noprune: 52 features, extraction group 14622b70c4
gate_off: 52 features, extraction group 2cad28265c
""",
    "ablation_d": """\
base: 52 features, extraction group 4970f6ceac
-graph: 38 features, extraction group 4970f6ceac
-gnn: 46 features, extraction group 4970f6ceac
-types: 44 features, extraction group 4970f6ceac
-team: 48 features, extraction group 4970f6ceac
-coref: 52 features, extraction group 4970f6ceac (no-op: same as base)
-doc_context: 52 features, extraction group 4970f6ceac (no-op: same as base)
""",
    "second_pass": """\
base: 52 features, extraction group 4970f6ceac
+second_pass: 52 features, extraction group 4970f6ceac
+second_cheap: 52 features, extraction group 4970f6ceac
""",
    "cbd_context": """\
base: 52 features, extraction group 4970f6ceac
+cbd: 55 features, extraction group 4970f6ceac
-dense: 47 features, extraction group 4970f6ceac
-dense +cbd: 50 features, extraction group 4970f6ceac
""",
    "prune_width": """\
base: 52 features, extraction group 4970f6ceac
prune_k=20: 52 features, extraction group 5986246795
prune_k=30: 52 features, extraction group a72b734cb1
""",
    "prune_s1": """\
base: 52 features, extraction group 4970f6ceac
prune_k=10 +stage1: 54 features, extraction group 4970f6ceac
prune_k=30: 52 features, extraction group a72b734cb1
prune_k=30 +stage1: 54 features, extraction group a72b734cb1
""",
    "anchor_training": """\
base: 52 features, extraction group 4970f6ceac
anchors_18k: 52 features, extraction group 4970f6ceac
anchors_180k: 52 features, extraction group 4970f6ceac
""",
    "prune_s1_oof": """\
base: 52 features, extraction group 4970f6ceac
prune_k=10 oof: 52 features, extraction group 4970f6ceac+oof:data/kb/prune_potion_oof
prune_k=10 oof +stage1: 54 features, extraction group 4970f6ceac+oof:data/kb/prune_potion_oof
prune_k=30 oof: 52 features, extraction group a72b734cb1+oof:data/kb/prune_potion_oof
prune_k=30 oof +stage1: 54 features, extraction group a72b734cb1+oof:data/kb/prune_potion_oof
""",
}
OLD_CATBOOST = {
    "iterations": 1500,
    "depth": 6,
    "learning_rate": 0.05,
    "loss": "YetiRank",
    "od_wait": 100,
    "threads": 8,
}
TABS = ["tr", "es", {"testa": "a", "testb": "b"}]


def _old_ident(raw: dict, item: dict, cols, second: tuple, seed: int) -> str:
    """The run identity computed from the raw YAML dicts, without the config models."""
    cb = {**OLD_CATBOOST, **(raw.get("catboost") or {}), **(item.get("catboost") or {})}
    if item.get("loss"):
        cb["loss"] = item["loss"]
    folds = int(raw.get("second_folds", 5)) if second else 0
    parts = [list(cols), cb, seed, ["testb"], second, folds, *TABS]
    return featcache.sha1_hex(json.dumps(parts, sort_keys=True))[:16]


@pytest.mark.parametrize("path", EXPERIMENT_CONFIGS, ids=lambda p: p.stem)
def test_repo_experiments_dry_run_and_run_identity_are_pinned(path, tmp_path, capsys):
    raw = yaml.safe_load(path.read_text())
    raw["base"]["card"] = str(CARD)
    raw["catboost"] = {**raw["catboost"], "learning_rate": 1}  # an int must stay an int
    raw["variants"] = [*raw["variants"], {"name": "lr_int", "catboost": {"learning_rate": 2}}]
    for v in raw["variants"]:  # a fitted artefact of the run, not in the repo: pin its path only
        if isinstance(v, dict) and v.get("settings", {}).get("coref_model_path"):
            v["settings"]["coref_model_path"] = "absent/pair.cbm"
    f = tmp_path / path.name
    f.write_text(yaml.safe_dump(raw))
    main(["experiment", str(f), "--dry-run"])
    base_group = DRY_RUN[path.stem].split("\n")[0].rsplit(" ", 1)[1]
    assert capsys.readouterr().out == DRY_RUN[path.stem] + (
        f"lr_int: 52 features, extraction group {base_group}\n"
    )
    exp = load_experiment(f)
    items = [{}, *[{"change": v} if isinstance(v, str) else v for v in raw["variants"]]]
    for v, item in zip(exp.variants, items, strict=True):
        got = run_ident(exp, v, run_catboost(exp, v), 1, ["testb"], TABS)
        assert got == _old_ident(raw, item, v.columns, v.second, 1), v.name
    assert '"learning_rate": 2' in json.dumps(run_catboost(exp, exp.variants[-1]).model_dump())


def test_core_settings_imports_nothing_from_lince():
    tree = ast.parse(Path(core_settings.__file__).read_text())
    mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    mods += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not [m for m in mods if m.startswith("lince")]
    assert Settings().fuzzy_kind == core_settings._ALT == ALT


def test_default_settings_are_pinned():
    """``Settings`` is the feature-cache key and model cards bind it: no field or default moves."""
    settings = dataclasses.asdict(Settings())
    assert (settings.pop("prune_min"), settings.pop("prune_max")) == (5, None)
    # left out of the feature-cache key while off (features.cache.extraction_settings)
    assert {k: settings.pop(k) for k in featcache.LATE_FIELDS} == featcache.LATE_FIELDS
    # a sliceable group: not in the feature-cache key at all (features.cache.SLICE_FIELDS)
    assert settings.pop("cbd_path") is None
    blob = json.dumps(settings, sort_keys=True).encode()
    assert hashlib.sha256(blob).hexdigest()[:16] == "d40ebb10270ceed9"


def test_env_settings(monkeypatch):
    for k in ("LINCE_PREDICT_THREADS", "LINCE_MMAP", "LINCE_SETTINGS", "LINCE_KB"):
        monkeypatch.delenv(k, raising=False)
    w = read(WorkerEnv)
    assert (w.mmap, w.settings, w.kb, w.profile) == (False, {}, None, "fast")
    assert read(ThreadsEnv).predict_threads == -1
    monkeypatch.setenv("LINCE_PREDICT_THREADS", "3")
    monkeypatch.setenv("LINCE_MMAP", "1")
    monkeypatch.setenv("LINCE_SETTINGS", '{"max_depth": 1}')
    assert read(ThreadsEnv).predict_threads == 3
    assert (read(WorkerEnv).mmap, read(WorkerEnv).settings) == (True, {"max_depth": 1})
    monkeypatch.setenv("LINCE_MMAP", "")
    assert read(MmapEnv).mmap is False  # an empty variable is unset
    monkeypatch.setenv("LINCE_MMAP", "2")
    assert read(ThreadsEnv).predict_threads == 3  # a bad variable only fails its own reader


@pytest.mark.parametrize(
    ("var", "value", "cls", "message"),
    [
        ("LINCE_MMAP", "2", MmapEnv, "LINCE_MMAP: Input should be a valid boolean"),
        ("LINCE_PREDICT_THREADS", "auto", ThreadsEnv, "LINCE_PREDICT_THREADS: Input should be"),
        ("LINCE_SETTINGS", "{bad", WorkerEnv, "LINCE_SETTINGS: not valid JSON"),
    ],
)
def test_a_bad_variable_fails_in_one_line_naming_it(monkeypatch, var, value, cls, message):
    monkeypatch.setenv(var, value)
    with pytest.raises(EnvError, match=message) as err:
        read(cls)
    assert "\n" not in str(err.value)
    monkeypatch.setattr("lince.cli.main._main", lambda _argv: read(cls))
    with pytest.raises(SystemExit, match=f"^error: {message}"):
        main([])


def test_bad_variables_do_not_break_importing_the_modules_that_read_them():
    bad = {"LINCE_MMAP": "2", "LINCE_PREDICT_THREADS": "auto", "LINCE_SETTINGS": "{bad"}
    code = "import lince.ranking.disambiguate, lince.index.dense, lince.serving.api, lince.cli.main"
    out = subprocess.run(  # noqa: S603 (this interpreter, fixed argv)
        [sys.executable, "-c", code],
        env={**os.environ, **bad},
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr
