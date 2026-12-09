"""Typed configs: every config file in the repo validates; typos and wrong types fail by name."""

import ast
import dataclasses
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from lince.core import settings as core_settings
from lince.core.env import Env
from lince.core.settings import Settings
from lince.experiments.config import ExperimentConfig
from lince.experiments.runner import ExperimentError, load_experiment, parse_experiment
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
KB = {"kb": {"files": ["a.nt"]}}


def test_the_repo_has_configs_to_check():
    assert PROJECT_CONFIGS and len(EXPERIMENT_CONFIGS) >= 2


@pytest.mark.parametrize("path", PROJECT_CONFIGS, ids=lambda p: p.parent.name)
def test_every_project_config_validates(path):
    cfg, base = load_config(path)
    assert base == path.parent and cfg.kb.files


@pytest.mark.parametrize("path", EXPERIMENT_CONFIGS, ids=lambda p: p.stem)
def test_every_experiment_config_validates(path):
    # the model only: building the variants needs the model card under data/kb
    cfg = ExperimentConfig.model_validate(yaml.safe_load(path.read_text()))
    assert cfg.name == path.stem and cfg.variants


def test_toy_config_resolves_as_the_untyped_reader_did():
    """The manifest stores the resolved config; its hash is the one main had before the models."""
    cfg, _ = load_config(ROOT / "examples" / "toy_kg" / "config.yaml")
    assert config_hash(cfg) == "581d041a22e7543bee8178564aece6e09a397dcc84d10627db13f3ddca0de16b"
    assert ProjectConfig.model_validate(cfg.as_json()) == cfg  # idempotent: Project re-reads it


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
        ({**KB, "train": {"iterations": "many"}}, "x.yaml: train.iterations: Input should be"),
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


def test_load_config_reads_json_and_rejects_a_non_mapping(tmp_path):
    (tmp_path / "c.json").write_text(json.dumps(KB))
    assert load_config(tmp_path / "c.json")[0].kb.files == ("a.nt",)
    (tmp_path / "c.yaml").write_text("- a\n- b\n")
    with pytest.raises(ConfigError, match="c.yaml: expected a mapping"):
        load_config(tmp_path / "c.yaml")
    (tmp_path / "typo.yaml").write_text("kb: {files: [a.nt], sorce: sql}\n")
    with pytest.raises(ConfigError, match=r"typo.yaml: kb.sorce: unknown key"):
        load_config(tmp_path / "typo.yaml")


def test_a_manifest_with_a_bad_config_is_a_project_error(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"config": {**KB, "bogus": 1}}))
    with pytest.raises(ProjectError, match="stored config does not validate"):
        Project(tmp_path)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"description": "no name"}, "name: Field required"),
        ({"name": "x", "bogus": 1}, "x.yaml: bogus: unknown key"),
        ({"name": "x", "catboost": {"dept": 8}}, "catboost.dept: unknown key"),
        ({"name": "x", "variants": [{"name": "a", "catbost": {}}]}, "variants.0.catbost"),
        (
            {"name": "x", "base": {"settings": {"prior_kk": 5}}},
            "unknown Settings fields: ['prior_kk']",
        ),
        ({"name": "x", "base": {"settings": {"prior_k": "many"}}}, "Settings field 'prior_k'"),
        ({"name": "x", "variants": [{"settings": {"beta": "x"}}]}, "Settings field 'beta'"),
        ({"name": "x", "seeds": ["zero"]}, "seeds.0: Input should be a valid integer"),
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
    assert exp.catboost.model_copy(update=deep.catboost).model_dump()["depth"] == 8


def test_settings_overrides_keep_the_value_given():
    exp = parse_experiment({"name": "x", "base": {"settings": {"beta": 2, "graph_extra": ["pr"]}}})
    assert exp.base.beta == 2 and isinstance(exp.base.beta, int)  # not coerced: same cache key
    assert exp.base.graph_extra == ("pr",)


def test_core_settings_imports_nothing_from_lince():
    tree = ast.parse(Path(core_settings.__file__).read_text())
    mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    mods += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not [m for m in mods if m.startswith("lince")]
    assert Settings().fuzzy_kind == core_settings._ALT == ALT


def test_default_settings_are_pinned():
    """``Settings`` is the feature-cache key and model cards bind it: no field or default moves."""
    blob = json.dumps(dataclasses.asdict(Settings()), sort_keys=True).encode()
    assert hashlib.sha256(blob).hexdigest()[:16] == "4d1b765eedabd8e1"


def test_env_settings(monkeypatch):
    for k in ("LINCE_PREDICT_THREADS", "LINCE_MMAP", "LINCE_SETTINGS", "LINCE_KB"):
        monkeypatch.delenv(k, raising=False)
    e = Env()
    assert (e.predict_threads, e.mmap, e.settings, e.kb, e.profile) == (-1, False, {}, None, "fast")
    monkeypatch.setenv("LINCE_PREDICT_THREADS", "3")
    monkeypatch.setenv("LINCE_MMAP", "1")
    monkeypatch.setenv("LINCE_SETTINGS", '{"max_depth": 1}')
    e = Env()
    assert (e.predict_threads, e.mmap, e.settings) == (3, True, {"max_depth": 1})
    monkeypatch.setenv("LINCE_MMAP", "")
    assert Env().mmap is False  # empty means unset, as the old `== "1"` read it
    monkeypatch.setenv("LINCE_PREDICT_THREADS", "all")
    with pytest.raises(ValueError, match="predict_threads"):
        Env()
