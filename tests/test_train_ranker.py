import dataclasses
import hashlib
import json

import numpy as np
import pytest
from bench import train_ranker

from lince.ranking.disambiguate import Settings


@pytest.fixture(autouse=True)
def _lock_outside_git(tmp_path, monkeypatch):
    """The parser's ``--lock`` default needs a git checkout or ``LINCE_KB_LOCK`` (an sdist has no git)."""
    monkeypatch.setenv("LINCE_KB_LOCK", str(tmp_path / "kb.lock"))


def _args(*argv: str):
    return train_ranker.build_parser().parse_args(["kb.duckdb", "--wikidata", *argv])


def _card(tmp_path, settings: Settings) -> str:
    model = tmp_path / "ranker.cbm"
    model.write_bytes(b"model")
    card = {"features": ["prior"], "settings": dataclasses.asdict(settings)}
    (tmp_path / "ranker.cbm.json").write_text(json.dumps(card))
    return str(model)


def test_set_values_are_read_as_json_then_as_strings():
    assert train_ranker.parse_sets(
        ["coref=true", "coref_threshold=0.35", "model_path=null", "graph_extra=[\"pr\"]",
         "coref_model_path=data/kb/coref_pair.cbm", "beta=2"]
    ) == {
        "coref": True,
        "coref_threshold": 0.35,
        "model_path": None,
        "graph_extra": ["pr"],
        "coref_model_path": "data/kb/coref_pair.cbm",
        "beta": 2,
    }  # fmt: skip


@pytest.mark.parametrize("item", ["coref", "=true"])
def test_set_without_key_and_value_is_refused(item):
    with pytest.raises(SystemExit, match="KEY=VALUE"):
        train_ranker.parse_sets([item])


def test_without_a_card_the_flags_decide_as_before():
    s = train_ranker.resolve_settings(_args("--prior-k", "50", "--coref"))
    assert (s.prior_k, s.coref, s.common_entities, s.graph_extra) == (50, True, True, ())
    assert train_ranker.resolve_settings(_args("--set", "prior_k=7")).prior_k == 7


def test_card_settings_with_overrides(tmp_path):
    base = Settings(prior_k=30, graph_extra=("pr", "ppr"), heuristic_expansion=True)
    model = _card(tmp_path, base)
    argv = ["--prior-k", "99", "--set", "heuristic_expansion=false", "--set", "coref=true"]
    argv += ["--set", "coref_links=model", "--set", "coref_model_path=pair.cbm"]
    argv += ["--set", "coref_threshold=0.35"]
    for card in (model, model + ".json"):
        s = train_ranker.resolve_settings(_args("--settings-card", card, *argv))
        assert s.prior_k == 30  # the card wins over the fixed flags
        assert s.graph_extra == ("pr", "ppr")
        assert (s.heuristic_expansion, s.coref, s.coref_links) == (False, True, "model")
        assert (s.coref_model_path, s.coref_threshold) == ("pair.cbm", 0.35)


def test_unknown_setting_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="unknown Settings fields: \\['nope'\\]"):
        train_ranker.resolve_settings(_args("--set", "nope=1"))


def test_artefact_cards_follow_the_resolved_settings(tmp_path):
    for name, card in {
        "dense": {"model": "enc"},
        "kge": {"method": "FastRP"},
        "team": {"rule": "r"},
        "gnn": {"tower_sha256": "t", "train_args": {"x": 1}},
        "types": {"vocab": 3},
        "types/typer": {"acc": 0.9},
    }.items():
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
        (tmp_path / name / "card.json").write_text(json.dumps(card))
    prune = tmp_path / "prune.cbm"
    prune.write_bytes(b"prune")
    s = Settings(
        dense_path=str(tmp_path / "dense"),
        dense_k=10,
        kge_path=str(tmp_path / "kge"),
        team_path=str(tmp_path / "team"),
        gnn_path=str(tmp_path / "gnn"),
        type_path=str(tmp_path / "types"),
        prune_model_path=str(prune),
    )
    out = train_ranker.artefact_cards(s)
    assert out["prune_model_sha256"] == hashlib.sha256(b"prune").hexdigest()
    assert out["settings"] == dataclasses.asdict(s)
    assert (out["dense_model"], out["kge"], out["team"]) == (
        "enc",
        {"method": "FastRP"},
        {"rule": "r"},
    )
    assert out["gnn"] == {"tower_sha256": "t"}
    assert out["types"] == {"index": {"vocab": 3}, "typer": {"acc": 0.9}}
    bare = train_ranker.artefact_cards(Settings())
    assert {k: bare[k] for k in bare if k != "settings"} == dict.fromkeys(
        ["prune_model_sha256", "dense_model", "kge", "team", "gnn", "types"]
    )


def test_catboost_params_reach_the_fit(monkeypatch):
    seen = {}
    monkeypatch.setattr(train_ranker, "fit_catboost", lambda *a, **kw: seen.update(kw))
    x, y = np.zeros((2, 1)), np.array([1, 0])
    args = _args("--depth", "8", "--learning-rate", "0.1", "--od-wait", "50", "--loss", "YetiRank")
    train_ranker.fit(args, x, y, [0, 0], x, y, [0, 0], ["prior"])
    assert {k: seen[k] for k in ("depth", "learning_rate", "od_wait", "loss")} == {
        "depth": 8,
        "learning_rate": 0.1,
        "od_wait": 50,
        "loss": "YetiRank",
    }
    defaults = _args()
    assert (defaults.depth, defaults.learning_rate, defaults.od_wait) == (6, 0.05, 100)
