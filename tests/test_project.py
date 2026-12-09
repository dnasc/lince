"""End to end on examples/toy_kg: build -> prior -> train -> evaluate -> serve, deltas, profiles."""

import json
import shutil
from pathlib import Path

import pytest

from lince.corpus.format import CorpusError, parse_document, read_jsonl, write_jsonl
from lince.corpus.nif import Document
from lince.project.project import (
    ConfigError,
    Project,
    ProjectError,
    build_project,
    resolve_config,
)
from lince.project.training import build_prior, evaluate_project, train_project

TOY = Path(__file__).parent.parent / "examples" / "toy_kg"
CLUB = "http://example.org/kg/resource/clube_fortaleza_esporte_clube"
CITY = "http://example.org/kg/resource/cidade_fortaleza"
SANTOS_CLUB = "http://example.org/kg/resource/clube_santos_futebol_clube"


@pytest.fixture(scope="module")
def project(tmp_path_factory) -> Project:
    root = tmp_path_factory.mktemp("toy") / "project"
    proj, steps = build_project(TOY / "config.yaml", root, log=lambda _m: None)
    status = {s.name: s.status for s in steps}
    assert status == {
        "kb": "built",
        "descriptions": "built",
        "dense": "built",
        "coarse_types": "built",
        "fine_types": "built",
        "fastrp": "built",
        "graph_aux": "built",
    }
    return proj


@pytest.fixture(scope="module")
def trained(project, tmp_path_factory) -> Project:
    # A copy: training in place gave `project` a ranker, so its tests depended on test order.
    root = tmp_path_factory.mktemp("trained") / "project"
    shutil.copytree(project.root, root)
    copy = Project.open(root)
    train, dev = TOY / "corpus" / "train.jsonl", TOY / "corpus" / "dev.jsonl"
    build_prior(copy, [train])
    train_project(copy, train, dev, log=lambda _m: None, iterations=100, prior_folds=2, threads=2)
    return Project.open(root)


def test_manifest_and_idempotent_rebuild(project):
    m = project.manifest
    assert m["schema"] == 1 and len(m["config_hash"]) == 64
    assert m["kb"]["stats"]["entities"] > 250
    assert {"dense", "coarse_types", "fine_types", "fastrp", "graph_aux", "descriptions"} <= set(
        m["artefacts"]
    )
    assert m["artefacts"]["dense"]["model"] == "hash:256"
    assert (project.root / "config.json").exists()
    # language filter: the @en label of São Paulo is not a label in the KB
    kb = project.kb()
    assert not kb.search_exact(["Sao Paulo (city)"], 0)[0]
    assert kb.search_exact(["Santos"], 0)[0]
    kb.close()
    _, steps = build_project(TOY / "config.yaml", project.root, log=lambda _m: None)
    assert {s.name: s.status for s in steps} == dict.fromkeys(
        ("kb", "descriptions", "dense", "coarse_types", "fine_types", "fastrp", "graph_aux"),
        "skipped",
    )


def test_profiles_require_artefacts(project):
    assert project.missing("classic") == []
    with pytest.raises(ProjectError, match="ranker"):
        project.settings("fast")
    with pytest.raises(ProjectError, match="unknown profile"):
        project.missing("turbo")


def test_train_writes_cards_and_fast_beats_classic(trained):
    for name in ("prune", "ranker"):
        card = trained.model_card(name)
        assert card["features"] and card["train"]["corpus"]["docs"] == 140
        assert card["project"]["config_hash"] == trained.manifest["config_hash"]
    assert trained.model_card("ranker")["train"]["prior_crossfit_folds"] == 2
    assert trained.missing("fast") == []
    test = TOY / "corpus" / "test.jsonl"
    classic = evaluate_project(trained, test, "classic")
    fast = evaluate_project(trained, test, "fast")
    assert fast["accuracy"] > classic["accuracy"] + 0.1
    assert fast["accuracy"] > 0.85 and fast["candidate_recall"] > 0.95
    s = trained.settings("fast")
    assert s.algorithm == "ranker" and s.graph_mode == "fast"
    assert s.dense_path and s.kge_path and s.prior_k == 30


def test_club_vs_city_ambiguity_uses_context(trained):
    kb = trained.kb()
    dis = trained.disambiguator(kb, "fast")
    club_doc = Document.from_annotated(
        "O <entity>Fortaleza</entity> venceu o <entity>Corinthians</entity> e o técnico elogiou o time."
    )
    city_doc = Document.from_annotated(
        "O prefeito de <entity>Fortaleza</entity> inaugurou uma escola em <entity>Natal</entity>."
    )
    assert dis.run(club_doc)[0][0].uri == CLUB
    assert dis.run(city_doc)[0][0].uri == CITY
    kb.close()


def test_api_smoke_and_cli_flags(trained, capsys):
    from fastapi.testclient import TestClient

    from lince.cli.main import main
    from lince.serving.api import create_app

    kb = trained.kb()
    app = create_app(kb, writable=False, disambiguator=trained.disambiguator(kb, "fast"))
    r = TestClient(app).post(
        "/disambiguate",
        json={
            "text": "O <entity>Santos</entity> ganhou do <entity>Palmeiras</entity> no <entity>Paulistão</entity>."
        },
    )
    assert r.status_code == 200
    got = {e["namedEntity"]: e["disambiguatedURL"] for e in r.json()["entities"]}
    assert got["Palmeiras"].endswith("clube_palmeiras") and got["Paulistão"].endswith(
        "competicao_campeonato_paulista"
    )
    kb.close()
    main(
        [
            "--project",
            str(trained.root),
            "--profile",
            "classic",
            "disambiguate",
            "<entity>Palmeiras</entity> joga.",
        ]
    )
    assert json.loads(capsys.readouterr().out)["entities"][0]["uri"].endswith("clube_palmeiras")
    main(
        [
            "disambiguate",
            "--project",
            str(trained.root),
            "--profile",
            "fast",
            "--algorithm",
            "hybrid",
            "<entity>Palmeiras</entity> joga.",
        ]
    )  # an explicit flag overrides the profile
    assert json.loads(capsys.readouterr().out)["entities"]
    main(["info", str(trained.root)])
    assert json.loads(capsys.readouterr().out)["profiles"]["fast"] == "ready"


def test_quality_profile_reranks_with_a_cross_encoder(trained):
    class Prefer:  # stands in for a CrossEncoder: loves one URI, whatever the text
        def score(self, pairs):
            return [
                100.0 if "Santos Futebol" in c or "clube_santos" in c else 0.0 for _, c in pairs
            ]

    trained.config["profiles"]["quality"].update(threshold=1e9, weight=1.0, k=5)
    kb = trained.kb()
    dis = trained.disambiguator(kb, "quality", scorer=Prefer())
    res, _ = dis.run(
        Document.from_annotated("O prefeito de <entity>Santos</entity> inaugurou uma escola.")
    )
    assert res[0].uri == SANTOS_CLUB  # the (fake) cross-encoder overrode the ranker's city
    kb.close()


def test_delta_needs_refresh_then_new_entities_resolve(trained, tmp_path):
    copy = tmp_path / "p"
    shutil.copytree(trained.root, copy)
    proj = Project.open(copy)
    kb = proj.kb(read_only=False, load_index=False)
    kb.apply_delta([TOY / "kg" / "delta.nt"], [], "novo clube")
    kb.load_index()
    with pytest.raises(ProjectError, match="refresh"):
        proj.disambiguator(kb, "fast")
    kb.close()
    out = proj.refresh(log=lambda _m: None)
    assert out["mode"] == "incremental" and "dense" in out["artefacts"] and "prior" in out
    kb = proj.kb()
    dis = proj.disambiguator(kb, "fast")
    res, _ = dis.run(
        Document.from_annotated(
            "<entity>Inter de Limeira</entity> venceu com gol de <entity>Igor Limeira</entity>."
        )
    )
    assert [r.uri.rsplit("/", 1)[-1] for r in res] == [
        "clube_inter_de_limeira",
        "atleta_igor_limeira",
    ]
    kb.close()


# ----- corpus format and config ---------------------------------------------------------------------
def test_corpus_roundtrip_and_validation(tmp_path):
    docs = read_jsonl(TOY / "corpus" / "dev.jsonl")
    assert docs and any(m.gold is None for d in docs for m in d.mentions)
    write_jsonl(docs, tmp_path / "x.jsonl")
    assert read_jsonl(tmp_path / "x.jsonl") == docs
    ok = {
        "id": "a",
        "text": "Santos ganhou.",
        "mentions": [{"start": 0, "end": 6, "entity": "u:1"}],
    }
    assert parse_document(ok).mentions[0].surface == "Santos"
    assert (
        parse_document({**ok, "mentions": [{"start": 0, "end": 6, "gold": None}]}).mentions[0].gold
        is None
    )
    with pytest.raises(CorpusError, match="surface"):
        parse_document({**ok, "mentions": [{"start": 0, "end": 6, "surface": "Outro"}]})
    with pytest.raises(CorpusError, match="outside"):
        parse_document({**ok, "mentions": [{"start": 0, "end": 99}]})
    with pytest.raises(CorpusError, match="missing"):
        parse_document({"text": "x"})


def test_config_validation():
    with pytest.raises(ConfigError, match="unknown config key"):
        resolve_config({"kb": {"files": ["a.nt"]}, "lenguage": "pt"})
    with pytest.raises(ConfigError, match="cannot expand"):
        resolve_config({"kb": {"files": ["a.nt"]}, "predicates": {"label": ["nope:label"]}})
    with pytest.raises(ConfigError, match="kb.files"):
        resolve_config({})
    cfg = resolve_config(
        {"kb": {"files": ["a.nt"]}, "predicates": {"description": "dct:description"}}
    )
    assert cfg["predicates"]["description"] == ["http://purl.org/dc/terms/description"]
    assert cfg["encoder"]["model"] == "minishlab/potion-base-8M"


def test_legacy_kb_flags_still_work(tmp_path, capsys):
    from lince.cli.main import main
    from tests.test_kb import BASE, nt

    f = tmp_path / "base.nt"
    f.write_text(nt(BASE), encoding="utf-8")
    kb = str(tmp_path / "kb.duckdb")
    main(["--kb", kb, "ingest", str(f)])
    capsys.readouterr()
    main(
        [
            "--kb",
            kb,
            "disambiguate",
            "--algorithm",
            "pagerank",
            "<entity>Angela Merkel</entity> lives in <entity>Berlin</entity>.",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert [e["uri"].rsplit("/", 1)[-1] for e in out["entities"]] == ["Angela_Merkel", "Berlin"]
    with pytest.raises(SystemExit, match="--kb"):
        main(["stats"])
