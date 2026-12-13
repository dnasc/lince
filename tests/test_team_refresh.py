import json
import shutil

import numpy as np
import pytest

from lince.artefacts.build import build_team_flags
from lince.artefacts.patches import team_flags
from lince.core.document import Document
from lince.engines.annotate import make_rust_engine
from lince.engines.rust import VersionedEngine, annotate_args, make_engine
from lince.project.builder import build_project
from lince.project.project import Project
from lince.project.training import train_project
from lince.ranking.disambiguate import Disambiguator
from tests.test_incremental_refresh import DESC, LABEL, R
from tests.test_project import TOY

CLUB = R + "HarborFC"


def config(tmp_path, *, descriptions=True):
    text = "artefacts:\n  team: true\n" + (TOY / "config.yaml").read_text().replace(
        "[kg/toy.ttl]", f"[{TOY / 'kg/toy.ttl'}]"
    )
    if not descriptions:
        text = text.replace("dct:description", "dct:missing-description")
    path = tmp_path / "flags.yaml"
    path.write_text(text)
    return path


def test_team_requires_descriptions(tmp_path):
    p, steps = build_project(
        config(tmp_path, descriptions=False), tmp_path / "project", only=["team"]
    )
    assert not p.has("team")
    assert next(s.status for s in steps if s.name == "team") == "unavailable"


@pytest.mark.parametrize("missing_history", [False, True])
def test_team_refresh_catches_up_pending_delta(tmp_path, missing_history):
    p, _ = build_project(config(tmp_path), tmp_path / "project", only=["team"])
    kb = p.kb(read_only=False)
    try:
        patch = tmp_path / "club.nt"
        patch.write_text(
            f'<{CLUB}> <{LABEL}> "Harbor FC" .\n'
            f'<{CLUB}> <{DESC}> "A professional football club." .\n'
        )
        delta = kb.apply_delta([patch])
        if missing_history:
            kb.con.execute("DELETE FROM delta_touched WHERE version = ?", [delta["version"]])
        unrelated = tmp_path / "unrelated.nt"
        unrelated.write_text(f'<{R}Elsewhere> <{LABEL}> "Elsewhere" .\n')
        result = kb.apply_delta([unrelated], refresher=p.refresher())
        reopened = Project.open(p.root)
        if missing_history:
            assert "touched log" in result["refresh"]["error"]
            assert reopened.built_version() < delta["version"]
            return
        assert result["refresh"]["artefacts"]["team"]["teams"] >= 1
        assert team_flags(p.path("team"))[kb.ids([CLUB])[CLUB]] == 1
        assert reopened.built_version() == result["version"]
    finally:
        kb.close()


def test_team_flags_build_refresh_and_move(tmp_path):
    cfg = config(tmp_path)
    p, _ = build_project(cfg, tmp_path / "base", only=["team"])
    assert p.has("team") and p.has("descriptions")
    assert p.manifest["artefacts"]["team"]["path"] == "team/flags.npy"
    _, steps = build_project(cfg, p.root, only=["team"])
    assert next(s.status for s in steps if s.name == "team") == "skipped"
    train, dev = (TOY / "corpus" / f"{s}.jsonl" for s in ("train", "dev"))
    train_project(p, train, dev, use=(), prior_folds=1, iterations=30, threads=2)
    _exercise_team_path_override(p)
    shutil.copytree(p.root, tmp_path / "moved")
    p = Project.open(tmp_path / "moved")
    settings = p.settings("fast")
    assert settings.team_path == str(p.path("team"))
    assert "cand_is_team" in p.model_card("ranker")["features"]
    _exercise_refresh(p, settings, tmp_path)


def _exercise_team_path_override(p):
    settings = p.settings("fast", team_path=None)
    kb = p.kb()
    try:
        make_engine(kb, model_path=settings.model_path, prune_model_path=settings.prune_model_path)
        with pytest.raises(ValueError, match="was trained on features"):
            p.disambiguator(kb, "fast", team_path=None).warm()
        with pytest.raises(ValueError, match="team flag rule differs"):
            make_rust_engine(p, kb, settings, None)
    finally:
        kb.close()


def _exercise_refresh(p, settings, tmp_path):
    kb = p.kb(read_only=False)
    try:
        engine = VersionedEngine(kb, lambda: make_rust_engine(p, kb, settings, None))
        dis = p.disambiguator(kb, "fast")
        assert isinstance(dis, Disambiguator)
        dis.warm()
        old_flags = team_flags(p.path("team"))
        old_engine = engine.get()
        patch = tmp_path / "club.nt"
        patch.write_text(
            f'<{CLUB}> <{LABEL}> "Harbor FC" .\n'
            f'<{CLUB}> <{DESC}> "A professional football club in the harbor." .\n'
        )
        outcome = kb.apply_delta([patch], refresher=p.refresher())
        assert outcome["refresh"]["artefacts"]["team"]["teams"] >= 1
        entity = kb.ids([CLUB])[CLUB]
        flags = team_flags(p.path("team"))
        assert flags[entity] == 1
        assert flags is not old_flags
        assert engine.get() is not old_engine
        rebuilt = tmp_path / "rebuilt-flags"
        build_team_flags(kb, p.path("descriptions"), rebuilt)
        assert np.array_equal(flags, team_flags(rebuilt))

        doc = Document.from_annotated("<entity>Harbor FC</entity>")
        results, _ = dis.run(doc)
        native = engine.get().annotate_batch([annotate_args(doc)], 1)[0]
        assert [engine.get().uri(e) for e, _ in native] == [r.uri for r in results] == [CLUB]
        assert [score for _, score in native] == pytest.approx([r.score for r in results], abs=1e-6)
        pairs, x = dis.features(doc)
        assert pairs == [(0, entity)]
        assert x[0, dis.feature_names().index("cand_is_team")] == 1

        removal = tmp_path / "description.nt"
        removal.write_text(f'<{CLUB}> <{DESC}> "A professional football club in the harbor." .\n')
        kb.apply_delta(removed=[removal], refresher=p.refresher())
        assert team_flags(p.path("team"))[entity] == 0
        assert flags[entity] == 1
        info = Project.open(p.root).refresh(full=True, log=lambda _: None)
        assert info["artefacts"]["team"] == int(np.load(p.path("team") / "flags.npy").sum())
        assert team_flags(p.path("team"))[entity] == 0
        card = p.path("team") / "card.json"
        card.write_text(json.dumps({**json.loads(card.read_text()), "rule": "different"}))
        with pytest.raises(ValueError, match="team flag rule differs"):
            p.disambiguator(kb, "fast").warm()
        with pytest.raises(ValueError, match="team flag rule differs"):
            make_rust_engine(p, kb, settings, None)
    finally:
        kb.close()


@pytest.mark.parametrize("fold_first", [False, True])
def test_team_can_build_from_first_descriptions_in_delta(tmp_path, fold_first):
    cfg = config(tmp_path, descriptions=False)
    p, _ = build_project(cfg, tmp_path / "project", only=["team"])
    assert not p.has("team")
    patch = tmp_path / "club.nt"
    predicate = p.config.predicates.description[0]
    patch.write_text(
        f'<{CLUB}> <{LABEL}> "Harbor FC" .\n'
        f'<{CLUB}> <{predicate}> "A professional football club." .\n'
    )
    kb = p.kb(read_only=False)
    try:
        kb.apply_delta([patch])
        entity = kb.ids([CLUB])[CLUB]
    finally:
        kb.close()
    if fold_first:
        p.refresh(full=True, log=lambda _: None)

    p, steps = build_project(cfg, p.root, only=["team"])
    assert next(s.status for s in steps if s.name == "team") == "built"
    assert p.has("team")
    assert team_flags(p.path("team"))[entity] == 1


def test_team_flags_reopen_when_file_is_replaced(tmp_path):
    path = tmp_path / "flags.npy"
    np.save(path, np.array([0, 0], dtype=np.uint8))
    old = team_flags(tmp_path)
    replacement = tmp_path / "replacement.npy"
    np.save(replacement, np.array([0, 1], dtype=np.uint8))
    replacement.replace(path)

    assert team_flags(tmp_path).tolist() == [0, 1]
    assert old.tolist() == [0, 0]
