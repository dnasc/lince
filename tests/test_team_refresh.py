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
    assert p.manifest.artefacts["team"].path == "team/flags.npy"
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
        engine = VersionedEngine(kb, lambda pinned: make_rust_engine(p, pinned, settings, None))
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


def test_team_flags_change_with_the_version_record_not_the_file(tmp_path):
    from lince.artefacts.patches import apply_patch

    path = tmp_path / "flags.npy"
    np.save(path, np.array([0, 0], dtype=np.uint8))
    old = team_flags(tmp_path)
    assert team_flags(tmp_path) is old
    replacement = tmp_path / "replacement.npy"
    np.save(replacement, np.array([1, 1, 1], dtype=np.uint8))
    replacement.replace(path)
    assert team_flags(tmp_path) is old

    apply_patch(None, {"n": 3, "team": {str(tmp_path): {"ids": [1, 3], "flags": [1, 1]}}})
    assert team_flags(tmp_path).tolist() == [0, 1, 0, 1]
    assert old.tolist() == [0, 0]
    apply_patch(None, {"n": 3, "team": [str(tmp_path)]})
    assert team_flags(tmp_path).tolist() == [1, 1, 1]


def test_full_refresh_clears_flags_when_no_description_is_left(tmp_path):
    p, _ = build_project(config(tmp_path), tmp_path / "project", only=["team"])
    assert np.load(p.path("team") / "flags.npy").sum() > 0
    p.path("descriptions").unlink()
    info = Project.open(p.root).refresh(full=True, log=lambda _: None)
    assert info["artefacts"]["team"] == 0
    assert np.load(p.path("team") / "flags.npy").sum() == 0
    assert team_flags(p.path("team")).sum() == 0


FOLLOWER = """
import dataclasses, json, sys
from lince.core.document import Document
from lince.engines.annotate import make_rust_engine
from lince.engines.rust import VersionedEngine, annotate_args
from lince.project.project import Project
from lince.ranking.disambiguate import Disambiguator

root, model, entity, replay = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1"
proj = Project.open(root)
s = dataclasses.replace(proj.settings("fast"), model_path=model, team_path=str(proj.path("team")))
kb = proj.kb(read_only=True)
dis = Disambiguator(kb, s)
dis.warm()
ve = VersionedEngine(kb, lambda pinned: make_rust_engine(proj, pinned, s, None))
held = ve.get()
doc = Document.from_annotated("<entity>Harbor FC</entity>")


def state(eng):
    res, _ = dis.run(doc)
    pairs, x = dis.features(doc)
    native = eng.annotate_batch([annotate_args(doc)], 1)[0]
    return {
        "version": kb.version,
        "flag": float(x[pairs.index((0, entity)), dis.feature_names().index("cand_is_team")]),
        "python": [[r.uri, float(r.score)] for r in res],
        "rust": [[eng.uri(e), float(v)] for e, v in native],
    }


before = state(held)
kb.follow()
print("ready", flush=True)
sys.stdin.readline()
eng = ve.get() if replay else held
print(json.dumps({"before": before, "after": state(eng), "rebuilt": eng is not held}), flush=True)
"""


def test_followers_adopt_team_flags_with_the_kb_version(tmp_path):
    """A follower that has not replayed a record keeps its flags even after the file is replaced."""
    import subprocess
    import sys

    from tests.test_rust_engine import _team_ranker

    cfg = config(tmp_path)
    p, _ = build_project(cfg, tmp_path / "project", only=["team"])
    train, dev = (TOY / "corpus" / f"{s}.jsonl" for s in ("train", "dev"))
    train_project(p, train, dev, use=(), prior_folds=1, iterations=30, threads=2)
    model = str(_team_ranker(p, p.settings("fast"), p.path("team")).model_path)
    kb = p.kb(read_only=False)
    try:
        label = tmp_path / "label.nt"
        label.write_text(f'<{CLUB}> <{LABEL}> "Harbor FC" .\n')
        kb.apply_delta([label], refresher=p.refresher())
        entity = kb.ids([CLUB])[CLUB]
    finally:
        kb.close()
    procs = [
        subprocess.Popen(  # noqa: S603
            [sys.executable, "-c", FOLLOWER, str(p.root), model, str(entity), replay],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        for replay in ("1", "0")
    ]
    try:
        for proc in procs:
            assert proc.stdout is not None
            assert proc.stdout.readline().strip() == "ready"
        kb = p.kb(read_only=False, load_index=False, lock_timeout=10)
        try:
            desc = tmp_path / "desc.nt"
            desc.write_text(f'<{CLUB}> <{DESC}> "A professional football club." .\n')
            res = kb.apply_delta([desc], refresher=p.refresher())
        finally:
            kb.close()
        assert res["refresh"]["artefacts"]["team"]["teams"] >= 1
        assert np.load(p.path("team") / "flags.npy")[entity] == 1
        replayed, behind = (
            json.loads(proc.communicate("go\n", timeout=120)[0].strip().splitlines()[-1])
            for proc in procs
        )
    finally:
        for proc in procs:
            proc.kill()
            proc.wait()
    for got in (replayed, behind):
        for side in ("before", "after"):
            py, native = got[side]["python"], got[side]["rust"]
            assert [u for u, _ in py] == [u for u, _ in native] == [CLUB]
            assert [v for _, v in py] == pytest.approx([v for _, v in native], abs=1e-6)
        assert got["before"]["version"] == 1 and got["before"]["flag"] == 0
    assert replayed["after"]["version"] == 2 and replayed["after"]["flag"] == 1
    assert replayed["rebuilt"]
    assert behind["after"] == behind["before"]
    assert replayed["after"]["python"][0][1] != pytest.approx(behind["after"]["python"][0][1])
