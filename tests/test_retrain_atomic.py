"""A failed or interrupted retraining leaves the working model bundle in place (#253)."""

import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from lince.core.document import Document
from lince.project.project import Project
from lince.project.training import _Trainer, train_project
from tests.test_annotate import TOY, toy_project

TRAIN, DEV = TOY / "corpus" / "train.jsonl", TOY / "corpus" / "dev.jsonl"
FIT = {"use": [], "iterations": 25, "prior_folds": 2, "seed": 41, "threads": 2}
TEXTS = ("<entity>Santos</entity> venceu em casa.", "Fui a <entity>Fortaleza</entity> de avião.")


@pytest.fixture(scope="module")
def trained(tmp_path_factory) -> Path:
    return toy_project(tmp_path_factory.mktemp("retrain") / "toy", no_dense=True).root


@pytest.fixture
def root(trained, tmp_path) -> Path:
    shutil.copytree(trained, tmp_path / "project")
    return tmp_path / "project"


def _predict(root: Path) -> list:
    proj = Project.open(root)
    kb = proj.kb()
    try:
        dis = proj.disambiguator(kb, "fast")
        return [dis.run(Document.from_annotated(t))[0][0].uri for t in TEXTS]
    finally:
        kb.close()


def _snapshot(root: Path) -> tuple:
    models = Project.open(root).manifest.models
    files = sorted(p.relative_to(root).as_posix() for p in (root / "models").rglob("*"))
    return {k: v.model_dump() for k, v in models.items()}, files


def _fail(exc: BaseException):
    def raiser(*_a, **_k):
        raise exc

    return raiser


@pytest.mark.parametrize(
    ("target", "exc"),
    [
        ("prune", RuntimeError("before the pruner")),
        ("ranker", RuntimeError("after the new pruner is saved")),
        ("ranker", KeyboardInterrupt()),
        ("save", RuntimeError("after both models and cards are written")),
    ],
)
def test_a_failed_retraining_keeps_the_working_bundle(root, target, exc):
    before = _predict(root)
    state = _snapshot(root)
    owner = Project if target == "save" else _Trainer
    with patch.object(owner, target, _fail(exc)), pytest.raises(type(exc)):
        train_project(Project.open(root), TRAIN, DEV, log=lambda _m: None, **FIT)
    assert _predict(root) == before
    assert _snapshot(root) == state


def test_a_retraining_publishes_a_new_bundle_and_keeps_one_behind(root):
    first = _snapshot(root)[0]
    train_project(Project.open(root), TRAIN, DEV, log=lambda _m: None, **FIT)
    second = _snapshot(root)[0]
    assert second["ranker"]["path"] != first["ranker"]["path"]
    assert Path(second["ranker"]["path"]).parent == Path(second["prune"]["path"]).parent
    assert all((root / m["path"]).exists() for m in (*first.values(), *second.values()))
    _predict(root)
    train_project(Project.open(root), TRAIN, DEV, log=lambda _m: None, **FIT)
    third = _snapshot(root)[0]
    assert not any((root / m["path"]).exists() for m in first.values())
    assert all((root / m["path"]).exists() for m in (*second.values(), *third.values()))


def test_a_flat_layout_project_loads_retrains_and_drops_its_flat_files(root):
    proj = Project.open(root)
    for name, entry in proj.manifest.models.items():
        flat = f"models/{name}.cbm"
        shutil.move(root / entry.path, root / flat)
        shutil.move(root / f"{entry.path}.json", root / f"{flat}.json")
        proj.manifest.models[name] = entry.model_copy(update={"path": flat, "card": f"{flat}.json"})
    proj.save()
    for d in (root / "models").iterdir():
        if d.is_dir():
            d.rmdir()
    (root / "models" / "notes.txt").write_text("not a model")
    (root / "models" / "mine").mkdir()
    before = _predict(root)
    flat = sorted(p.name for p in (root / "models").glob("*.cbm*"))
    assert len(flat) == 4
    train_project(Project.open(root), TRAIN, DEV, log=lambda _m: None, **FIT)
    assert sorted(p.name for p in (root / "models").glob("*.cbm*")) == flat
    assert len(_predict(root)) == len(before)
    train_project(Project.open(root), TRAIN, DEV, log=lambda _m: None, **FIT)
    assert not list((root / "models").glob("*.cbm*"))
    assert (root / "models" / "notes.txt").exists() and (root / "models" / "mine").is_dir()
