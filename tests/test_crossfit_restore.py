"""Cross-fitting never leaves a fold prior where serving reads the full one (#246)."""

import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from lince.core.document import Document, Mention
from lince.corpus.format import write_jsonl
from lince.kb.store import KnowledgeBase
from lince.project.builder import build_project
from lince.project.project import Project, ProjectError
from lince.project.training import build_prior, train_project

TOY = Path(__file__).parent.parent / "examples" / "toy_kg"
CLUB = "http://example.org/kg/resource/clube_santos_futebol_clube"
CITY = "http://example.org/kg/resource/cidade_santos"
FIT = {"use": [], "iterations": 10, "prune": False, "prior_folds": 2, "threads": 2}


@pytest.fixture(scope="module")
def kb_only(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("crossfit") / "project"
    build_project(TOY / "config.yaml", root, only=["kb"], log=lambda _m: None)
    return root


@pytest.fixture
def setup(kb_only, tmp_path) -> tuple[Path, Path, list]:
    """A project whose prior has one "Santos" mention for each of two entities (p = 0.5 each):
    a fold without one of them would leave a single entry with p = 1."""
    root = tmp_path / "project"
    shutil.copytree(kb_only, root)
    docs = [
        Document(str(i), f"Santos in document {i}", [Mention(0, 6, "Santos", gold)])
        for i, gold in enumerate((CLUB, CITY))
    ]
    train = tmp_path / "train.jsonl"
    write_jsonl(docs, train)
    build_prior(Project.open(root), [train], alias_weight=0)
    return root, train, _pem(root)


def _pem(root: Path) -> list:
    kb = Project.open(root).kb(read_only=True, load_index=False)
    try:
        return kb.con.execute("SELECT key, entity, p FROM pem ORDER BY ALL").fetchall()
    finally:
        kb.close()


def _boom(*_a, **_k):
    raise RuntimeError("injected extraction failure")


# dev = train puts the dev documents in the prior: with 2 folds the failure hits a fold prior,
# with 1 fold (no cross-fitting) the prior without the dev documents
@pytest.mark.parametrize("folds", [2, 1])
def test_an_extraction_failure_restores_the_full_prior(setup, folds):
    root, train, before = setup
    fit = {**FIT, "prior_folds": folds}
    with patch("lince.project.training.collect", _boom), pytest.raises(RuntimeError):
        train_project(Project.open(root), train, train, log=lambda _m: None, **fit)
    assert _pem(root) == before
    assert not list((root / "prior").glob("fold.active"))


def _kill_mid_fold(root: Path, train: Path) -> None:
    """The process dies between loading a fold prior and putting the full one back."""
    with (
        patch("lince.project.training.collect", _boom),
        patch.object(KnowledgeBase, "load_pem", _boom),
        pytest.raises(RuntimeError),
    ):
        train_project(Project.open(root), train, train, log=lambda _m: None, **FIT)


def test_a_run_killed_mid_fold_is_refused_read_only_and_restored_writable(setup):
    root, train, before = setup
    _kill_mid_fold(root, train)
    with pytest.raises(ProjectError, match="fold.active exists"):
        Project.open(root).kb(read_only=True, load_index=False)
    Project.open(root).kb(read_only=False, load_index=False).close()
    assert _pem(root) == before


def test_lince_prior_recovers_when_the_full_prior_file_is_gone(setup):
    root, train, before = setup
    _kill_mid_fold(root, train)
    (root / "prior" / "prior.parquet").unlink()
    with pytest.raises(ProjectError, match="lince prior"):
        Project.open(root).kb(read_only=False, load_index=False)
    build_prior(Project.open(root), [train], alias_weight=0)
    assert not (root / "prior" / "fold.active").exists()
    assert _pem(root) == before
