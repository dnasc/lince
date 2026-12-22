"""Held-out labels stay out of every prior the trainer measures with (#249)."""

import shutil
from pathlib import Path

import pytest

from lince.core.document import Document, Mention
from lince.corpus.format import write_jsonl
from lince.project.builder import build_project
from lince.project.config import TrainConfig
from lince.project.corpora import read_corpora
from lince.project.project import Project, ProjectError
from lince.project.training import build_prior, train_project

TOY = Path(__file__).parent.parent / "examples" / "toy_kg"
CLUB = "http://example.org/kg/resource/clube_santos_futebol_clube"
CITY = "http://example.org/kg/resource/cidade_santos"
FIT = {"use": [], "iterations": 30, "prune": False, "prior_folds": 2, "threads": 2}


@pytest.fixture(scope="module")
def kb_only(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("leak") / "project"
    build_project(TOY / "config.yaml", root, only=["kb"], log=lambda _m: None)
    return root


@pytest.fixture
def project(kb_only, tmp_path) -> Project:
    root = tmp_path / "project"
    shutil.copytree(kb_only, root)
    return Project.open(root)


def _docs() -> list[Document]:
    # every 5th document has a surface no other document or KB label carries: only its own
    # label can put the gold among its candidates; distinct texts keep the documents distinct
    out = []
    for i in range(40):
        surface = f"UniqueHeldout{i}" if i % 5 == 0 else "Santos"
        gold = (CLUB, CITY, CITY)[i % 3]
        text = f"{surface} in document {i}"
        out.append(Document(str(i), text, [Mention(0, len(surface), surface, gold)]))
    return out


def test_automatic_holdout_labels_stay_out_of_the_dev_prior(project, tmp_path):
    train = tmp_path / "train.jsonl"
    write_jsonl(_docs(), train)
    build_prior(project, [train], alias_weight=0)
    report = train_project(project, train, log=lambda _m: None, **FIT)
    assert report["ranker"]["dev_mentions"] == 0
    assert report["prior_crossfit"]
    assert report["prior_overlap"] == {"train_docs": 32, "dev_docs": 8}
    card = project.model_card("ranker")["train"]
    assert card["prior_overlap"] == {"train_docs": 32, "dev_docs": 8}


def test_explicit_dev_labels_stay_out_of_the_dev_prior(project, tmp_path):
    docs = _docs()
    train, dev = tmp_path / "train.jsonl", tmp_path / "dev.jsonl"
    write_jsonl([d for i, d in enumerate(docs) if i % 5], train)
    write_jsonl(docs[::5], dev)
    build_prior(project, [train, dev], alias_weight=0)
    report = train_project(project, train, dev, log=lambda _m: None, **FIT)
    assert report["ranker"]["dev_mentions"] == 0
    assert report["prior_overlap"] == {"train_docs": 32, "dev_docs": 8}


def test_a_subset_of_the_prior_corpus_is_cross_fitted(project, tmp_path):
    docs = _docs()
    full, subset = tmp_path / "full.jsonl", tmp_path / "subset.jsonl"
    write_jsonl(docs, full)
    write_jsonl(docs[1:], subset)
    build_prior(project, [full], alias_weight=0)
    c = read_corpora(project, TrainConfig(prior_folds=2), subset, None)
    assert c.crossfit
    assert (c.train_overlap, c.dev_overlap) == (31, 8)


def test_a_prior_from_other_data_is_not_cross_fitted(project, tmp_path):
    docs = _docs()
    other, train = tmp_path / "other.jsonl", tmp_path / "train.jsonl"
    write_jsonl(docs[:20], other)
    write_jsonl(docs[20:], train)
    build_prior(project, [other], alias_weight=0)
    c = read_corpora(project, TrainConfig(prior_folds=2), train, None)
    assert not c.crossfit
    assert (c.train_overlap, c.dev_overlap) == (0, 0)


def test_mention_order_does_not_hide_an_overlap(project, tmp_path):
    two = [Mention(0, 6, "Santos", CLUB), Mention(10, 16, "Santos", CITY)]
    doc = Document("a", "Santos or Santos", two)
    prior, train = tmp_path / "prior.jsonl", tmp_path / "train.jsonl"
    write_jsonl([doc], prior)
    write_jsonl([Document("b", doc.text, two[::-1])] + _docs()[1:5], train)
    build_prior(project, [prior], alias_weight=0)
    c = read_corpora(project, TrainConfig(prior_folds=2), train, None)
    assert (c.train_overlap, c.dev_overlap) == (0, 1)


def test_a_missing_source_is_read_from_the_training_file_with_its_fingerprint(project, tmp_path):
    docs = _docs()
    source, moved = tmp_path / "source.jsonl", tmp_path / "moved.jsonl"
    write_jsonl(docs, source)
    build_prior(project, [source], alias_weight=0)
    source.rename(moved)
    assert read_corpora(project, TrainConfig(prior_folds=2), moved, None).crossfit
    other = tmp_path / "other.jsonl"
    write_jsonl(docs[:20], other)
    with pytest.raises(ProjectError, match="lince prior"):
        read_corpora(project, TrainConfig(prior_folds=2), other, None)
