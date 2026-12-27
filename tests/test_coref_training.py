"""``lince train --coref``: the pairwise coreference model is fit with the bundle and bound to it (#274)."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from lince.core.document import Document, Mention
from lince.index.coref import PAIR_FEATURES
from lince.project.builder import build_project
from lince.project.config import TrainConfig
from lince.project.coref_training import THRESHOLDS, best_threshold, fit_pair, pair_rows
from lince.project.project import Project
from lince.project.training import build_prior, train_project
from tests import marks
from tests.test_annotate import TOY, quiet

FIT = {"use": [], "iterations": 25, "prior_folds": 2, "seed": 3, "threads": 2}


def _with_surnames(src: Path, out: Path) -> Path:
    """Each document again, plus a sentence naming its first two-word PER mention by the last word."""
    lines = []
    for line in src.read_text().splitlines():
        d = json.loads(line)
        per = next(
            (m for m in d["mentions"] if m.get("tag") == "PER" and " " in m["surface"]), None
        )
        if per is not None:
            last = per["surface"].split()[-1]
            start = len(d["text"]) + 1
            d["text"] += f" {last} voltou."
            d["mentions"].append(
                {
                    "start": start,
                    "end": start + len(last),
                    "surface": last,
                    "entity": per["entity"],
                    "tag": "PER",
                }
            )
        lines.append(json.dumps(d, ensure_ascii=False))
    out.write_text("\n".join(lines) + "\n")
    return out


@pytest.fixture(scope="module")
def corpora(tmp_path_factory) -> tuple[Path, Path, Path]:
    d = tmp_path_factory.mktemp("coref_corpus")
    train = _with_surnames(TOY / "corpus" / "train.jsonl", d / "train.jsonl")
    dev = _with_surnames(TOY / "corpus" / "dev.jsonl", d / "dev.jsonl")
    cfg = d / "config.yaml"
    cfg.write_text(
        (TOY / "config.yaml").read_text().replace("[kg/toy.ttl]", f"[{TOY / 'kg' / 'toy.ttl'}]")
    )
    return cfg, train, dev


@pytest.fixture(scope="module")
def trained(corpora, tmp_path_factory) -> Path:
    cfg, train, dev = corpora
    proj, _ = build_project(cfg, tmp_path_factory.mktemp("coref_project") / "p", log=quiet)
    build_prior(proj, [train])
    train_project(proj, train, dev, log=quiet, coref=True, **FIT)
    return proj.root


@pytest.fixture
def root(trained, tmp_path) -> Path:
    return Path(shutil.copytree(trained, tmp_path / "project"))


def _cards(root: Path) -> dict[str, dict]:
    models = Project.open(root).manifest.models
    return {
        k: json.loads((root / v.path).with_suffix(".cbm.json").read_text())
        for k, v in models.items()
    }


def test_the_pair_model_ships_in_the_bundle_and_binds_the_ranker(root):
    cards = _cards(root)
    assert set(cards) == {"pair", "prune", "ranker"}
    pair = cards["pair"]
    assert pair["features"] == list(PAIR_FEATURES)
    assert pair["threshold"] in THRESHOLDS and pair["dev"]["F1"] > 0
    assert cards["prune"]["pair_model_sha256"] == pair["sha256"]
    assert cards["ranker"]["pair_model_sha256"] == pair["sha256"]
    s = cards["ranker"]["settings"]
    assert (s["heuristic_expansion"], s["coref"], s["coref_links"]) == (False, True, "model")
    assert s["coref_threshold"] == pair["threshold"]
    assert "coref_p" in cards["ranker"]["features"]

    proj = Project.open(root)
    served = proj.settings("fast")
    assert served.coref_model_path == str(root / proj.manifest.models["pair"].path)
    kb = proj.kb()
    try:
        res, _ = proj.disambiguator(kb, "fast").run(marks.doc("<entity>Santos</entity> venceu."))
        assert len(res) == 1
    finally:
        kb.close()


def test_a_project_that_moved_still_serves_its_pair_model(root, tmp_path):
    moved = Path(shutil.move(root, tmp_path / "moved"))
    proj = Project.open(moved)
    kb = proj.kb()
    try:
        pair = proj.disambiguator(kb, "fast").s.coref_model_path
        assert pair is not None and pair.startswith(str(moved))
    finally:
        kb.close()


def test_another_pair_model_is_refused(root):
    proj = Project.open(root)
    pair = root / proj.manifest.models["pair"].path
    pair.write_bytes(pair.read_bytes() + b"\0")
    kb = proj.kb()
    try:
        with pytest.raises(ValueError, match="pairwise coreference model differs"):
            proj.disambiguator(kb, "fast").run(marks.doc("<entity>Santos</entity> venceu."))
    finally:
        kb.close()


def test_retraining_without_coref_drops_the_pair_model(root, corpora):
    _, train, dev = corpora
    train_project(Project.open(root), train, dev, log=quiet, **FIT)
    cards = _cards(root)
    assert set(cards) == {"prune", "ranker"}
    assert "pair_model_sha256" not in cards["ranker"]
    assert cards["ranker"]["settings"]["heuristic_expansion"] is True


def _doc(*names: tuple[str, str | None]) -> Document:
    ms, text = [], ""
    for surface, gold in names:
        ms.append(Mention(len(text), len(text) + len(surface), surface, gold, "PER"))
        text += surface + " "
    return Document("d", text, ms)


class _NoPrior:
    def prior(self, surfaces, k):
        return [[] for _ in surfaces]


def test_pair_rows_are_positive_for_the_same_gold_only():
    docs = [_doc(("Ana Lima", "a"), ("Lima", "a"), ("Rui", None), ("Rui", None)), _doc(("X", "x"))]
    x, y, _ = pair_rows(_NoPrior(), docs)  # pyright: ignore[reportArgumentType]
    assert x.shape == (6, len(PAIR_FEATURES))
    assert y.tolist() == [1, 0, 0, 0, 0, 0]  # a NIL pair is not a link


def test_the_threshold_is_the_first_best_f1():
    y = np.array([1, 1, 0, 0])
    assert best_threshold(np.array([0.9, 0.6, 0.55, 0.1]), y)[0] == 0.6
    assert best_threshold(np.array([0.9, 0.9, 0.1, 0.1]), y) == (
        0.5,
        {"P": 1.0, "R": 1.0, "F1": 1.0},
    )


def test_no_coreferent_pair_fits_no_model():
    rows = (np.zeros((3, len(PAIR_FEATURES))), np.zeros(3), [""] * 3)
    assert fit_pair((rows, rows), 0, 1) is None


def test_coref_with_adaptive_pruning_is_refused_at_configuration():
    with pytest.raises(ValueError, match="adaptive pruning cannot be combined with coreference"):
        TrainConfig(coref=True, prune_max=20)


def test_no_coreferent_pair_trains_without_coref_and_drops_the_old_pair(root, corpora, monkeypatch):
    import lince.project.coref_training as ct

    _, train, dev = corpora
    monkeypatch.setattr(ct, "fit_pair", lambda *_a, **_k: None)
    train_project(Project.open(root), train, dev, log=quiet, coref=True, **FIT)
    cards = _cards(root)
    assert set(cards) == {"prune", "ranker"}
    assert "pair_model_sha256" not in cards["ranker"]
    s = cards["ranker"]["settings"]
    assert (s["coref"], s["heuristic_expansion"], s["coref_model_path"]) == (False, True, None)
