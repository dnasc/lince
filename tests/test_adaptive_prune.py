import dataclasses
import shutil

import pytest
from fastapi.testclient import TestClient

from lince.core.document import Document
from lince.core.env import AnnotationEnv
from lince.core.settings import Settings
from lince.engines.rust import make_engine
from lince.features.cache import FeatureStore
from lince.kb.store import KnowledgeBase
from lince.project.config import TrainConfig
from lince.project.project import Project, ProjectError
from lince.project.training import build_prior, train_project
from lince.ranking.disambiguate import Disambiguator
from lince.ranking.prune import keep_best
from lince.serving.api import create_app, project_batch_engine
from tests import marks
from tests.test_project import TOY, project  # noqa: F401 (fixture)


@pytest.mark.parametrize(
    ("pool", "score", "want"),
    [
        (
            [[1, 2, 3, 4], [5, 6, 7, 8], [9], []],
            [9, 2, 1, 0, 5, 5, 4.9, 4.8, 0],
            [[1], [5, 6, 7], [9], []],
        ),
        ([[7, 3, 9], [4, 5, 6]], [0] * 6, [[7, 3, 9], [4]]),
    ],
)
def test_document_budget_and_ties(pool, score, want):
    pairs = [(i, e) for i, row in enumerate(pool) for e in row]
    seeds = [e for _, e in reversed(pairs)]
    s = Settings(prune_min=1, prune_k=2, prune_max=3)
    kept, new_seeds = keep_best(s, pool, seeds, pairs, score, None)
    assert kept == want
    assert sum(map(len, kept)) == sum(min(2, len(row)) for row in pool)
    assert new_seeds == [e for e in seeds if any(e in row for row in kept)]


@pytest.mark.parametrize("limits", [{"prune_min": 0}, {"prune_k": 4}, {"prune_max": 9}])
def test_invalid_limits(limits):
    cfg = {"prune_max": 30, **limits}
    with pytest.raises(ValueError, match="prune_min <= prune_k <= prune_max"):
        Settings(**cfg)


def test_requires_stage_one_model():
    with pytest.raises(ValueError, match="needs a stage-1 model"):
        TrainConfig(prune=False, prune_max=30)
    kb = KnowledgeBase(":memory:")
    try:
        dis = Disambiguator(kb, Settings(prune_max=30))
        with pytest.raises(ValueError, match="needs Settings.prune_model_path"):
            dis._prune(Document("empty", "", []), [], [], {})
    finally:
        kb.close()


def test_settings_reject_adaptive_pruning_with_coreference_on_construction():
    with pytest.raises(ValueError, match="cannot be combined with coreference"):
        Settings(prune_max=30, coref=True)
    with pytest.raises(ValueError, match="cannot be combined with coreference"):
        dataclasses.replace(Settings(coref=True), prune_max=30)


def test_adaptive_disambiguation_rejects_coreference():
    kb = KnowledgeBase(":memory:")
    try:
        with pytest.raises(ValueError, match="cannot be combined with coreference"):
            Disambiguator(kb, Settings(prune_max=30, coref=True))
    finally:
        kb.close()


def test_train_card_and_serve_adaptive_project(project, tmp_path):  # noqa: F811
    root = tmp_path / "adaptive"
    shutil.copytree(project.root, root)
    p = Project.open(root)
    train, dev = (TOY / "corpus" / f"{name}.jsonl" for name in ("train", "dev"))
    build_prior(p, [train])
    train_project(
        p,
        train,
        dev,
        prior_folds=2,
        iterations=30,
        threads=2,
        use=(),
        prune_min=1,
        prune_k=2,
        prune_max=5,
    )
    p = Project.open(root)
    s = p.settings("fast")
    assert s.prune_model_path and (s.prune_min, s.prune_k, s.prune_max) == (1, 2, 5)
    kb = p.kb()
    try:
        doc = marks.doc("<entity>Santos</entity> joga em <entity>São Paulo</entity>.")
        dis = p.disambiguator(kb, "fast")
        assert isinstance(dis, Disambiguator)
        pool, _, _ = dis.candidates_only(doc)
        results, _ = dis.run(doc)
        pairs, _ = dis.features(doc)
        assert len(pairs) == sum(min(s.prune_k, len(row)) for row in pool)
        assert [len(r.candidates) for r in results] == [
            sum(mi == k for mi, _ in pairs) for k in range(len(results))
        ]
        with pytest.raises(ValueError, match="prune_max"):
            p.disambiguator(kb, "fast", prune_max=6).run(doc)
        store = FeatureStore(kb)
        fixed = p.settings("fast", prune_max=None)
        assert store.key(s, str(train)) != store.key(fixed, str(train))
        assert store.key(fixed, str(train)) == store.key(
            p.settings("fast", prune_max=None, prune_min=2), str(train)
        )
        assert (
            project_batch_engine(p, kb, "fast", s, limits=AnnotationEnv(batch_engine="auto"))
            is None
        )
        with pytest.raises(ProjectError, match="adaptive pruning"):
            project_batch_engine(p, kb, "fast", s, limits=AnnotationEnv(batch_engine="rust"))
        with pytest.raises(ValueError, match="adaptive pruning"):
            make_engine(kb, model_path=s.model_path, prune_model_path=s.prune_model_path)
        app = create_app(kb, disambiguator=dis, writable=False)
        with TestClient(app) as client:
            response = client.post(
                "/disambiguate/batch",
                json={
                    "documents": [
                        marks.body("<entity>Santos</entity> joga em <entity>São Paulo</entity>.")
                    ]
                },
            )
        assert response.status_code == 200
        rows = response.json()["results"][0]["entities"]
        assert [r["entity"] for r in rows] == [r.uri for r in results]
    finally:
        kb.close()
