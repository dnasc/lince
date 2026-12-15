"""dense_gate on a prior like `lince prior`'s alias term, where a key one entity carries has p = 1
(issue #175)."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lince.core.document import Document
from lince.index.candidates import Candidates
from lince.kb.store import KnowledgeBase
from lince.ranking.disambiguate import Disambiguator, Settings
from tests.test_columns import DIM, _dense_dir
from tests.test_kb import BASE, R, nt

TEXT = "<entity>Angela Merkel</entity> met in <entity>Berlin</entity>."


@pytest.fixture(scope="module")
def kb(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gate")
    (tmp / "base.nt").write_text(nt(BASE), encoding="utf-8")
    k = KnowledgeBase(tmp / "kb.duckdb")
    k.ingest([tmp / "base.nt"])
    rows = [
        ("Angela Merkel", R + "Angela_Merkel", 0.3),
        ("Berlin", R + "Berlin", 0.4),
        ("Berlin", R + "Berlin,_New_Hampshire", 0.2),
    ]
    m, q, c = zip(*rows, strict=True)
    pq.write_table(pa.table({"mention": m, "qid": q, "count": c}), tmp / "pem.parquet")
    k.load_pem(tmp / "pem.parquet", prefix="")
    yield k
    k.close()


@pytest.fixture(scope="module")
def dense(kb, tmp_path_factory):
    n = kb.graph.n
    vec = np.random.default_rng(0).normal(size=(n + 1, DIM))
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    path = tmp_path_factory.mktemp("dense") / "dense"
    return _dense_dir(path, vec, np.ones(n + 1, bool), {"model": f"hash:{DIM}"})


def _retrieved(kb, dense, monkeypatch, **kw):
    seen = []
    monkeypatch.setattr(Candidates, "_add_dense", lambda self, d, labels, pm: seen.extend(labels))
    s = Settings(prior_k=5, common_entities=True, dense_path=dense, dense_k=2, **kw)
    Disambiguator(kb, s)._candidates(Document.from_annotated(TEXT))
    return sorted(seen)


def test_gate_skips_a_key_one_entity_carries_unless_above_one(kb, dense, monkeypatch):
    assert _retrieved(kb, dense, monkeypatch) == [1]
    assert _retrieved(kb, dense, monkeypatch, dense_gate=1.01) == [0, 1]
