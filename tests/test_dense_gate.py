"""dense_gate and dense_gate_count on the toy KB with a prior that has counts (issue #175)."""

import dataclasses

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lince.core.document import Document
from lince.engines.annotate import rust_blockers
from lince.features.cache import extraction_settings
from lince.index.candidates import Candidates
from lince.kb.store import KnowledgeBase
from lince.ranking.disambiguate import Disambiguator, Settings
from tests.test_columns import DIM, _dense_dir
from tests.test_kb import BASE, R, nt

TEXT = "<entity>Angela Merkel</entity> met in <entity>Berlin</entity> and <entity>Japan</entity>."
MERKEL, BERLIN, JAPAN = 0, 1, 2  # mention indices in TEXT


def _kb(tmp, pem_rows):
    (tmp / "base.nt").write_text(nt(BASE), encoding="utf-8")
    k = KnowledgeBase(tmp / "kb.duckdb")
    k.ingest([tmp / "base.nt"])
    if pem_rows:
        m, q, c = zip(*pem_rows, strict=True)
        pq.write_table(pa.table({"mention": m, "qid": q, "count": c}), tmp / "pem.parquet")
        k.load_pem(tmp / "pem.parquet", prefix="")
    return k


@pytest.fixture(scope="module")
def kb(tmp_path_factory):
    # Merkel: the alias term only (p = 1, count 0.3); Berlin: p 0.96 with corpus counts; Japan:
    # one corpus observation (count 1)
    k = _kb(
        tmp_path_factory.mktemp("gate"),
        [
            ("Angela Merkel", R + "Angela_Merkel", 0.3),
            ("Berlin", R + "Berlin", 5.0),
            ("Berlin", R + "Berlin,_New_Hampshire", 0.2),
            ("Japan", R + "Japan", 1.0),
        ],
    )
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


def test_gate_closes_on_p_alone_by_default(kb, dense, monkeypatch):
    assert _retrieved(kb, dense, monkeypatch) == []
    assert _retrieved(kb, dense, monkeypatch, dense_gate=1.01) == [MERKEL, BERLIN, JAPAN]


def test_count_gate_retrieves_where_the_confident_prior_has_no_corpus_weight(
    kb, dense, monkeypatch
):
    assert _retrieved(kb, dense, monkeypatch, dense_gate_count=1.0) == [MERKEL]
    assert _retrieved(kb, dense, monkeypatch, dense_gate_count=2.0) == [MERKEL, JAPAN]


def test_prior_evidence(kb, tmp_path):
    assert kb.prior_evidence(["Berlin", "berlin", "Japan", "Nowhere"], 0.9) == [5.0, 5.0, 1.0, 0.0]
    assert kb.prior_evidence(["Berlin"], 0.99) == [0.0]
    assert kb.prior_evidence([""], 0.9) == [0.0]
    bare = _kb(tmp_path, [])
    try:
        assert bare.prior_evidence(["Berlin"], 0.9) == [0.0]
    finally:
        bare.close()


def test_count_gate_is_refused_by_rust_and_keyed_only_when_set():
    off = Settings(algorithm="ranker", graph_mode="fast")
    on = dataclasses.replace(off, dense_gate_count=1.0)
    assert rust_blockers(off) == []
    assert rust_blockers(on) == ["dense_gate_count is set"]
    assert "dense_gate_count" not in extraction_settings(off)
    assert extraction_settings(on)["dense_gate_count"] == 1.0
