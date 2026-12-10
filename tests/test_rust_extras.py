"""Parity of the Rust engine's pagerank, ppr, gnn and types groups with the Python columns (toy KB,
a tiny model2vec model written by the test, synthetic artefacts)."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

rc = pytest.importorskip("lince_core")

from lince.core.document import Document
from lince.engines.rust import _types_csr, annotate_args, make_engine
from lince.features.registry import feature_columns
from lince.kb.store import KnowledgeBase
from lince.ranking.disambiguate import Disambiguator, Settings
from tests.test_columns import BERLIN_NH, DIM, MERKEL, _dense_dir, _fit, _gnn_dir, _graph_dir
from tests.test_kb import BASE, nt

ENC = "tiny-m2v"
TEXTS = [
    "<entity>Angela Merkel</entity> lives in <entity>Berlin</entity> since 2005, "
    "<entity>Merkel</entity> said.",
    "<entity>Barack Obama</entity> visits <entity>Angela Merkel</entity> in <entity>Berlin</entity>"
    " , the capital of <entity>Germany</entity> , not <entity>Japan</entity> .",
    "<entity>Berlin</entity> is a city .",
]
# float32 MLPs and dot products summed in another order than numpy's BLAS
TOL = dict.fromkeys(
    ["gnn_sim", "gnn_gap", "gnn_coh", "gnn_coh_w", "gnn_coh_gap", "kge_coh", "kge_coh_w"], 1e-6
) | dict.fromkeys(["kge_gap", "dense_sim", "dense_gap"], 1e-6)
TOL |= dict.fromkeys(["type_sum", "type_mean", "type_cos", "type_max", "type_cos_gap"], 1e-5)
TOL |= {"type_ll": 1e-4, "type_ll_gap": 1e-4, "gnn_rank": 1.0, "dense_rank": 1.0}


def tiny_model(out: Path) -> Path:
    from safetensors.numpy import save_file
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

    words = sorted({w.lower() for t in TEXTS for w in Document.from_annotated(t).text.split()})
    vocab = {w: i for i, w in enumerate(["[UNK]", *words])}
    tok = Tokenizer(models.WordLevel(vocab, "[UNK]"))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    out.mkdir()
    tok.save(str(out / "tokenizer.json"))
    emb = np.random.default_rng(1).standard_normal((len(vocab), DIM)).astype(np.float32)
    save_file({"embeddings": emb}, str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps({"model_type": "model2vec", "normalize": True}))
    return out


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    from model2vec import StaticModel

    from lince.index import dense

    tmp = tmp_path_factory.mktemp("rx")
    (tmp / "base.nt").write_text(nt(BASE), encoding="utf-8")
    kb = KnowledgeBase(tmp / "kb.duckdb")
    kb.ingest([tmp / "base.nt"])
    kb.load_index()
    n = kb.graph.n
    rng = np.random.default_rng(0)
    model_dir = tiny_model(tmp / "m2v")
    enc = dense.Encoder.__new__(dense.Encoder)
    enc.name, enc._dim, enc._st = ENC, 0, None
    enc._m2v = StaticModel.from_pretrained(str(model_dir))
    dense._ENCODERS[f"{ENC}@128"] = enc

    vec = rng.normal(size=(n + 1, DIM))
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    dense_dir = _dense_dir(tmp / "dense", vec, np.ones(n + 1, bool), {"model": ENC})
    kge_dir = _dense_dir(tmp / "kge", rng.normal(size=(n + 1, DIM)), np.ones(n + 1, bool), {})
    gnn = Path(_gnn_dir(tmp / "gnn", n, rng))
    (gnn / "card.json").write_text(json.dumps({"encoder": ENC, "window": 40, "tower_sha256": "t"}))
    graph, _ = _graph_dir(tmp / "graph", kb)
    types = tmp / "types"
    (types / "typer").mkdir(parents=True)
    classes = {MERKEL: [2, 0], 4: [1], BERLIN_NH: [0, 1]}
    rows = [classes.get(e, []) for e in range(n)]
    np.save(types / "indptr.npy", np.cumsum([0] + [len(r) for r in rows]))
    np.save(types / "indices.npy", np.array([c for r in rows for c in r], dtype=np.int16))
    (types / "vocab.json").write_text(json.dumps(["team", "city", "person"]))
    np.savez(
        types / "typer" / "weights.npz",
        w1=rng.normal(size=(4 * DIM, 8)).astype(np.float32),
        b1=rng.normal(size=8).astype(np.float32),
        w2=rng.normal(size=(8, 3)).astype(np.float32),
        b2=np.zeros(3, np.float32),
    )
    (types / "typer" / "card.json").write_text(json.dumps({"encoder": ENC}))
    s = Settings(
        algorithm="ranker",
        graph_mode="fast",
        max_out_degree=200,
        dense_path=dense_dir,
        dense_k=3,
        kge_path=kge_dir,
        type_path=str(types),
        gnn_path=str(gnn),
        graph_extra=("pr", "ppr"),
        graph_dir=graph,
    )
    feats = feature_columns(s)
    model = _fit(tmp / "ranker.cbm", len(feats), 0)
    card = {"features": list(feats), "settings": dataclasses.asdict(s), "kge": True}
    card |= {"gnn": {"tower_sha256": "t"}, "dense_model": ENC}
    Path(model + ".json").write_text(json.dumps(card))
    s = dataclasses.replace(s, model_path=model)
    yield kb, s, str(model_dir)
    dense._ENCODERS.pop(f"{ENC}@128", None)
    kb.close()


def engine(kb, s, model_dir, **kw):
    return make_engine(
        kb,
        dense_path=s.dense_path,
        model_dir=model_dir,
        kge_path=s.kge_path,
        model_path=s.model_path,
        prior_k=s.prior_k,
        dense_k=s.dense_k,
        dense_pool=s.dense_pool,
        dense_pop=s.dense_pop,
        dense_gate=s.dense_gate,
        context_chars=s.context_chars,
        prune_k=s.prune_k,
        max_out_degree=s.max_out_degree,
        **kw,
    )


def test_d_groups_match_python(setup):
    kb, s, model_dir = setup
    d = Disambiguator(kb, s)
    eng = engine(kb, s, model_dir)  # gnn, types and graph_extra come from the card
    feats = feature_columns(s)
    mx = np.zeros(len(feats))
    for t in TEXTS:
        doc = Document.from_annotated(t)
        text, ments = annotate_args(doc)
        dbg = eng.annotate_debug(text, ments)
        per, seeds, priors = d._candidates(doc)
        kept, _ = d._prune(doc, per, seeds, priors)
        d._tl.graph = kb.graph
        pairs, x = d._features(doc, kept, priors, None, {})
        assert dbg["pairs2"] == pairs and len(pairs) > 1
        mx = np.maximum(mx, np.abs(x - dbg["x2"]).max(0))
        assert [u for u, _ in eng.annotate_uris(text, ments)] == [r.uri for r in d.run(doc)[0]]
    bad = {f: v for f, v in zip(feats, mx, strict=True) if v > TOL.get(f, 1e-9)}
    assert not bad, bad


def test_refusals(setup):
    kb, s, model_dir = setup
    with pytest.raises(ValueError, match="mw"):
        engine(kb, s, model_dir, graph_extra=("pr", "mw"))
    with pytest.raises(ValueError, match="graph_dir"):
        engine(kb, s, model_dir, graph_extra=("pr",), graph_dir="")
    with pytest.raises(ValueError, match="mention_model_dir"):
        make_engine(kb, kge_path=s.kge_path, model_path=s.model_path, max_out_degree=200)
    other = Path(model_dir).parent / "other_dense"
    di = json.loads((Path(s.dense_path) / "card.json").read_text())
    _dense_dir(other, np.zeros((kb.graph.n + 1, DIM)), np.ones(kb.graph.n + 1, bool), di)
    (other / "card.json").write_text(json.dumps({"model": "another-model"}))
    with pytest.raises(ValueError, match="encodes mentions with"):
        engine(kb, dataclasses.replace(s, dense_path=str(other)), model_dir)


def test_types_csr_folds_refreshed_rows():
    from lince.artefacts.types import TypeIndex

    ti = TypeIndex(["a", "b", "c"], np.array([0, 1, 1, 3]), np.array([2, 0, 1], np.int16))
    indptr, indices = _types_csr(ti)
    assert indptr.tolist() == [0, 1, 1, 3] and indices.dtype == np.int16
    ti.patch([1, 4], [[1, 2], [0]])
    indptr, indices = _types_csr(ti)
    assert indptr.tolist() == [0, 1, 3, 5, 5, 6]
    assert indices.tolist() == [2, 1, 2, 0, 1, 0]


def test_annotate_falls_back_only_for_what_the_engine_lacks(setup):
    from typing import Any, cast

    from lince.engines.annotate import make_rust_engine, rust_blockers

    kb, s, _ = setup
    assert rust_blockers(s) == []
    why = rust_blockers(dataclasses.replace(s, graph_extra=("pr", "mw", "tc")))
    assert why == ["graph_extra ['mw', 'tc'] (the engine computes pr and ppr only)"]
    with pytest.raises(ValueError, match="mention_model_dir"):
        make_rust_engine(cast(Any, None), kb, dataclasses.replace(s, dense_path=None), None)
