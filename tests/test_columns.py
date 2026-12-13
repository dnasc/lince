"""Feature columns, model cards, pruning and candidate branches on the toy KB with synthetic
artefacts (hash encoder, hand-made vectors, type index, graph aux, tiny CatBoost models)."""

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from lince.core.document import Document, Mention
from lince.features.columns import ColumnResources
from lince.features.registry import CHEAP_COLUMNS, SECOND_COLUMNS, feature_columns
from lince.kb.store import KnowledgeBase
from lince.ranking.disambiguate import Disambiguator, Settings, check_model_card
from lince.ranking.modelcard import load_ranker, load_second_ranker
from tests.test_kb import BASE, nt

DIM = 16
TEXT = (
    "<entity>Angela Merkel</entity> lives in <entity>Berlin</entity> since 2005, "
    "<entity>Merkel</entity> said."
)
MERKEL, BERLIN, BERLIN_NH = 2, 4, 5  # entity ids of the toy KB


@pytest.fixture(scope="module")
def kb(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cols")
    (tmp / "base.nt").write_text(nt(BASE), encoding="utf-8")
    k = KnowledgeBase(tmp / "kb.duckdb")
    k.ingest([tmp / "base.nt"])
    yield k
    k.close()


def _dense_dir(path, vectors, has, card):
    path.mkdir()
    np.save(path / "vectors.npy", vectors.astype(np.float16))
    np.save(path / "has.npy", has)
    (path / "card.json").write_text(json.dumps(card))
    return str(path)


def _gnn_dir(gnn, n, rng):
    gnn.mkdir()
    z = rng.normal(size=(n + 1, 4))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    has = np.ones(n + 1, bool)
    has[BERLIN_NH] = False
    np.save(gnn / "vectors.npy", z.astype(np.float16))
    np.save(gnn / "has.npy", has)
    np.savez(
        gnn / "tower.npz",
        w1=rng.normal(size=(4 * DIM, 8)),
        b1=np.zeros(8),
        w2=rng.normal(size=(8, 4)),
        b2=np.zeros(4),
    )
    card = {"encoder": f"hash:{DIM}", "tower_sha256": "t1"}
    (gnn / "card.json").write_text(json.dumps(card))
    return str(gnn)


def _graph_dir(graph, kb):
    n = kb.graph.n
    graph.mkdir()
    rev = kb.graph.base.T.tocsr()
    rev.sort_indices()
    pr = (np.arange(n, dtype=np.float32) + 1) / (n * (n + 1) / 2)
    np.save(graph / "pagerank.npy", pr)
    np.save(graph / "rev_indptr.npy", rev.indptr.astype(np.int64))
    np.save(graph / "rev_indices.npy", rev.indices.astype(np.int32))
    (graph / "card.json").write_text(json.dumps({"kb_fingerprint": kb.fingerprint()}))
    return str(graph), pr


@pytest.fixture(scope="module")
def art(kb, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("art")
    n = kb.graph.n
    rng = np.random.default_rng(0)
    out = {"n": n}

    dense = rng.normal(size=(n + 1, DIM))
    dense /= np.linalg.norm(dense, axis=1, keepdims=True)
    out["dense"] = _dense_dir(tmp / "dense", dense, np.ones(n + 1, bool), {"model": f"hash:{DIM}"})

    kge = np.zeros((n + 1, DIM))
    kge[:, 2] = 1.0
    kge[MERKEL, 0] = kge[BERLIN, 0] = 1.0
    kge[MERKEL, 2] = kge[BERLIN, 2] = 0.0
    kge[BERLIN_NH, 1], kge[BERLIN_NH, 2] = 1.0, 0.0
    out["kge"] = _dense_dir(tmp / "kge", kge, np.ones(n + 1, bool), {"model": f"hash:{DIM}"})

    team = tmp / "team"
    team.mkdir()
    flags = np.zeros(n + 1, np.int8)
    flags[BERLIN_NH] = 1
    np.save(team / "flags.npy", flags)
    out["team"], out["flags"] = str(team), flags

    types = tmp / "types"
    (types / "typer").mkdir(parents=True)
    classes = {MERKEL: [2], BERLIN: [1], BERLIN_NH: [0, 1]}
    rows = [classes.get(e, []) for e in range(n)]
    np.save(types / "indptr.npy", np.cumsum([0] + [len(r) for r in rows]))
    np.save(types / "indices.npy", np.array([c for r in rows for c in r], dtype=np.int16))
    (types / "vocab.json").write_text(json.dumps(["team", "city", "person"]))
    np.savez(
        types / "typer" / "weights.npz",
        w1=rng.normal(size=(4 * DIM, 8)),
        b1=np.zeros(8),
        w2=rng.normal(size=(8, 3)),
        b2=np.zeros(3),
    )
    (types / "typer" / "card.json").write_text(json.dumps({"encoder": f"hash:{DIM}"}))
    out["types"], out["n_types"] = str(types), [len(r) for r in rows]

    out["gnn"] = _gnn_dir(tmp / "gnn", n, rng)

    out["graph"], out["pagerank"] = _graph_dir(tmp / "graph", kb)
    return out


def _settings(art, **kw):
    return Settings(
        algorithm="ranker",
        dense_path=art["dense"],
        dense_k=3,
        kge_path=art["kge"],
        team_path=art["team"],
        type_path=art["types"],
        gnn_path=art["gnn"],
        doc_context=True,
        coref=True,
        graph_extra=("pr", "mw", "ppr", "tc"),
        graph_dir=art["graph"],
        tcoh_path=art["types"],
        **kw,
    )


def _col(s, x, name):
    return x[:, feature_columns(s).index(name)]


def test_every_group_in_registry_order_with_known_values(kb, art):
    s = _settings(art)
    doc = Document.from_annotated(TEXT)
    pairs, x = Disambiguator(kb, s).features(doc)
    assert x.shape == (len(pairs), len(feature_columns(s))) and np.isfinite(x).all()
    assert pairs == [(0, MERKEL), (1, BERLIN), (1, BERLIN_NH), (2, MERKEL)]
    ent = np.array([e for _, e in pairs])

    # dense retrieval added Berlin, New Hampshire and skipped the disambiguation page
    assert _col(s, x, "src_dense")[2] == 1 and _col(s, x, "src_exact")[2] == 0
    assert _col(s, x, "cand_is_team").tolist() == art["flags"][ent].tolist()
    digits = sum(c.isdigit() for c in doc.text) / len(doc.text)
    assert np.allclose(_col(s, x, "doc_digits"), digits)
    assert np.allclose(
        _col(s, x, "log_pagerank"), np.log(art["pagerank"][ent] * art["n"] + 1e-9), atol=1e-5
    )
    assert _col(s, x, "type_n").tolist() == [art["n_types"][e] for e in ent]
    assert _col(s, x, "gnn_sim")[2] == -1.0  # no gnn vector for Berlin, New Hampshire
    # kge: Merkel and Berlin share a vector, Berlin NH is orthogonal to every other candidate
    assert np.allclose(_col(s, x, "kge_coh"), [1.0, 1.0, 0.0, 1.0], atol=1e-3)
    assert np.allclose(_col(s, x, "kge_gap"), [0.0, 0.0, 1.0, 0.0], atol=1e-3)
    # "Merkel" borrows from "Angela Merkel" (two tokens)
    assert _col(s, x, "coref_has").tolist() == [0, 0, 0, 1]
    assert _col(s, x, "coref_tokens")[3] == 2 and _col(s, x, "coref_cand")[3] == 1


def test_fast_graph_mode_gives_the_bfs_coherence(kb, art):
    doc = Document.from_annotated(TEXT)
    bfs = _settings(art)
    fast = dataclasses.replace(bfs, graph_mode="fast")
    _, xb = Disambiguator(kb, bfs).features(doc)
    _, xf = Disambiguator(kb, fast).features(doc)
    assert np.allclose(_col(bfs, xb, "coherence"), _col(fast, xf, "coherence"))
    assert _col(bfs, xb, "hits_auth").any() and not _col(fast, xf, "hits_auth").any()


def _fit(path, width, seed):
    from catboost import CatBoost

    rng = np.random.default_rng(seed)
    cb = CatBoost({"iterations": 5, "depth": 2, "verbose": False, "allow_writing_files": False})
    cb.fit(rng.normal(size=(40, width)), rng.normal(size=40))
    cb.save_model(str(path))
    return str(path)


def _card(path, features, s, **extra):
    card = {"features": list(features), "settings": dataclasses.asdict(s), **extra}
    (path.parent / (path.name + ".json")).write_text(json.dumps(card))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _bound(art, s):
    return {"kge": True, "dense_model": f"hash:{DIM}"} | (
        {"gnn": {"tower_sha256": "t1"}} if s.gnn_path else {}
    )


@pytest.fixture(scope="module")
def ranked(art, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("models")
    s0 = _settings(art, prune_k=1)
    prune = _fit(tmp / "prune.cbm", len(CHEAP_COLUMNS), 1)
    ps = dataclasses.replace(s0, prune_model_path=None, gnn_path=None)
    _card(tmp / "prune.cbm", CHEAP_COLUMNS, ps, **_bound(art, ps))
    s1 = dataclasses.replace(s0, prune_model_path=prune)
    model = _fit(tmp / "ranker.cbm", len(feature_columns(s1)), 2)
    _card(
        tmp / "ranker.cbm",
        feature_columns(s1),
        s1,
        prune_model_sha256=_sha(prune),
        **_bound(art, s1),
    )
    s2 = dataclasses.replace(s1, model_path=model)
    model2 = _fit(tmp / "second.cbm", len(feature_columns(s2, "second")), 3)
    _card(
        tmp / "second.cbm",
        feature_columns(s2, "second"),
        s2,
        prune_model_sha256=_sha(prune),
        first_model_sha256=_sha(model),
        **_bound(art, s2),
    )
    return dataclasses.replace(s2, second_pass=True, model2_path=model2)


def test_ranker_with_pruning_and_second_pass(kb, ranked):
    doc = Document.from_annotated(TEXT)
    d = Disambiguator(kb, ranked)
    results, _ = d.run(doc)
    # prune_k=1 cut Berlin to one candidate; the borrowed coref candidate of "Merkel" survives
    assert [len(r.candidates) for r in results] == [1, 1, 1]
    assert (results[2].uri or "").endswith("Angela_Merkel")

    pairs, x = d.features(doc)
    s1 = d._model().predict(x, prediction_type="RawFormulaVal")
    x2 = np.column_stack([x, d.second_columns(pairs, len(doc.mentions), s1)])
    s2 = d._model2().predict(x2, prediction_type="RawFormulaVal")
    assert x2.shape[1] == len(feature_columns(ranked, "second"))
    assert [r.score for r in results] == pytest.approx(s2.tolist())
    assert d._model2() is d._model2() and d._prune_model() is d._prune_model()


def test_model_loading_refuses_mismatches(kb, ranked, tmp_path):
    with pytest.raises(ValueError, match="needs Settings.model_path"):
        load_ranker(dataclasses.replace(ranked, model_path=None), ())
    with pytest.raises(ValueError, match="needs Settings.model2_path"):
        load_second_ranker(dataclasses.replace(ranked, model2_path=None), ())
    # the second-pass card pins the first model's hash
    other = tmp_path / "other.cbm"
    other.write_bytes(Path(ranked.model_path).read_bytes() + b"x")
    with pytest.raises(ValueError, match="another first-pass model"):
        load_second_ranker(
            dataclasses.replace(ranked, model_path=str(other)), feature_columns(ranked, "second")
        )
    feats = feature_columns(ranked)
    with pytest.raises(ValueError, match="stage-1 pruning model differs"):
        check_model_card(
            ranked.model_path, feats, dataclasses.replace(ranked, prune_model_path=None)
        )
    gnn2 = tmp_path / "gnn2"
    gnn2.mkdir()
    for f in ("vectors.npy", "has.npy", "tower.npz"):
        (gnn2 / f).write_bytes((Path(ranked.gnn_path) / f).read_bytes())
    (gnn2 / "card.json").write_text(json.dumps({"tower_sha256": "t2"}))
    with pytest.raises(ValueError, match="gnn embedding"):
        check_model_card(
            ranked.model_path,
            feats,
            dataclasses.replace(ranked, gnn_path=str(gnn2)),
            ignore=("gnn_path",),
        )
    dense2 = _dense_dir(tmp_path / "dense2", np.zeros((2, 4)), np.zeros(2, bool), {"model": "m"})
    with pytest.raises(ValueError, match="dense encoder differs"):
        check_model_card(ranked.model_path, feats, dataclasses.replace(ranked, dense_path=dense2))


def test_column_resources_load_once_and_check_the_kb(kb, art, tmp_path):
    import threading

    res = ColumnResources(threading.Lock())
    assert res.types(art["types"]) is res.types(art["types"])
    from lince.artefacts.patches import team_flags

    assert team_flags(art["team"]) is team_flags(art["team"])
    past = len(art["flags"])
    assert res.team_at(art["team"], np.array([0, past, past + 5])).tolist() == [
        art["flags"][0],
        0,
        0,
    ]
    assert res.type_profile(art["types"]) is res.type_profile(art["types"])
    assert res.graph_aux(art["graph"], kb) is res.graph_aux(art["graph"], kb)
    stale = tmp_path / "graph"
    stale.mkdir()
    (stale / "card.json").write_text(json.dumps({"kb_fingerprint": {"entities": -1}}))
    with pytest.raises(ValueError, match="another KB"):
        ColumnResources(threading.Lock()).graph_aux(str(stale), kb)


def test_second_pass_team_agreement(kb, art):
    d = Disambiguator(kb, Settings(team_path=art["team"]))
    pairs = [(0, MERKEL), (0, BERLIN_NH), (1, BERLIN), (1, BERLIN_NH)]
    cols = d.second_columns(pairs, 2, np.array([0.0, 5.0, 0.0, 5.0]))
    # both mentions' top-1 is the team-flagged Berlin NH: team candidates agree with the other one
    assert cols[:, SECOND_COLUMNS.index("team_agree")].tolist() == [0.0, 1.0, 0.0, 1.0]


def test_candidate_memos_are_bounded(kb):
    d = Disambiguator(kb, Settings(dense_path=None, partial_names_k=0))
    d._memo.update({("stale", i): [] for i in range(200_001)})
    d._candidates(Document.from_annotated("<entity>Berlin</entity>"))
    assert len(d._memo) < 10 and all(k[0] != "stale" for k in d._memo)


def test_dense_pool_cache_is_bounded(kb, art):
    d = Disambiguator(kb, Settings(dense_path=art["dense"], dense_k=2))
    d._pool_cache.update({("stale", i): np.zeros(0) for i in range(50_000)})
    d._candidates(Document.from_annotated("<entity>Berlin</entity>"))
    assert len(d._pool_cache) == 1


def test_mentions_without_word_tokens_have_no_antecedent():
    ms = [Mention(0, 2, "--"), Mention(3, 15, "Paris Hilton"), Mention(16, 21, "Paris")]
    assert Disambiguator.coref_antecedents(ms) == {2: 1}
    assert Disambiguator._groups(np.array([0, 0, 1, 2, 2])) == [(0, 2), (2, 3), (3, 5)]
