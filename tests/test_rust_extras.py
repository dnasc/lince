"""Parity of the Rust engine's pagerank, ppr, gnn and types groups with the Python columns (toy KB,
a tiny model2vec model written by the test, synthetic artefacts)."""

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

rc = pytest.importorskip("lince_core")

from lince.core.document import Document
from lince.engines.rust import _types_csr, annotate_args, make_engine
from lince.features.registry import CHEAP_COLUMNS, STAGE1_COLUMNS, feature_columns
from lince.kb.store import KnowledgeBase
from lince.ranking.disambiguate import Disambiguator, Settings
from tests.test_columns import BERLIN_NH, DIM, MERKEL, _dense_dir, _fit, _gnn_dir, _graph_dir
from tests.test_kb import BASE, nt
from tests.tolerances import D_TOL

ENC = "tiny-m2v"
TEXTS = [
    "<entity>Angela Merkel</entity> lives in <entity>Berlin</entity> since 2005, "
    "<entity>Merkel</entity> said.",
    "<entity>Barack Obama</entity> visits <entity>Angela Merkel</entity> in <entity>Berlin</entity>"
    " , the capital of <entity>Germany</entity> , not <entity>Japan</entity> .",
    "<entity>Berlin</entity> is a city .",
]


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
    yield kb, ranker(s, tmp / "ranker.cbm"), str(model_dir)
    dense._ENCODERS.pop(f"{ENC}@128", None)
    kb.close()


def ranker(s, path):
    """``s`` with a tiny ranker fitted on random rows over its feature columns, and its card."""
    feats = feature_columns(s)
    model = _fit(path, len(feats), 0)
    card = {"features": list(feats), "settings": dataclasses.asdict(s), "kge": True}
    card |= {"gnn": {"tower_sha256": "t"}, "dense_model": ENC}
    if s.prune_model_path:
        card["prune_model_sha256"] = hashlib.sha256(
            Path(s.prune_model_path).read_bytes()
        ).hexdigest()
    Path(model + ".json").write_text(json.dumps(card))
    return dataclasses.replace(s, model_path=model)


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


def compare(kb, s, eng, min_pairs=2):
    """Feature columns over TEXTS, asserting Rust == Python (pairs, winners, values within D_TOL)."""
    d = Disambiguator(kb, s)
    feats = feature_columns(s)
    mx = np.zeros(len(feats))
    xs = []
    for t in TEXTS:
        doc = Document.from_annotated(t)
        text, ments = annotate_args(doc)
        dbg = eng.annotate_debug(text, ments)
        per, seeds, priors = d._candidates(doc)
        kept, _ = d._prune(doc, per, seeds, priors)
        d._tl.graph = kb.graph
        pairs, x = d._features(doc, kept, priors, None, {})
        assert dbg["pairs2"] == pairs and len(pairs) >= min_pairs
        mx = np.maximum(mx, np.abs(x - dbg["x2"]).max(0))
        xs.append(x)
        assert [u for u, _ in eng.annotate_uris(text, ments)] == [r.uri for r in d.run(doc)[0]]
    bad = {f: v for f, v in zip(feats, mx, strict=True) if v > D_TOL.get(f, 1e-9)}
    assert not bad, bad
    return dict(zip(feats, np.concatenate(xs).T, strict=True))


def test_d_groups_match_python(setup):
    kb, s, model_dir = setup
    compare(kb, s, engine(kb, s, model_dir))  # gnn, types and graph_extra come from the card


def test_portable_matmul_matches_python(setup):
    """The `matrixmultiply` GEMM (used off macOS) gives the typer and tower columns too."""
    kb, s, model_dir = setup
    rc.set_opts(accelerate=False)
    try:
        compare(kb, s, engine(kb, s, model_dir))
    finally:
        rc.set_opts(accelerate=True)


def test_ppr_without_iterations_is_the_restart_mass(setup, tmp_path):
    kb, s, model_dir = setup
    s0 = ranker(dataclasses.replace(s, ppr_iters=0), tmp_path / "r0.cbm")
    cols = compare(kb, s0, engine(kb, s0, model_dir))
    assert np.isfinite(cols["ppr"]).all()


def test_rebuilt_engine_serves_refreshed_rows(setup):
    """A refresh patch (GNN rows, PageRank, type rows) reaches the rebuilt engine as it reaches Python."""
    from lince.artefacts import patches
    from lince.engines.rust import VersionedEngine

    kb, s, model_dir = setup
    ve = VersionedEngine(kb, lambda pinned: engine(pinned, s, model_dir))
    eng0 = ve.get()
    before = compare(kb, s, eng0)
    n = kb.graph.n
    ids = np.arange(n)
    z = np.random.default_rng(7).normal(size=(n, 4))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    patch = {
        "n": n,
        "rows": {s.gnn_path: patches.pack_rows(ids, z, np.ones(n, bool))},
        "pagerank": {s.graph_dir: {"ids": [int(MERKEL)], "values": [0.5]}},
        "types": {s.type_path: {"ids": [int(MERKEL), int(BERLIN_NH)], "rows": [[1], []]}},
    }
    try:
        patches.apply_patch(kb, patch)
        eng = ve.get()
        assert eng is not eng0
        after = compare(kb, s, eng)
        for col in ("gnn_coh", "log_pagerank", "type_n"):
            assert not np.array_equal(before[col], after[col]), col
        assert ve.get() is eng
    finally:
        patches.reset(kb)


@pytest.mark.parametrize("mmap", [False, True])
def test_a_held_snapshot_keeps_its_values_while_files_are_rewritten(
    setup, tmp_path, monkeypatch, mmap
):
    """A refresh persists rows into the artefact files before it publishes the record; an engine
    built from mapped files must not see them until it is rebuilt for that record (#248)."""
    import shutil

    from lince.artefacts import patches
    from lince.engines.rust import VersionedEngine
    from lince.index import dense

    kb, s, model_dir = setup
    monkeypatch.setattr(dense, "_MMAP_DEFAULT", mmap)
    kge = tmp_path / "kge"
    shutil.copytree(s.kge_path, kge)
    s = dataclasses.replace(s, kge_path=kge)
    ve = VersionedEngine(kb, lambda pinned: engine(pinned, s, model_dir))
    try:
        _, held = ve.snapshot()
        args = annotate_args(Document.from_annotated(TEXTS[1]))
        before = held.annotate_debug(*args)
        data = np.load(kge / "vectors.npy")
        patches.write_array(
            kge / "vectors.npy", np.arange(len(data)), np.zeros_like(data), len(data)
        )
        after = held.annotate_debug(*args)
        assert after["pairs2"] == before["pairs2"]
        assert np.array_equal(np.asarray(after["x2"]), np.asarray(before["x2"]))
    finally:
        patches.reset(kb)


def stage1_settings(s, tmp_path, prune_k):
    """``s`` with a tiny stage-1 model over the cheap columns (and its card) and the stage1 group."""
    prune = _fit(tmp_path / "prune.cbm", len(CHEAP_COLUMNS), 1)
    ps = dataclasses.replace(s, prune_k=prune_k, model_path=None, gnn_path=None)
    card = {"features": list(CHEAP_COLUMNS), "settings": dataclasses.asdict(ps), "kge": True}
    Path(prune + ".json").write_text(json.dumps(card | {"dense_model": ENC}))
    s1 = dataclasses.replace(s, prune_k=prune_k, prune_model_path=prune, stage1_score=True)
    return ranker(s1, tmp_path / "ranker_s1.cbm")


# prune_k 1 cuts every mention with two candidates; 50 cuts none, so stage 1 runs for the
# columns only (the Rust engine skips it then without the group)
@pytest.mark.parametrize("prune_k", [1, 50])
def test_stage1_group_matches_python(setup, tmp_path, prune_k):
    kb, s, model_dir = setup
    s1 = stage1_settings(s, tmp_path, prune_k)
    assert feature_columns(s1)[-2:] == STAGE1_COLUMNS
    eng = engine(kb, s1, model_dir, prune_model_path=s1.prune_model_path)
    cols = compare(kb, s1, eng, min_pairs=1)
    assert np.ptp(cols["stage1_score"]) > 0
    doc = Document.from_annotated("<entity>Qzxv Wplk</entity> said nothing .")  # no candidates
    assert eng.annotate_uris(*annotate_args(doc)) == [(None, 0.0)]
    assert [r.uri for r in Disambiguator(kb, s1).run(doc)[0]] == [None]
    assert (cols["stage1_gap"] == 0).any() and (cols["stage1_gap"] > 0).any() == (prune_k > 1)


def test_stage1_runs_only_when_needed(setup, tmp_path):
    """Without the group, stage 1 is skipped when no mention has more than prune_k candidates (the
    engine's prune row counter stays 0); a cut or the group makes it run."""
    kb, s, model_dir = setup
    rows = {}
    for name, k, group in (("off_uncut", 50, False), ("off_cut", 1, False), ("on_uncut", 50, True)):
        (tmp_path / name).mkdir()
        s1 = stage1_settings(s, tmp_path / name, k)
        if not group:
            s1 = ranker(dataclasses.replace(s1, stage1_score=False), tmp_path / name / "r.cbm")
        eng = engine(kb, s1, model_dir, prune_model_path=s1.prune_model_path)
        rc.counters(reset=True)
        for t in TEXTS:
            eng.annotate(*annotate_args(Document.from_annotated(t)))
        rows[name] = rc.counters(reset=True)["prune_rows_total"]
    assert rows["off_uncut"] == 0 < rows["off_cut"]
    assert rows["on_uncut"] > 0


def test_stage1_group_needs_the_prune_model(setup, tmp_path):
    kb, s, model_dir = setup
    s1 = stage1_settings(s, tmp_path, 10)
    with pytest.raises(ValueError, match="stage1_score"):
        engine(kb, s1, model_dir)


def test_refusals(setup, tmp_path):
    kb, s, model_dir = setup
    with pytest.raises(ValueError, match="mw"):
        engine(kb, s, model_dir, graph_extra=("pr", "mw"))
    with pytest.raises(ValueError, match="graph_dir"):
        engine(kb, s, model_dir, graph_extra=("pr",), graph_dir="")
    with pytest.raises(ValueError, match="gnn artefact .* is missing"):
        engine(kb, s, model_dir, gnn_path=str(tmp_path / "nowhere"))
    with pytest.raises(ValueError, match="mention_model_dir"):
        make_engine(
            kb,
            kge_path=s.kge_path,
            model_path=s.model_path,
            max_out_degree=200,
            mention_encoder=ENC,
        )


def test_encoder_checks(setup, tmp_path):
    import shutil

    kb, s, model_dir = setup
    # no dense stage, or another mention model directory: the model must be named
    with pytest.raises(ValueError, match="needs the mention model's name"):
        make_engine(kb, kge_path=s.kge_path, model_path=s.model_path, max_out_degree=200)
    with pytest.raises(ValueError, match="needs the mention model's name"):
        engine(kb, s, model_dir, mention_model_dir=str(tmp_path))
    with pytest.raises(ValueError, match=f"encodes mentions with {ENC}, the engine's model is x"):
        engine(kb, s, model_dir, mention_encoder="x")
    other = tmp_path / "other_dense"
    _dense_dir(other, np.zeros((kb.graph.n + 1, DIM)), np.ones(kb.graph.n + 1, bool), {})
    (other / "card.json").write_text(json.dumps({"model": "another-model"}))
    with pytest.raises(ValueError, match="the engine's model is another-model"):
        engine(kb, dataclasses.replace(s, dense_path=str(other)), model_dir)
    # cards without an encoder resolve as Python does: GNN falls back to potion, the typer fails
    gnn = Path(shutil.copytree(s.gnn_path, tmp_path / "gnn"))
    (gnn / "card.json").write_text(json.dumps({"tower_sha256": "t"}))
    with pytest.raises(ValueError, match="potion-base-8M, the engine's model is"):
        engine(kb, s, model_dir, gnn_path=str(gnn))
    types = Path(shutil.copytree(s.type_path, tmp_path / "types"))
    (types / "typer" / "card.json").write_text("{}")
    with pytest.raises(ValueError, match="names no encoder"):
        engine(kb, s, model_dir, type_path=str(types))


def test_artefact_ids_out_of_range_are_refused(setup, tmp_path, monkeypatch):
    import shutil

    from lince.engines import rust

    kb, s, model_dir = setup
    graph = Path(shutil.copytree(s.graph_dir, tmp_path / "graph"))
    rev = np.load(graph / "rev_indices.npy")
    rev[0] = -1
    np.save(graph / "rev_indices.npy", rev)
    with pytest.raises(ValueError, match="reverse CSR"):
        engine(kb, s, model_dir, graph_dir=str(graph))
    # ids past the typer's 3 types: Python refuses them (test below), the engine does on its own
    ptr = np.array([0, 1], np.int64)
    for bad in (7, 1000):
        monkeypatch.setattr(rust, "_types_csr", lambda *_, b=bad: (ptr, np.array([b], np.int16)))
        with pytest.raises(ValueError, match=f"type id {bad} is outside the typer's 3 types"):
            engine(kb, s, model_dir)
    bad_ptr = np.array([0, 2, 1], np.int64)
    monkeypatch.setattr(rust, "_types_csr", lambda *_: (bad_ptr, np.array([0], np.int16)))
    with pytest.raises(ValueError, match="type CSR"):
        engine(kb, s, model_dir)


def _naive(ti, n):
    rows = [list(ti.types(e)) for e in range(n)]
    return np.cumsum([0] + [len(r) for r in rows]).tolist(), [c for r in rows for c in r]


def test_types_csr_splices_refreshed_rows():
    from lince.artefacts.types import TypeIndex

    base = [[2], [], [0, 1], [1], [2, 0]]
    indptr = np.cumsum([0] + [len(r) for r in base])
    ti = TypeIndex(["a", "b", "c"], indptr, np.array([c for r in base for c in r], np.int16))
    p0, i0 = _types_csr(ti, 3)
    assert p0.tolist() == indptr.tolist() and i0.dtype == np.int16
    assert _types_csr(ti, 3)[0] is p0  # folded once per overrides dict
    ti.patch([0, 2, 4, 6], [[1, 2], [], [1], [0]])  # start, middle, end, an appended entity
    ptr, ind = _types_csr(ti, 3)
    assert (ptr.tolist(), ind.tolist()) == _naive(ti, 7)
    ti.patch([3], [[7]])
    with pytest.raises(ValueError, match="patched type row 3"):
        _types_csr(ti, 3)
    ti.patch([3], [[1000]])
    with pytest.raises(ValueError, match="patched type row 3"):
        _types_csr(ti, 3)
    with pytest.raises(ValueError, match="int16"):
        _types_csr(ti, 40_000)


def test_annotate_falls_back_only_for_what_the_engine_lacks(setup):
    from types import SimpleNamespace
    from typing import Any, cast

    from lince.engines.annotate import make_rust_engine, rust_blockers

    kb, s, _ = setup
    assert rust_blockers(s) == []
    why = rust_blockers(dataclasses.replace(s, graph_extra=("pr", "mw", "tc")))
    assert why == ["graph_extra ['mw', 'tc'] (the engine computes pr and ppr only)"]
    proj = cast(Any, SimpleNamespace(config=SimpleNamespace(encoder=SimpleNamespace(model=ENC))))
    with pytest.raises(ValueError, match="mention_model_dir"):
        make_rust_engine(proj, kb, dataclasses.replace(s, dense_path=None), None)


def _debug(eng):
    out = [eng.annotate_debug(*annotate_args(Document.from_annotated(t))) for t in TEXTS]
    return [{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in d.items()} for d in out]


def _stage_seconds(eng):
    rc.profile_enable(True)
    rc.profile_take()
    try:
        _debug(eng)
    finally:
        rc.profile_enable(False)
    return rc.profile_take()


# "-graph" also drops the gnn_coh, pagerank and ppr extras, which the engine skipped before
@pytest.mark.parametrize(
    ("drop", "idle_stages"),
    [
        (("-graph",), ("s2_coherence", "s2_kge")),
        (("-team",), ()),
        (("-doc_context",), ("dense_encode_doc",)),
    ],
)
def test_ablated_card_skips_its_groups(setup, tmp_path, drop, idle_stages):
    """A group the card omits is not computed, and the prediction is the reference's: Python on the
    same settings, and the engine with the skip switched off."""
    kb, s, model_dir = setup
    team = tmp_path / "team"
    team.mkdir()
    np.save(team / "flags.npy", (np.arange(kb.graph.n) % 2).astype(np.uint8))
    full = dataclasses.replace(s, team_path=str(team), doc_context=True)
    cut = ranker(dataclasses.replace(full, drop_features=drop), tmp_path / "cut.cbm")
    dropped = set(feature_columns(full)) - set(feature_columns(cut))
    assert dropped and not dropped & set(
        json.loads(Path(cut.model_path + ".json").read_text())["features"]
    )
    eng = engine(kb, cut, model_dir)
    compare(kb, cut, eng)
    skipped = _debug(eng)
    busy = _stage_seconds(eng)
    rc.set_opts(skip_groups=False)
    try:
        assert _debug(eng) == skipped
        idle = _stage_seconds(eng)
    finally:
        rc.set_opts(skip_groups=True)
    for stage in idle_stages:
        assert busy[stage] == 0 < idle[stage], stage


def test_engine_refuses_a_registry_that_moved_a_column(setup, monkeypatch):
    from lince.features import registry

    kb, s, model_dir = setup
    kge = registry.LEAVES["kge"]
    moved = dataclasses.replace(kge, columns=kge.columns[:2])
    monkeypatch.setitem(registry.LEAVES, "kge", moved)
    with pytest.raises(ValueError, match="feature registry group 'kge'"):
        engine(kb, s, model_dir)


def test_engine_refuses_a_card_without_the_registry(setup, monkeypatch):
    kb, s, model_dir = setup
    real = rc.Engine

    def without_registry(arrays, **kw):
        kw.pop("feature_groups")
        return real(arrays, **kw)

    monkeypatch.setattr(rc, "Engine", without_registry)
    with pytest.raises(ValueError, match="ranker_features needs feature_groups"):
        engine(kb, s, model_dir)
