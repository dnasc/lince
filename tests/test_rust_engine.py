"""Parity of lince_core.Engine.candidates with Disambiguator._candidates (ranker settings)."""

import dataclasses
import errno
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

rc = pytest.importorskip("lince_core")
if not hasattr(rc, "Engine"):
    pytest.skip("lince_core built without the engine module", allow_module_level=True)

from lince.core.document import Document, Mention
from lince.engines import rust as rust_glue
from lince.engines.rust import make_engine, model_json
from lince.kb.store import LABEL
from lince.ranking.disambiguate import Disambiguator, Settings
from tests import marks
from tests.kb_lock import refuse
from tests.test_memindex import WORDS, make_kb
from tests.tolerances import D_TOL, FLOAT_TOL

SETTINGS = Settings(
    algorithm="ranker",
    prior_k=30,
    max_out_degree=200,
    fuzzy_kind=LABEL,
    common_entities=True,
    heuristic_expansion=True,
    threshold_trigram=0.87,
    search_limit=100,
    partial_names_k=0,
    dense_path=None,
)


def py_meta(d):
    flags = {}
    for k, m in d._tl.meta.items():
        flags[k] = (
            m.get("exact", 0)
            | 2 * m.get("fuzzy", 0)
            | 4 * m.get("prior", 0)
            | 8 * m.get("partial", 0)
            | 16 * m.get("dense", 0),
            m.get("sim", -1.0),
        )
    return flags


def check(eng, d, doc):
    per, seeds, priors = d._candidates(doc)
    rper, rseeds, rpriors, rmeta, rq = eng.candidates(
        doc.text, [(m.start, m.end) for m in doc.mentions], [m.tag for m in doc.mentions]
    )
    assert rper == per
    assert rseeds == seeds
    assert rpriors == priors
    assert {(i, e): (f, s) for i, e, f, s in rmeta} == py_meta(d)
    assert [(i, e) for i, e, _, _ in rmeta] == [(i, e) for i, c in enumerate(per) for e in c]
    if rq is not None:
        assert rq.shape == (len(doc.mentions), 256) and rq.dtype == np.float32
        assert np.abs(rq - d._qvec).max() <= 1e-6
    return per


def doc_from(text, spans):
    return Document("d", text, [Mention(s, e, text[s:e]) for s, e in spans])


def test_synthetic_edge_cases(tmp_path):
    import duckdb

    kb, _, rng = make_kb(tmp_path)
    rows = [
        (
            rng.choice(["Paris", "New York", "Saint Louis", "Lake", "berlin"]),
            f"E{rng.randrange(300)}",
            rng.random(),
        )
        for _ in range(400)
    ]
    rows.append(("Paris", "NotInKB", 0.9))
    pq = tmp_path / "pem.parquet"
    duckdb.sql(
        "SELECT * FROM (VALUES "
        + ",".join(f"('{m}','{q}',{p})" for m, q, p in rows)
        + ") t(mention, qid, p)"
    ).write_parquet(str(pq))
    kb.load_pem(pq)
    kb.load_index(cache=None)
    d = Disambiguator(kb, SETTINGS)
    texts = [
        "Berlin and New York met Saint Louis in Lake City, Paris rivers",
        "berlin's Rivers; New Yorks; BERLIN CITY; Lake Cty; Ünïcode Bérlin ★ New York City",
        "New York City near New York and York near Nowhere ??? s 's",
        "",
    ]
    for text in texts:
        words, pos = [], 0
        for w in text.split(" "):
            words.append((pos, pos + len(w)))
            pos += len(w) + 1
        spans = [x for x in words if x[1] > x[0]]
        spans += [(0, 0), (0, len(text)), (3, 1)] if text else [(0, 0)]
        doc = doc_from(text, [(s, min(e, len(text))) for s, e in spans if s <= len(text)])
        for (
            m
        ) in doc.mentions:  # Python slices clamp; the engine must agree with the Mention surface
            assert m.surface == text[m.start : m.end]
        eng = make_engine(kb, prior_k=30)
        check(eng, d, doc)
    assert np.all(kb.in_degree() >= 0)
    assert WORDS


@pytest.fixture(autouse=True)
def _real_data(request):
    if "real_kb" in request.fixturenames:
        request.getfixturevalue("main_data")


def test_aida_testb_parity(real_kb):
    from lince.corpus.aida import read_aida

    try:
        docs = read_aida("testb")
    except (OSError, ValueError) as e:  # corpus not available
        refuse(f"AIDA testb unavailable: {e}")
    d = Disambiguator(real_kb, SETTINGS)
    eng = make_engine(real_kb, prior_k=30)
    n = 0
    for doc in docs:
        assert all(m.surface == doc.text[m.start : m.end] for m in doc.mentions)
        check(eng, d, doc)
        n += len(doc.mentions)
    assert n > 1000


DENSE = Settings(
    algorithm="ranker",
    prior_k=30,
    max_out_degree=200,
    fuzzy_kind=LABEL,
    common_entities=True,
    dense_path="data/kb/dense/potion-base-8M",
    dense_k=10,
    dense_pool=5000,
    dense_pop=0.05,
    dense_gate=0.9,
    context_chars=150,
)
MODEL_DIR = Path("data/raw/models/potion-base-8M")


def test_aida_testb_dense_parity(real_kb):
    from lince.corpus.aida import read_aida

    if not (MODEL_DIR / "model.safetensors").exists() or not Path(DENSE.dense_path).exists():
        refuse("dense index or local model2vec model missing")
    try:
        docs = read_aida("testb")
    except (OSError, ValueError) as e:
        refuse(f"AIDA testb unavailable: {e}")
    d = Disambiguator(real_kb, DENSE)
    eng = make_engine(
        real_kb,
        dense_path=DENSE.dense_path,
        model_dir=str(MODEL_DIR),
        prior_k=30,
        dense_k=10,
        dense_pool=5000,
        dense_pop=0.05,
        dense_gate=0.9,
        context_chars=150,
    )
    n_dense = 0
    for doc in docs:
        per = check(eng, d, doc)
        n_dense += sum(1 for k in d._tl.meta.values() if k.get("dense"))
        assert len(per) == len(doc.mentions)
    assert n_dense > 1000


# ----- phase 3: annotate (features, pruning, ranking) -----------------------------------------
RANKER = "data/kb/ranker_p10_fast.cbm"
PRUNE = "data/kb/prune_potion.cbm"
KGE = "data/kb/kge/fastrp64"


TEAM = "data/kb/team"
CONFIGS = {  # name -> (ranker, team_path, doc_context)
    "base": (RANKER, None, False),
    "team_yeti": ("data/kb/ranker_team_yeti.cbm", TEAM, False),
    "teamdoc_yeti": ("data/kb/ranker_teamdoc_yeti.cbm", TEAM, True),
}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_aida_testb_annotate_parity(real_kb, name):
    import dataclasses

    from lince.corpus.aida import read_aida
    from lince.engines.rust import annotate_args

    ranker, team, doc_ctx = CONFIGS[name]
    needed = [
        MODEL_DIR / "model.safetensors",
        Path(DENSE.dense_path),
        Path(ranker),
        Path(ranker + ".json"),
        Path(PRUNE),
        Path(PRUNE + ".json"),
        Path(KGE),
    ] + ([Path(TEAM) / "flags.npy"] if team else [])
    if not all(p.exists() for p in needed):
        refuse("ranker, prune model, KGE, team flags, dense index or model2vec model missing")
    try:
        docs = read_aida("testb")
    except (OSError, ValueError) as e:
        refuse(f"AIDA testb unavailable: {e}")
    s = dataclasses.replace(
        DENSE,
        model_path=ranker,
        prune_model_path=PRUNE,
        prune_k=10,
        kge_path=KGE,
        graph_mode="fast",
        team_path=team,
        doc_context=doc_ctx,
    )
    d = Disambiguator(real_kb, s)
    # team_path / doc_context come from the ranker card
    eng = make_engine(
        real_kb,
        dense_path=s.dense_path,
        model_dir=str(MODEL_DIR),
        kge_path=KGE,
        model_path=ranker,
        prune_model_path=PRUNE,
        prior_k=30,
        dense_k=10,
        dense_pool=5000,
        dense_pop=0.05,
        dense_gate=0.9,
        context_chars=150,
        prune_k=10,
        max_out_degree=200,
    )
    g = real_kb.graph
    feats = d.feature_names()
    assert tuple(json.loads(Path(ranker + ".json").read_text())["features"]) == feats
    mx1 = np.zeros(len(d.CHEAP_FEATURES))
    mx2 = np.zeros(len(feats))
    n = 0
    for doc in docs:
        text, ments = annotate_args(doc)
        dbg = eng.annotate_debug(text, ments)
        per, seeds, priors = d._candidates(doc)
        if any(len(c) > s.prune_k for c in per):
            pairs1, x1 = d.cheap_features(doc, per, priors)
            assert dbg["pairs1"] == pairs1
            mx1 = np.maximum(mx1, np.abs(x1 - dbg["x1"]).max(0))
        kept, _ = d._prune(doc, per, seeds, priors)
        assert dbg["kept"] == kept
        d._tl.graph = g
        pairs2, x2 = d._features(doc, kept, priors, None, {})
        assert dbg["pairs2"] == pairs2
        if pairs2:
            mx2 = np.maximum(mx2, np.abs(x2 - dbg["x2"]).max(0))
        res, _ = d.run(doc)
        out = eng.annotate_uris(text, ments)
        assert [u for u, _ in out] == [r.uri for r in res]
        ids = eng.annotate(text, ments)
        assert [None if e < 0 else eng.uri(e) for e, _ in ids] == [u for u, _ in out]
        assert [s_ for _, s_ in ids] == [s_ for _, s_ in out]
        n += len(res)
    for f, v in zip(d.CHEAP_FEATURES, mx1):
        assert v <= FLOAT_TOL.get(f, 1e-9), (f, v)
    for f, v in zip(feats, mx2):
        assert v <= FLOAT_TOL.get(f, 1e-9), (f, v)
    assert n > 5000


COMBO_D = "data/kb/ranker_combo_D_s0.cbm"


# the portable matrixmultiply GEMM everywhere; Accelerate's on macOS as well
ACCELERATE = [False, True] if sys.platform == "darwin" else [False]


@pytest.mark.parametrize("accelerate", ACCELERATE)
def test_aida_testb_combo_d_parity(real_kb, accelerate):
    """Config D (team, types, gnn, pagerank, ppr) runs fully in Rust and predicts as Python."""
    rc.set_opts(accelerate=accelerate)
    try:
        combo_d_parity(real_kb)
    finally:
        rc.set_opts(accelerate=True)


def combo_d_parity(
    real_kb, model: str = COMBO_D, nonzero: dict | None = None
) -> tuple[dict, dict, int]:
    """Rust == Python on AIDA testb for ``model`` (settings from its card): max |diff| and rows off
    by more than 1e-9 per column, and the number of rows. ``nonzero`` gets the rows per column
    where Python's value is not 0."""
    import dataclasses

    from lince.corpus.aida import read_aida
    from lince.engines.rust import annotate_args

    card = json.loads(Path(model + ".json").read_text()) if Path(model).exists() else {}
    cs = card.get("settings", {})
    paths = ["gnn_path", "type_path", "team_path", "graph_dir", "dense_path", "kge_path"]
    if not card or not all(Path(cs[k]).exists() for k in paths) or not MODEL_DIR.exists():
        refuse("config D model or artefacts missing")
    try:
        docs = read_aida("testb")
    except (OSError, ValueError) as e:
        refuse(f"AIDA testb unavailable: {e}")
    fields = {f.name for f in dataclasses.fields(Settings)}
    kw: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in cs.items()}
    s = Settings(**{k: v for k, v in kw.items() if k in fields})
    s = dataclasses.replace(s, algorithm="ranker", model_path=model, graph_mode="fast")
    d = Disambiguator(real_kb, s)
    eng = make_engine(
        real_kb,
        dense_path=s.dense_path,
        model_dir=str(MODEL_DIR),
        kge_path=s.kge_path,
        model_path=model,
        prune_model_path=s.prune_model_path,
        prior_k=s.prior_k,
        dense_k=s.dense_k,
        dense_pool=s.dense_pool,
        dense_pop=s.dense_pop,
        dense_gate=s.dense_gate,
        context_chars=s.context_chars,
        prune_k=s.prune_k,
        max_out_degree=s.max_out_degree,
        heuristic_expansion=s.heuristic_expansion,
        coref=s.coref,
        coref_k=s.coref_k,
        coref_links=s.coref_links,
        coref_threshold=s.coref_threshold,
        coref_model_path=s.coref_model_path,
    )
    feats = d.feature_names()
    mx = np.zeros(len(feats))
    off = np.zeros(len(feats), dtype=int)
    nz = np.zeros(len(feats), dtype=int)
    n = rows = 0
    for doc in docs:
        text, ments = annotate_args(doc)
        dbg = eng.annotate_debug(text, ments)
        per, seeds, priors = d._candidates(doc)
        kept, _ = d._prune(doc, per, seeds, priors)
        assert dbg["kept"] == kept
        d._tl.graph = real_kb.graph
        pairs, x = d._features(doc, kept, priors, None, {})
        assert dbg["pairs2"] == pairs
        if pairs:
            diff = np.abs(x - dbg["x2"])
            mx = np.maximum(mx, diff.max(0))
            off += (diff > 1e-9).sum(0)
            nz += (x != 0).sum(0)
            rows += len(pairs)
        res, _ = d.run(doc)
        assert [u for u, _ in eng.annotate_uris(text, ments)] == [r.uri for r in res]
        n += len(res)
    bad = {f: v for f, v in zip(feats, mx, strict=True) if v > D_TOL.get(f, 1e-9)}
    assert not bad, bad
    assert n > 5000
    if nonzero is not None:
        nonzero.update(zip(feats, nz.tolist(), strict=True))
    return dict(zip(feats, mx, strict=True)), dict(zip(feats, off.tolist(), strict=True)), rows


@pytest.mark.parametrize("prune_k", [10, 30])
def test_aida_testb_stage1_parity(real_kb, tmp_path, prune_k):
    """Config D plus the stage1 group: a ranker that leans on the stage-1 score, fitted on random rows
    (the columns are what is compared; the winners follow them). At 30 most mentions are not cut."""
    from catboost import CatBoost

    from lince.features.registry import STAGE1_COLUMNS

    if not Path(COMBO_D + ".json").exists():
        refuse("config D model missing")
    card = json.loads(Path(COMBO_D + ".json").read_text())
    feats = [*card["features"], *STAGE1_COLUMNS]
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, len(feats))) * 3
    cb = CatBoost({"iterations": 20, "depth": 3, "verbose": False, "allow_writing_files": False})
    cb.fit(x, x[:, -2] - 0.3 * x[:, -1] + 0.2 * x[:, 0] + rng.normal(size=400) * 0.1)
    model = str(tmp_path / "d_stage1.cbm")
    cb.save_model(model)
    settings = card["settings"] | {"stage1_score": True, "prune_k": prune_k}
    Path(model + ".json").write_text(json.dumps(card | {"features": feats, "settings": settings}))
    _, off, rows = combo_d_parity(real_kb, model)
    assert rows > 30_000 and max(off[c] for c in STAGE1_COLUMNS) <= 10  # a border flip, not a bug


def _pair_model(real_kb, docs, path: Path) -> str:
    """A pair model fitted on ``docs`` (parity needs its scores, not its accuracy)."""
    from catboost import CatBoostClassifier

    from lince.index.coref import pair_features

    x, y = [], []
    for doc in docs:
        top = [r[0][0] if r else -1 for r in real_kb.prior([m.surface for m in doc.mentions], 1)]
        pairs, f = pair_features(doc.mentions, top)
        x += f
        y += [
            int(bool(doc.mentions[i].gold) and doc.mentions[i].gold == doc.mentions[j].gold)
            for i, j in pairs
        ]
    cb = CatBoostClassifier(iterations=60, depth=4, random_seed=0, verbose=False, thread_count=4)
    cb.fit(x, y)
    cb.save_model(str(path))
    return str(path)


@pytest.mark.parametrize("links", ["subset", "tokens", "model"])
def test_aida_testb_coref_parity(real_kb, tmp_path, links):
    """Config D with coreference instead of the AGDISTIS rewrite: borrowed candidates, the coref
    columns and (``model``) the pair model's links and ``coref_p`` match Python. The ranker is
    fitted on random rows that lean on the coref columns; the prune model gets a card for these
    settings (its columns do not change)."""
    from catboost import CatBoost

    from lince.corpus.aida import read_aida
    from lince.features.registry import COREF_COLUMNS, COREF_MODEL_COLUMNS, feature_columns

    if not Path(COMBO_D + ".json").exists() or not Path(PRUNE).exists():
        refuse("config D model missing")
    card = json.loads(Path(COMBO_D + ".json").read_text())
    extra = [*COREF_COLUMNS, *(COREF_MODEL_COLUMNS if links == "model" else ())]
    settings = card["settings"] | {
        "heuristic_expansion": False,
        "coref": True,
        "coref_links": links,
        "prune_model_path": str(tmp_path / "prune.cbm"),
    }
    if links == "model":
        pair = _pair_model(real_kb, read_aida("testb")[:40], tmp_path / "pair.cbm")
        settings |= {"coref_model_path": pair, "coref_threshold": 0.45}
    fields = {f.name for f in dataclasses.fields(Settings)}
    kw: dict[str, Any] = {
        k: tuple(v) if isinstance(v, list) else v for k, v in settings.items() if k in fields
    }
    s = Settings(**kw)
    feats = list(feature_columns(s))
    assert set(feats) == {*card["features"], *extra}
    prune_card = json.loads(Path(PRUNE + ".json").read_text())
    (tmp_path / "prune.cbm").write_bytes(Path(PRUNE).read_bytes())
    (tmp_path / "prune.cbm.json").write_text(json.dumps(prune_card | {"settings": settings}))
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, len(feats))) * 3
    cb = CatBoost({"iterations": 20, "depth": 3, "verbose": False, "allow_writing_files": False})
    lean = [feats.index(c) for c in extra]
    cb.fit(x, x[:, lean].sum(1) + 0.2 * x[:, 0])
    model = str(tmp_path / "d_coref.cbm")
    cb.save_model(model)
    Path(model + ".json").write_text(json.dumps(card | {"features": feats, "settings": settings}))
    nz: dict = {}
    mx, off, rows = combo_d_parity(real_kb, model, nz)
    assert rows > 30_000 and max(off[c] for c in extra) == 0, (mx, off)
    assert nz["coref_has"] > 0 and (links != "model" or nz["coref_p"] > 0), nz


def test_engine_refuses_unknown_features(real_kb, tmp_path):
    if not all(Path(p).exists() for p in (RANKER, PRUNE, KGE, MODEL_DIR / "model.safetensors")):
        refuse("model files missing")
    card = json.loads(Path(RANKER + ".json").read_text())
    card["features"][0] = "no_such_feature"
    model = tmp_path / "m.cbm"
    model.write_bytes(Path(RANKER).read_bytes())
    Path(str(model) + ".json").write_text(json.dumps(card))
    with pytest.raises(ValueError, match="no_such_feature"):
        make_engine(
            real_kb,
            dense_path=DENSE.dense_path,
            model_dir=str(MODEL_DIR),
            kge_path=KGE,
            model_path=str(model),
            prune_model_path=PRUNE,
            prune_k=10,
            max_out_degree=200,
        )
    # team features without team flags are refused too
    card = json.loads(Path("data/kb/ranker_team_yeti.cbm.json").read_text())
    card["settings"]["team_path"] = None
    model.write_bytes(Path("data/kb/ranker_team_yeti.cbm").read_bytes())
    Path(str(model) + ".json").write_text(json.dumps(card))
    with pytest.raises(ValueError, match="cand_is_team"):
        make_engine(
            real_kb,
            dense_path=DENSE.dense_path,
            model_dir=str(MODEL_DIR),
            kge_path=KGE,
            model_path=str(model),
            prune_model_path=PRUNE,
            prune_k=10,
            max_out_degree=200,
        )


# ----- performance paths: same outputs as the plain paths ---------------------------------------
@pytest.mark.parametrize("stale", [False, True])
def test_model_export_for_read_only_weights(tmp_path, monkeypatch, stale):
    src = tmp_path / "ranker.cbm"
    src.write_bytes(Path("tests/fixtures/prune_toy.cbm").read_bytes())
    sidecar = src.with_suffix(".model.json")
    if stale:
        sidecar.write_text("stale")
        os.utime(sidecar, (0, 0))

    def read_only(**_):
        raise OSError(errno.EROFS, "read-only mount")

    monkeypatch.setattr("lince.engines.rust.mkstemp", read_only)
    monkeypatch.setattr("lince.engines.rust._PRIVATE_EXPORTS", {})
    loads = []
    real = rust_glue.load_catboost
    monkeypatch.setattr(rust_glue, "load_catboost", lambda p: loads.append(p) or real(p))
    with model_json(str(src)) as path:
        assert Path(path).parent != src.parent
        assert rc.Gbdt.from_json(path).n_features_ > 0
    # every engine rebuild (refresh) asks again: the export is made once per model version
    with model_json(str(src)) as again:
        assert again == path and Path(path).exists()
    assert len(loads) == 1
    os.utime(src, ns=(src.stat().st_atime_ns, src.stat().st_mtime_ns + 1))
    with model_json(str(src)) as newer:
        assert newer != path and len(loads) == 2
    if stale:
        assert sidecar.read_text() == "stale"
    else:
        assert not sidecar.exists()


def test_gbdt_block_matches_rows(main_data):
    p = Path("data/kb/prune_potion.model.json")
    if not p.exists():
        refuse("prune model json missing")
    g = rc.Gbdt.from_json(str(p))
    rng = np.random.default_rng(0)
    nf = g.n_features_
    x = rng.normal(size=(1000, nf)) * rng.choice([0.01, 1.0, 50.0], size=nf)
    x[:, :3] = rng.integers(0, 3, size=(1000, 3))
    x[rng.random(x.shape) < 0.05] = np.nan
    assert np.array_equal(g.predict_raw(x), g.predict_raw_block(x))


def test_f16_conversion_exact():
    assert rc.h2f_selftest() == 0


def test_fast_paths_identical(real_kb):
    from lince.corpus.aida import read_aida
    from lince.engines.rust import annotate_args

    ranker = "data/kb/ranker_team_yeti.cbm"
    needed = [
        MODEL_DIR / "model.safetensors",
        Path(DENSE.dense_path),
        Path(ranker),
        Path(ranker + ".json"),
        Path(PRUNE),
        Path(PRUNE + ".json"),
        Path(KGE),
        Path(TEAM) / "flags.npy",
    ]
    if not all(p.exists() for p in needed):
        refuse("models or indexes missing")
    try:
        docs = read_aida("testb")[:80]
    except (OSError, ValueError) as e:
        refuse(f"AIDA testb unavailable: {e}")
    eng = make_engine(
        real_kb,
        dense_path=DENSE.dense_path,
        model_dir=str(MODEL_DIR),
        kge_path=KGE,
        model_path=ranker,
        prune_model_path=PRUNE,
        prior_k=30,
        dense_k=10,
        dense_pool=5000,
        dense_pop=0.05,
        dense_gate=0.9,
        context_chars=150,
        prune_k=10,
        max_out_degree=200,
    )
    work = [annotate_args(d) for d in docs]
    plain = {
        "prefix_encode": False,
        "block_gbdt": False,
        "prune_skip": False,
        "prune_early_exit": False,
        "cache": False,
    }
    fast = {
        "prefix_encode": True,
        "block_gbdt": True,
        "prune_skip": True,
        "prune_early_exit": True,
        "cache": True,
    }
    try:
        rc.set_opts(**plain)
        ref = [eng.annotate(*w) for w in work]
        qref = [
            eng.candidates(d.text, [(m.start, m.end) for m in d.mentions])[4]
            for d in docs
            if d.mentions
        ]
        rc.set_opts(**fast)
        eng.clear_cache()
        first = [eng.annotate(*w) for w in work]
        again = [eng.annotate(*w) for w in work]  # served from the cache
        batch = eng.annotate_batch(work, 4)
        qfast = [
            eng.candidates(d.text, [(m.start, m.end) for m in d.mentions])[4]
            for d in docs
            if d.mentions
        ]
        stats = eng.cache_stats()
    finally:
        rc.set_opts(
            prefix_encode=True, block_gbdt=True, prune_skip=True, prune_early_exit=False, cache=True
        )
    for got in (first, again, batch):
        assert [[e for e, _ in r] for r in got] == [[e for e, _ in r] for r in ref]
        assert max(abs(a - b) for r, q in zip(ref, got) for (_, a), (_, b) in zip(r, q)) <= 1e-6
    assert again == first and batch == first
    assert stats["phase"]["hits"] > 0 and stats["prior"]["hits"] > 0
    for a, b in zip(qref, qfast, strict=True):
        assert a is not None and b is not None
        assert np.abs(a - b).max() <= 1e-6


def test_candidates_match_python_through_deltas(tmp_path):
    from lince.engines.rust import VersionedEngine
    from tests.test_kb import ALT as ALT_P
    from tests.test_kb import LABEL as LABEL_P
    from tests.test_kb import O, R, nt

    kb, triples, rng = make_kb(tmp_path)
    kb.load_index(cache=None)
    ve = VersionedEngine(kb, lambda pinned: make_engine(pinned, prior_k=30))
    texts = [
        "Berlin and New York met Saint Louis in Lake City, Paris rivers",
        "Zeta Berlin Hampshire; New Yorks; Nova City River; Saint Zeta; berlin's",
        "Louis and Lake near Paris City and Zeta Zeta River",
    ]
    docs = []
    for text in texts:
        words, pos = [], 0
        for w in text.replace(",", "").replace(";", "").split(" "):
            at = text.index(w, pos)
            words.append((at, at + len(w)))
            pos = at + len(w)
        spans = words + [(0, len(text))] + [(a, b) for (a, _), (_, b) in zip(words, words[1:])]
        docs.append(doc_from(text, spans))
    d = Disambiguator(kb, SETTINGS)
    seen = [ve.get()]
    for step in range(4):
        rem = rng.sample([t for t in triples if t[1] not in (O + "rel",)], 25)
        add = [
            (R + f"N{step}_{i}", LABEL_P, "@" + " ".join(rng.sample([*WORDS, "Zeta", "Nova"], 2)))
            for i in range(15)
        ]
        add += [(R + f"N{step}_0", ALT_P, "@Zeta"), (R + f"N{step}_1", O + "rel", R + "E1")]
        add += [(R + f"E{rng.randrange(300)}", O + "wikiPageRedirects", R + f"N{step}_0")]
        add += rem[:3]
        (tmp_path / "rem.nt").write_text(nt(rem), encoding="utf-8")
        (tmp_path / "add.nt").write_text(nt(add), encoding="utf-8")
        kb.apply_delta(
            added=[tmp_path / "add.nt"],
            removed=[tmp_path / "rem.nt"],
            delete_entities=[R + f"E{step + 10}"],
        )
        triples = [t for t in triples if t not in rem] + add
        eng = ve.get()
        assert ve.get() is eng  # nothing changed: the same snapshot
        seen.append(eng)
        d = Disambiguator(kb, SETTINGS)
        for doc in docs:
            check(eng, d, doc)
    assert len({id(e) for e in seen}) == 5
    kb.compact()
    d = Disambiguator(kb, SETTINGS)
    for doc in docs:
        check(ve.get(), d, doc)


REFRESH_R = "http://example.org/kg/resource/"
REFRESH_CLUB = REFRESH_R + "clube_novo_esporte"
REFRESH_ATHLETE = REFRESH_R + "atleta_caio_novo"
REFRESH_TEXTS = (
    "O <entity>Novo Esporte</entity> venceu com gol de <entity>Caio Novo</entity>.",
    "<entity>Caio Novo</entity> marcou pelo <entity>Novo Esporte Clube</entity> em "
    "<entity>Santos</entity>.",
)
REFRESH_WRITER = """
import sys
from lince.project.project import Project

proj = Project.open(sys.argv[1])
kb = proj.kb(read_only=False, load_index=False, lock_timeout=30)
res = kb.apply_delta([sys.argv[2]], refresher=proj.refresher())
assert res["refresh"]["mode"] == "incremental", res
kb.close()
"""


def _toy_rust(tmp_path, read_only):
    from lince.engines.annotate import make_rust_engine
    from lince.engines.rust import VersionedEngine
    from tests.test_annotate import toy_project

    proj = toy_project(tmp_path / "toy", no_dense=True)
    settings = proj.settings("fast")
    assert settings.kge_path and settings.model_path
    kb = proj.kb(read_only=read_only)
    dis = proj.disambiguator(kb, "fast")
    dis.warm()
    ve = VersionedEngine(kb, lambda pinned: make_rust_engine(proj, pinned, settings, None))
    from tests.test_incremental_refresh import DELTA

    (tmp_path / "delta.nt").write_text(DELTA, encoding="utf-8")
    return proj, kb, dis, ve


def _same_as_python(eng, dis):
    from lince.engines.rust import annotate_args

    docs = [marks.doc(t) for t in REFRESH_TEXTS]
    rust = [
        [(eng.uri(e) if e >= 0 else None, round(s, 6)) for e, s in r]
        for r in eng.annotate_batch([annotate_args(d) for d in docs], 1)
    ]
    py = [[(r.uri, round(float(r.score), 6)) for r in dis.run(d)[0]] for d in docs]
    assert rust == py
    assert {REFRESH_CLUB, REFRESH_ATHLETE} <= {u for r in rust for u, _ in r}


def test_rust_matches_python_through_a_refresh(tmp_path):
    """A follower's rebuilt engine scores new entities with the rows a `refresh` delta published."""
    import subprocess
    import sys

    proj, kb, dis, ve = _toy_rust(tmp_path, read_only=True)
    before = ve.get()
    kb.follow()
    # the writer is another process: its in-process overlay does not reach this one
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", REFRESH_WRITER, str(proj.root), str(tmp_path / "delta.nt")],
        check=True,
        timeout=120,
    )
    eng = ve.get()
    assert eng is not before and kb.version == 1
    _same_as_python(eng, dis)
    # the overlay was folded once and Python now reads the buffer the engine holds
    from lince.artefacts.patches import PatchedRows
    from lince.index.dense import DenseIndex

    assert not isinstance(DenseIndex.load(proj.path("kge")).vectors, PatchedRows)
    assert ve.get() is eng
    kb.close()


def test_rust_picks_up_rows_refreshed_after_a_rebuild(tmp_path):
    """A request served while the writer's refresh runs must not pin an engine without the rows."""
    proj, kb, dis, ve = _toy_rust(tmp_path, read_only=False)
    refresher = proj.refresher()
    seen = []

    def during(*a):
        seen.append(ve.get())  # the new graph and index are visible, the rows are not yet
        return refresher(*a)

    res = kb.apply_delta([tmp_path / "delta.nt"], refresher=during)
    assert res["refresh"]["mode"] == "incremental" and kb.version == 1
    eng = ve.get()
    assert eng is not seen[0]
    _same_as_python(eng, dis)
    kb.close()


def _team_ranker(proj, settings, team_dir):
    """A ranker card with the team columns, fitted on synthetic rows where ``cand_is_team`` matters."""
    import dataclasses

    from lince.features.registry import feature_columns
    from lince.project.training import fit_catboost

    s = dataclasses.replace(settings, team_path=str(team_dir))
    feats = feature_columns(s)
    rng = np.random.default_rng(0)
    x = rng.random((400, len(feats)))
    x[:, feats.index("cand_is_team")] = rng.integers(0, 2, 400)
    y = (x[:, feats.index("cand_is_team")] + 0.3 * x[:, 0] > 0.9).astype(float)
    g = np.repeat(np.arange(100), 4)
    model = fit_catboost(x, y, g, x[:0], y[:0], g[:0], feats, iterations=30, threads=1)
    path = proj.root / "models" / "ranker_team.cbm"
    model.save_model(str(path))
    card = proj.model_card("ranker")
    card["features"] = list(feats)
    card["settings"]["team_path"] = str(team_dir)
    Path(str(path) + ".json").write_text(json.dumps(card))
    return dataclasses.replace(s, model_path=str(path))


def test_team_flags_agree_for_entities_added_by_a_delta(tmp_path):
    """Flags built before a delta do not cover its new ids: both engines read them as no flag."""
    from lince.engines.annotate import make_rust_engine
    from lince.engines.rust import VersionedEngine, annotate_args

    proj, kb, _, _ = _toy_rust(tmp_path, read_only=False)
    team = tmp_path / "team"
    team.mkdir()
    flags = np.zeros(kb.n_entities(), dtype=np.uint8)
    flags[::2] = 1
    np.save(team / "flags.npy", flags)
    settings = _team_ranker(proj, proj.settings("fast"), team)
    dis = Disambiguator(kb, settings)
    ve = VersionedEngine(kb, lambda pinned: make_rust_engine(proj, pinned, settings, None))
    res = kb.apply_delta([tmp_path / "delta.nt"], refresher=proj.refresher())
    assert res["refresh"]["mode"] == "incremental"
    assert min(kb.ids([REFRESH_CLUB, REFRESH_ATHLETE]).values()) >= len(flags)
    docs = [marks.doc(t) for t in REFRESH_TEXTS]
    eng = ve.get()
    rust = [
        [(eng.uri(e) if e >= 0 else None, round(s, 6)) for e, s in r]
        for r in eng.annotate_batch([annotate_args(d) for d in docs], 1)
    ]
    py = [[(r.uri, round(float(r.score), 6)) for r in dis.run(d)[0]] for d in docs]
    assert rust == py
    assert {REFRESH_CLUB, REFRESH_ATHLETE} <= {u for r in rust for u, _ in r}
    kb.close()


def test_rust_matches_python_after_a_subclass_delta(tmp_path):
    """A subclass delta changes the class's types; both engines read the refreshed rows."""
    from tests.test_incremental_refresh import DELTA, SUBCLASS, C

    proj, kb, dis, ve = _toy_rust(tmp_path, read_only=False)
    (tmp_path / "delta.nt").write_text(
        DELTA + f"<{C}Clube> <{SUBCLASS}> <{C}Pessoa> .\n", encoding="utf-8"
    )
    res = kb.apply_delta([tmp_path / "delta.nt"], refresher=proj.refresher())
    assert res["refresh"]["mode"] == "incremental"
    assert res["refresh"]["artefacts"]["fine_types"]["rows"] > 2
    _same_as_python(ve.get(), dis)
    kb.close()
