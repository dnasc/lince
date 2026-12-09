"""Parity of agdistis_core.Engine.candidates with Disambiguator._candidates (ranker settings)."""
from pathlib import Path

import numpy as np
import pytest

rc = pytest.importorskip("agdistis_core")
if not hasattr(rc, "Engine"):
    pytest.skip("agdistis_core built without the engine module", allow_module_level=True)

from agdistis_ng.adapters import WIKIDATA
from agdistis_ng.disambiguate import Disambiguator, Settings
from agdistis_ng.kb import LABEL, KnowledgeBase
from agdistis_ng.nif import Document, Mention
from agdistis_ng.rust_engine import make_engine
from tests.test_memindex import WORDS, make_kb

SETTINGS = Settings(algorithm="ranker", prior_k=30, max_out_degree=200, fuzzy_kind=LABEL, common_entities=True,
                    heuristic_expansion=True, threshold_trigram=0.87, search_limit=100, partial_names_k=0,
                    dense_path=None)
DB = Path("data/kb/wd5m.duckdb")


def py_meta(d):
    flags = {}
    for k, m in d._tl.meta.items():
        flags[k] = (m.get("exact", 0) | 2 * m.get("fuzzy", 0) | 4 * m.get("prior", 0) | 8 * m.get("partial", 0)
                    | 16 * m.get("dense", 0), m.get("sim", -1.0))
    return flags


def check(eng, d, doc):
    per, seeds, priors = d._candidates(doc)
    rper, rseeds, rpriors, rmeta, rq = eng.candidates(doc.text, [(m.start, m.end) for m in doc.mentions])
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
    rows = [(rng.choice(["Paris", "New York", "Saint Louis", "Lake", "berlin"]), f"E{rng.randrange(300)}", rng.random())
            for _ in range(400)]
    rows.append(("Paris", "NotInKB", 0.9))
    pq = tmp_path / "pem.parquet"
    duckdb.sql("SELECT * FROM (VALUES " + ",".join(f"('{m}','{q}',{p})" for m, q, p in rows)
               + ") t(mention, qid, p)").write_parquet(str(pq))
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
        for m in doc.mentions:  # Python slices clamp; the engine must agree with the Mention surface
            assert m.surface == text[m.start:m.end]
        eng = make_engine(kb, prior_k=30)
        check(eng, d, doc)
    assert np.all(kb.in_degree() >= 0)
    # with an overlay the wrapper refuses
    (tmp_path / "add.nt").write_text("")
    from tests.test_kb import LABEL as LABEL_P
    from tests.test_kb import O, R, nt
    (tmp_path / "add.nt").write_text(nt([(R + "Z1", LABEL_P, "@Zeta"), (R + "Z1", O + "rel", R + "E1")]))
    kb.apply_delta(added=[tmp_path / "add.nt"])
    with pytest.raises(ValueError):
        make_engine(kb)
    assert WORDS


@pytest.fixture(scope="module")
def real_kb():
    if not DB.exists():
        pytest.skip("data/kb/wd5m.duckdb missing")
    kb = KnowledgeBase(str(DB), WIKIDATA, read_only=True)
    kb.load_index()
    return kb


def test_aida_testb_parity(real_kb):
    from agdistis_ng.aida import read_aida

    try:
        docs = read_aida("testb")
    except (OSError, ValueError) as e:  # corpus not available
        pytest.skip(f"AIDA testb unavailable: {e}")
    d = Disambiguator(real_kb, SETTINGS)
    eng = make_engine(real_kb, prior_k=30)
    n = 0
    for doc in docs:
        assert all(m.surface == doc.text[m.start:m.end] for m in doc.mentions)
        check(eng, d, doc)
        n += len(doc.mentions)
    assert n > 1000


DENSE = Settings(algorithm="ranker", prior_k=30, max_out_degree=200, fuzzy_kind=LABEL, common_entities=True,
                 dense_path="data/kb/dense/potion-base-8M", dense_k=10, dense_pool=5000, dense_pop=0.05,
                 dense_gate=0.9, context_chars=150)
MODEL_DIR = Path("data/raw/models/potion-base-8M")


def test_aida_testb_dense_parity(real_kb):
    from agdistis_ng.aida import read_aida

    if not (MODEL_DIR / "model.safetensors").exists() or not Path(DENSE.dense_path).exists():
        pytest.skip("dense index or local model2vec model missing")
    try:
        docs = read_aida("testb")
    except (OSError, ValueError) as e:
        pytest.skip(f"AIDA testb unavailable: {e}")
    d = Disambiguator(real_kb, DENSE)
    eng = make_engine(real_kb, dense_path=DENSE.dense_path, model_dir=str(MODEL_DIR), prior_k=30, dense_k=10,
                      dense_pool=5000, dense_pop=0.05, dense_gate=0.9, context_chars=150)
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
FLOAT_TOL = {"dense_sim": 1e-6, "dense_gap": 1e-6, "dense_rank": 1.0, "kge_coh": 1e-6, "kge_coh_w": 1e-6, "kge_gap": 1e-6}


def test_aida_testb_annotate_parity(real_kb):
    import dataclasses

    from agdistis_ng.aida import read_aida
    from agdistis_ng.rust_engine import annotate_args

    needed = [MODEL_DIR / "model.safetensors", Path(DENSE.dense_path), Path(RANKER), Path(RANKER + ".json"),
              Path(PRUNE), Path(PRUNE + ".json"), Path(KGE)]
    if not all(p.exists() for p in needed):
        pytest.skip("ranker, prune model, KGE, dense index or model2vec model missing")
    try:
        docs = read_aida("testb")
    except (OSError, ValueError) as e:
        pytest.skip(f"AIDA testb unavailable: {e}")
    s = dataclasses.replace(DENSE, model_path=RANKER, prune_model_path=PRUNE, prune_k=10, kge_path=KGE,
                            graph_mode="fast")
    d = Disambiguator(real_kb, s)
    eng = make_engine(real_kb, dense_path=s.dense_path, model_dir=str(MODEL_DIR), kge_path=KGE, model_path=RANKER,
                      prune_model_path=PRUNE, prior_k=30, dense_k=10, dense_pool=5000, dense_pop=0.05,
                      dense_gate=0.9, context_chars=150, prune_k=10, max_out_degree=200)
    g = real_kb.graph
    mx1 = np.zeros(len(d.CHEAP_FEATURES))
    mx2 = np.zeros(len(d.FEATURES))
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
    for f, v in zip(d.FEATURES, mx2):
        assert v <= FLOAT_TOL.get(f, 1e-9), (f, v)
    assert n > 5000
