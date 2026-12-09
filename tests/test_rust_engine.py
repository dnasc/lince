"""Parity of agdistis_core.Engine.candidates with Disambiguator._candidates (ranker settings)."""
from pathlib import Path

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
        flags[k] = (m.get("exact", 0) | 2 * m.get("fuzzy", 0) | 4 * m.get("prior", 0), m.get("sim", -1.0))
    return flags


def check(eng, d, doc):
    per, seeds, priors = d._candidates(doc)
    rper, rseeds, rpriors, rmeta = eng.candidates(doc.text, [(m.start, m.end) for m in doc.mentions])
    assert rper == per
    assert rseeds == seeds
    assert rpriors == priors
    assert {(i, e): (f, s) for i, e, f, s in rmeta} == py_meta(d)
    assert [(i, e) for i, e, _, _ in rmeta] == [(i, e) for i, c in enumerate(per) for e in c]
    return per


def doc_from(text, spans):
    return Document("d", text, [Mention(s, e, text[s:e]) for s, e in spans])


def test_synthetic_edge_cases(tmp_path):
    import duckdb
    import numpy as np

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
