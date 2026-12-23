"""The KORE50/Reuters-128 gold map is untracked: a Wikidata KB without it must fail loudly."""

import pytest

from lince.features.cache import FeatureStore, load_docs
from lince.kb.store import KnowledgeBase
from lince.ranking.disambiguate import Settings
from tests.test_kb import BASE, R, nt

WD = "http://www.wikidata.org/entity/"
TEXT = "Angela Merkel lives in Berlin."


def nif(gold: str) -> str:
    ctx = f"<http://example.org/d#char=0,{len(TEXT)}>"
    return "\n".join(
        [
            "@prefix nif: <http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#> .",
            "@prefix itsrdf: <http://www.w3.org/2005/11/its/rdf#> .",
            f'{ctx} a nif:Context ; nif:isString "{TEXT}" .',
            f"<http://example.org/d#char=23,29> nif:referenceContext {ctx} ;",
            f'  nif:beginIndex "23" ; nif:endIndex "29" ; itsrdf:taIdentRef <{gold}> .',
        ]
    )


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "kore50.ttl").write_text(nif(R + "Berlin"), encoding="utf-8")
    return root


def kb_from(tmp_path, triples, name):
    f = tmp_path / f"{name}.nt"
    f.write_text(nt(triples), encoding="utf-8")
    kb = KnowledgeBase(tmp_path / f"{name}.duckdb")
    kb.ingest([f])
    return kb


def test_wikidata_golds_without_the_map_raise_naming_the_script_and_sha(corpus):
    with pytest.raises(FileNotFoundError, match="map_gold_wikidata.py") as err:
        load_docs("kore50", str(corpus))
    assert "1bfc7a70540f55e081b7df05452574ded51c95cabec1d0f4368d28d38a065515" in str(err.value)


def test_dbpedia_golds_without_the_map_load_unchanged(corpus):
    docs = load_docs("kore50", str(corpus), wikidata=False)
    assert [m.gold for d in docs for m in d.mentions] == [R + "Berlin"]


def test_the_map_rewrites_dbpedia_golds_to_wikidata(corpus):
    (corpus / "gold_wikidata.tsv").write_text(f"{R}Berlin\tQ64\n{R}Nowhere\t\n", encoding="utf-8")
    docs = load_docs("kore50", str(corpus))
    assert [m.gold for d in docs for m in d.mentions] == [WD + "Q64"]


def test_golds_already_in_wikidata_need_no_map(corpus):
    (corpus / "kore50.ttl").write_text(nif(WD + "Q64"), encoding="utf-8")
    assert [m.gold for d in load_docs("kore50", str(corpus)) for m in d.mentions] == [WD + "Q64"]


def test_feature_store_on_a_wikidata_kb_without_the_map_raises(tmp_path, corpus):
    triples = [tuple(x.replace(R, WD) for x in t) for t in BASE]
    kb = kb_from(tmp_path, triples, "wd")
    try:
        store = FeatureStore(
            kb, root=tmp_path / "cache", corpus_root=str(corpus), log=lambda *_: None
        )
        with pytest.raises(FileNotFoundError, match="map_gold_wikidata.py"):
            store.table(Settings(), "kore50", cache=False)
    finally:
        kb.close()


def test_feature_store_on_a_dbpedia_kb_works_without_the_map(tmp_path, corpus):
    kb = kb_from(tmp_path, BASE, "dbp")
    try:
        store = FeatureStore(
            kb, root=tmp_path / "cache", corpus_root=str(corpus), log=lambda *_: None
        )
        tab = store.table(Settings(), "kore50", cache=False)
        assert len(tab.y) > 0 and tab.y.sum() == 1
    finally:
        kb.close()


def test_only_a_wikidata_kb_keys_its_cache_on_the_map(tmp_path, corpus):
    (corpus / "gold_wikidata.tsv").write_text(f"{R}Berlin\tQ64\n", encoding="utf-8")
    wd = kb_from(tmp_path, [tuple(x.replace(R, WD) for x in t) for t in BASE], "wd")
    dbp = kb_from(tmp_path, BASE, "dbp")
    try:
        parts = {
            name: FeatureStore(kb, root=tmp_path / "cache", corpus_root=str(corpus)).key(
                Settings(), "kore50"
            )[1]
            for name, kb in (("wd", wd), ("dbp", dbp))
        }
        assert parts["wd"]["gold_map"] is not None
        assert parts["dbp"]["gold_map"] is None
    finally:
        wd.close()
        dbp.close()
