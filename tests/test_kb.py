"""End-to-end: N-Triples -> DuckDB -> CSR -> disambiguation, including KB deltas."""

import pytest

from lince.kb.store import KnowledgeBase
from lince.ranking.disambiguate import Disambiguator, Settings
from tests import marks

R = "http://dbpedia.org/resource/"
O = "http://dbpedia.org/ontology/"
LABEL = "http://www.w3.org/2000/01/rdf-schema#label"
ALT = "http://www.w3.org/2004/02/skos/core#altLabel"
TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"


def nt(triples):
    out = []
    for s, p, o in triples:
        obj = f'"{o[1:]}"@en' if o.startswith("@") else f"<{o}>"
        out.append(f"<{s}> <{p}> {obj} .")
    return "\n".join(out) + "\n"


BASE = [
    # people and places with labels
    (R + "Barack_Obama", LABEL, "@Barack Obama"),
    (R + "Angela_Merkel", LABEL, "@Angela Merkel"),
    (R + "Berlin", LABEL, "@Berlin"),
    (R + "Berlin,_New_Hampshire", LABEL, "@Berlin, New Hampshire"),
    (R + "Berlin,_New_Hampshire", ALT, "@Berlin"),
    (R + "Germany", LABEL, "@Germany"),
    (R + "United_States", LABEL, "@United States"),
    (R + "Emperor_Taishō", LABEL, "@Emperor Taishō"),
    (R + "Japan", LABEL, "@Japan"),
    # a redirect and a disambiguation page
    (R + "Obama", LABEL, "@Obama"),
    (R + "Obama", O + "wikiPageRedirects", R + "Barack_Obama"),
    (R + "Berlin_(disambiguation)", O + "wikiPageDisambiguates", R + "Berlin"),
    (R + "Berlin_(disambiguation)", LABEL, "@Berlin (disambiguation)"),
    # types (one non-whitelisted)
    (R + "Barack_Obama", TYPE, O + "Person"),
    (R + "Angela_Merkel", TYPE, O + "Person"),
    (R + "Berlin", TYPE, O + "Place"),
    (R + "Berlin,_New_Hampshire", TYPE, O + "Place"),
    (R + "Japan", TYPE, O + "Place"),
    (R + "Emperor_Taishō", TYPE, O + "Person"),
    # facts (graph edges)
    (R + "Angela_Merkel", O + "residence", R + "Berlin"),
    (R + "Angela_Merkel", O + "nationality", R + "Germany"),
    (R + "Berlin", O + "country", R + "Germany"),
    (R + "Barack_Obama", O + "nationality", R + "United_States"),
    (R + "Berlin,_New_Hampshire", O + "country", R + "United_States"),
    (R + "Emperor_Taishō", O + "birthPlace", R + "Japan"),
]


@pytest.fixture(params=["sql", "memindex"])
def kb(tmp_path, request):
    """Every end-to-end test runs on both lookup paths."""
    f = tmp_path / "base.nt"
    f.write_text(nt(BASE), encoding="utf-8")
    k = KnowledgeBase(tmp_path / "kb.duckdb")
    k.ingest([f])
    if request.param == "memindex":
        k.load_index()
    yield k
    k.close()


def run(kb, text, **kw):
    results, trace = Disambiguator(kb, Settings(**kw)).run(marks.doc(text))
    return {r.mention.surface: r.uri for r in results}, trace


def test_minimal_example(kb):
    # AGDISTISTest.testMinimalExample
    got, _ = run(
        kb,
        "<entity>Barack Obama</entity> visits <entity>Angela Merkel</entity> in <entity>Berlin</entity>.",
    )
    assert got == {
        "Barack Obama": R + "Barack_Obama",
        "Angela Merkel": R + "Angela_Merkel",
        "Berlin": R + "Berlin",
    }


def test_umlaute(kb):
    # AGDISTISTest.testUmlaute
    got, _ = run(
        kb, "<entity>Emperor Taishō</entity> was the 123rd Emperor of <entity>Japan</entity>."
    )
    assert got == {"Emperor Taishō": R + "Emperor_Taishō", "Japan": R + "Japan"}


def test_interpunctation_does_not_crash(kb):
    # AGDISTISTest.testinterpunctation
    got, _ = run(kb, "<entity>???</entity>.")
    assert got == {"???": None}


def test_redirect_and_heuristic_expansion(kb):
    got, _ = run(kb, "<entity>Barack Obama</entity> met <entity>Obama</entity>.")
    assert got["Obama"] == R + "Barack_Obama"


def test_delta_changes_answer_and_compaction_agrees(kb, tmp_path):
    text = "<entity>Berlin</entity> is near <entity>United States</entity>."
    before, _t0 = run(kb, text)
    # "Berlin" alone: rdfs:label "Berlin" exists, so only dbr:Berlin is a candidate
    assert before["Berlin"] == R + "Berlin"

    # remove the main-label triple: the surface-form path now finds Berlin, NH only,
    # and add a new entity + edge in the same version
    rem = tmp_path / "rem.nt"
    add = tmp_path / "add.nt"
    rem.write_text(nt([(R + "Berlin", LABEL, "@Berlin")]), encoding="utf-8")
    add.write_text(
        nt(
            [
                (R + "Berlin_Township", LABEL, "@Berlin Township"),
                (R + "Berlin_Township", ALT, "@Berlin"),
                (R + "Berlin_Township", TYPE, O + "Place"),
                (R + "Berlin_Township", O + "country", R + "United_States"),
                (R + "Berlin_Township", O + "partOf", R + "Berlin,_New_Hampshire"),
            ]
        ),
        encoding="utf-8",
    )
    info = kb.apply_delta(added=[add], removed=[rem], note="test")
    assert info["version"] == 1 and info["added_edges"] == 2

    after, t1 = run(kb, text)
    assert t1.kb_version == 1
    assert after["Berlin"] in {R + "Berlin,_New_Hampshire", R + "Berlin_Township"}
    assert after["Berlin"] != before["Berlin"]

    c = kb.compact()
    assert c["matches_delta"]
    again, t2 = run(kb, text)
    assert again == after and t2.kb_version == 1


def test_removing_edges_tombstones_only_when_no_other_predicate(kb, tmp_path):
    g0 = kb.graph
    ids = kb.ids([R + "Angela_Merkel", R + "Berlin"])
    u, v = ids[R + "Angela_Merkel"], ids[R + "Berlin"]
    extra = tmp_path / "extra.nt"
    extra.write_text(nt([(R + "Angela_Merkel", O + "workPlace", R + "Berlin")]), encoding="utf-8")
    kb.apply_delta(added=[extra])
    rem = tmp_path / "rem.nt"
    rem.write_text(nt([(R + "Angela_Merkel", O + "residence", R + "Berlin")]), encoding="utf-8")
    kb.apply_delta(removed=[rem])
    assert kb.graph.has_edge(u, v)  # still linked through workPlace
    kb.apply_delta(removed=[extra])
    assert not kb.graph.has_edge(u, v)
    assert g0.has_edge(u, v)  # an old snapshot never changes


def test_token_search_after_new_token_delta(kb, tmp_path):
    from lince.kb.schema import ALT as ALT_KIND

    entity = R + "Berlin,_New_Hampshire"
    patch = tmp_path / "alias.nt"
    patch.write_text(nt([(entity, ALT, "@Berlin Spreeufer")]), encoding="utf-8")
    kb.apply_delta(added=[patch, patch])
    query = ["Berlin Spreeufer", "Berlin Absent", "Berlin"]
    found = kb.search_tokens(query, ALT_KIND)
    assert [label for _, label in found[0]] == ["Berlin Spreeufer"]
    assert found[1] == []
    assert sorted(label for _, label in found[2]) == ["Berlin", "Berlin Spreeufer"]
    kb.apply_delta(removed=[patch])
    assert kb.search_tokens(query, ALT_KIND) == [[], [], [found[2][0]]]


@pytest.mark.parametrize("common", [False, True])
def test_label_filters_read_the_redirect_target(tmp_path, common):
    """An untyped page redirecting to a typed, non-whitelisted entity is filtered as the target."""
    f = tmp_path / "kb.nt"
    f.write_text(
        nt(
            [
                (R + "Stevo_(alias)", LABEL, "@Stevo"),
                (R + "Stevo_(alias)", O + "wikiPageRedirects", R + "Stevo_band"),
                (R + "Stevo_band", LABEL, "@Stevo band"),
                (R + "Stevo_band", TYPE, O + "Band"),
            ]
        ),
        encoding="utf-8",
    )
    k = KnowledgeBase(tmp_path / "kb.duckdb")
    k.ingest([f])
    try:
        dis = Disambiguator(k, Settings(common_entities=common))
        per, _, _ = dis._candidates(marks.doc("<entity>Stevo</entity> plays."))
        band = k.ids([R + "Stevo_band"])[R + "Stevo_band"]
        assert per == [[band] if common else []]
    finally:
        k.close()
