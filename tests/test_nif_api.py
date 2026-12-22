"""POST /disambiguate/nif: GERBIL's NIF contract, offsets in UTF-16 units, the annotation caps."""

import pytest
from fastapi.testclient import TestClient
from rdflib import Graph, Literal, URIRef

from lince.core.env import AnnotationEnv, read
from lince.corpus.nif import ITS, NIF, read_nif
from lince.kb.store import KnowledgeBase
from lince.serving.api import create_app
from tests.test_kb import BASE, nt

DOC = "http://example.org/doc1"
TEXT = "🙂 À Berlin, Angela Merkel met Xyzzy."
# Java String offsets (GERBIL): the emoji is two UTF-16 units, so each span is one past Python's
JAVA_SPANS = [(5, 11), (13, 26), (31, 36)]


def nif_doc(text=TEXT, spans=JAVA_SPANS, doc=DOC) -> str:
    esc = text.replace("\\", "\\\\").replace('"', '\\"')
    out = [
        "@prefix nif: <http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#> .",
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .",
        f'<{doc}#char=0,{len(text)}> a nif:Context ; nif:isString "{esc}" ;',
        '  nif:beginIndex "0"^^xsd:nonNegativeInteger .',
    ]
    for b, e in spans:
        out.append(
            f"<{doc}#char={b},{e}> a nif:Phrase ; nif:referenceContext <{doc}#char=0,{len(text)}> ;"
            f' nif:beginIndex "{b}"^^xsd:nonNegativeInteger ; nif:endIndex "{e}"^^xsd:nonNegativeInteger .'
        )
    return "\n".join(out)


@pytest.fixture
def kb(tmp_path):
    f = tmp_path / "base.nt"
    f.write_text(nt(BASE), encoding="utf-8")
    kb = KnowledgeBase(tmp_path / "kb.duckdb")
    kb.ingest([f])
    yield kb
    kb.close()


def post(client, body, ctype="application/x-turtle"):
    data = body.encode("utf-8") if isinstance(body, str) else body
    return client.post("/disambiguate/nif", content=data, headers={"Content-Type": ctype})


@pytest.mark.parametrize("ctype", ["application/x-turtle", "text/turtle"])
def test_round_trip_keeps_offsets_and_links_like_the_json_route(kb, ctype):
    client = TestClient(create_app(kb, writable=False))
    response = post(client, nif_doc(), f"{ctype};charset=UTF-8")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == f"{ctype}; charset=utf-8"
    assert response.headers["x-lince-kb-version"] == "0"

    spans = [(4, 10), (12, 25), (30, 35)]  # the same spans in code points
    assert [TEXT[b:e] for b, e in spans] == ["Berlin", "Angela Merkel", "Xyzzy"]
    plain = {"text": TEXT, "mentions": [{"start": b, "end": e} for b, e in spans]}
    expected = client.post("/disambiguate", json=plain).json()["entities"]
    links = [e["entity"] for e in expected]
    assert links[0] is not None and links[1] is not None and links[2] is None

    g = Graph().parse(data=response.text, format="turtle")
    assert g.value(URIRef(f"{DOC}#char=0,{len(TEXT)}"), NIF.isString) == Literal(TEXT)
    got = {}
    for phrase in g.subjects(NIF.referenceContext, URIRef(f"{DOC}#char=0,{len(TEXT)}")):
        b, e = (g.value(phrase, NIF.beginIndex), g.value(phrase, NIF.endIndex))
        assert isinstance(b, Literal) and isinstance(e, Literal)
        assert b.datatype == URIRef("http://www.w3.org/2001/XMLSchema#nonNegativeInteger")
        got[(int(str(b)), int(str(e)))] = str(g.value(phrase, ITS.taIdentRef))
    assert got == {
        JAVA_SPANS[0]: links[0],
        JAVA_SPANS[1]: links[1],
        JAVA_SPANS[2]: "http://aksw.org/notInWiki/Xyzzy",
    }


def test_answer_replaces_links_sent_in_the_request_and_keeps_other_triples(kb):
    client = TestClient(create_app(kb, writable=False))
    body = nif_doc(text="Berlin", spans=[(0, 6)]) + (
        "\n<http://example.org/doc1#char=0,6> "
        "<http://www.w3.org/2005/11/its/rdf#taIdentRef> <http://example.org/wrong> ;"
        ' <http://example.org/note> "kept" .'
    )
    g = Graph().parse(data=post(client, body).text, format="turtle")
    phrase = URIRef("http://example.org/doc1#char=0,6")
    links = list(g.objects(phrase, ITS.taIdentRef))
    assert len(links) == 1 and links[0] != URIRef("http://example.org/wrong")
    assert g.value(phrase, URIRef("http://example.org/note")) == Literal("kept")


def test_a_context_without_phrases_is_answered_unchanged(kb):
    client = TestClient(create_app(kb, writable=False))
    response = post(client, nif_doc(spans=[]))
    assert response.status_code == 200
    assert len(Graph().parse(data=response.text, format="turtle")) == 3


def test_several_contexts_are_linked_in_one_request(kb):
    client = TestClient(create_app(kb, writable=False))
    body = (
        nif_doc("Berlin", [(0, 6)], "http://example.org/a")
        + "\n"
        + nif_doc("Japan", [(0, 5)], "http://example.org/b").split("\n", 2)[2]
    )
    g = Graph().parse(data=post(client, body).text, format="turtle")
    assert len(list(g.objects(None, ITS.taIdentRef))) == 2


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        ("<a> <b> .", "malformed NIF Turtle"),
        ("[" * 5000 + "]" * 5000, "malformed NIF Turtle"),
        (b"\xff\xfe", "utf-8"),
        ("<http://x/a> <http://x/b> <http://x/c> .", "no nif:Context"),
        (nif_doc(spans=[(1, 4)]), "surrogate pair"),
        (nif_doc(spans=[(5, 11), (6, 9)]), "overlap"),
        (nif_doc(spans=[(5, 99)]), "invalid mention offsets"),
        (nif_doc().replace('"5"^^', '"five"^^'), "invalid literal"),
        (nif_doc(doc="doc1"), "relative IRI <doc1#char="),
        (nif_doc() + "\n@prefix ex: <rel#> .\nex:a ex:b ex:c .", "relative IRI <rel#"),
        (nif_doc().replace(' ; nif:endIndex "11"^^xsd:nonNegativeInteger', ""), "or nif:endIndex"),
        (nif_doc(spans=[(5, 5)]), "invalid mention offsets"),
    ],
)
def test_bad_requests_answer_400(kb, body, detail):
    client = TestClient(create_app(kb, writable=False))
    response = post(client, body)
    assert response.status_code == 400
    assert detail in response.json()["detail"]


def test_other_content_types_answer_415(kb):
    client = TestClient(create_app(kb, writable=False))
    assert post(client, nif_doc(), "application/json").status_code == 415


@pytest.mark.parametrize(
    ("limits", "body", "detail"),
    [
        (AnnotationEnv(max_mentions=2), nif_doc(), "LINCE_MAX_MENTIONS"),
        (AnnotationEnv(batch_max_chars=10), nif_doc(), "LINCE_BATCH_MAX_CHARS"),
        (AnnotationEnv(max_request_bytes=100), nif_doc(), "LINCE_MAX_REQUEST_BYTES"),
        (
            AnnotationEnv(batch_max_docs=1),
            nif_doc("Berlin", [], "http://example.org/a") + "\n" + nif_doc(doc="http://x.org/b"),
            "LINCE_BATCH_MAX_DOCS",
        ),
    ],
)
def test_over_the_caps_answers_413(kb, limits, body, detail):
    client = TestClient(create_app(kb, writable=False, limits=limits))
    response = post(client, body)
    assert response.status_code == 413
    assert detail in response.json()["detail"]


def test_corpus_reader_keeps_code_point_offsets(tmp_path):
    path = tmp_path / "c.ttl"
    path.write_text(nif_doc(spans=[(4, 10)]), encoding="utf-8")
    [doc] = read_nif(path)
    assert [(m.start, m.end, m.surface) for m in doc.mentions] == [(4, 10, "Berlin")]


def test_serialized_server_answers_the_same(kb):
    plain = post(TestClient(create_app(kb, writable=False)), nif_doc())
    serial = post(TestClient(create_app(kb, writable=False, serialize=True)), nif_doc())
    assert serial.status_code == 200
    assert (
        Graph()
        .parse(data=serial.text, format="turtle")
        .isomorphic(Graph().parse(data=plain.text, format="turtle"))
    )


class _Failing:
    def warm(self) -> None:
        pass

    def run(self, doc, graph=None):
        raise RuntimeError("engine down")


def test_a_failing_context_fails_the_request(kb):
    client = TestClient(create_app(kb, writable=False, disambiguator=_Failing()))
    response = post(client, nif_doc())
    assert response.status_code == 500 and "engine down" in response.json()["detail"]


def test_nif_byte_cap_applies_before_parsing(kb):
    body = nif_doc().encode("utf-8")
    under = TestClient(
        create_app(kb, writable=False, limits=AnnotationEnv(nif_max_bytes=len(body)))
    )
    assert post(under, body).status_code == 200
    over = create_app(kb, writable=False, limits=AnnotationEnv(nif_max_bytes=len(body) - 1))
    response = post(TestClient(over), body)
    assert response.status_code == 413
    assert "LINCE_NIF_MAX_BYTES" in response.json()["detail"]
    # the JSON routes keep LINCE_MAX_REQUEST_BYTES
    assert (
        TestClient(over).post("/disambiguate", json={"text": TEXT * 10, "mentions": []}).status_code
        == 200
    )


def test_nif_byte_cap_reads_its_variable(monkeypatch):
    monkeypatch.setenv("LINCE_NIF_MAX_BYTES", "1234")
    assert read(AnnotationEnv).nif_max_bytes == 1234
    monkeypatch.delenv("LINCE_NIF_MAX_BYTES")
    assert read(AnnotationEnv).nif_max_bytes == 2 * 1024 * 1024
