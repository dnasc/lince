"""NIF (Turtle) in and out for ``POST /disambiguate/nif``, the GERBIL annotator contract."""

from __future__ import annotations

from urllib.parse import quote

from rdflib import Graph, URIRef
from rdflib.term import Node

from lince.core.document import Document
from lince.corpus.nif import ITS, NIF, nif_contexts

TURTLE = ("text/turtle", "application/x-turtle")
# GERBIL counts an answer without a URI as an error; a NIL must be a URI outside the KB, and GERBIL
# corpora mark NIL gold in this namespace.
NOT_IN_WIKI = "http://aksw.org/notInWiki/"
# Relative IRIs would resolve against the server's working directory; resolving them against this
# base instead marks them, and the request is refused rather than answered with rewritten IRIs.
_BASE = "http://lince.invalid/nif/"
CONTENT_TYPE = "{}; charset=utf-8"  # Starlette adds a charset to text/* only

NIF_OPENAPI = {
    "openapi_extra": {"requestBody": {"required": True, "content": {t: {} for t in TURTLE}}},
    "responses": {
        200: {"content": {t: {} for t in TURTLE}},
        400: {"description": "malformed Turtle, relative IRIs or invalid mention offsets"},
        413: {
            "description": "over LINCE_NIF_MAX_BYTES, LINCE_MAX_MENTIONS, "
            "LINCE_BATCH_MAX_DOCS or LINCE_BATCH_MAX_CHARS"
        },
        415: {"description": "Content-Type is not Turtle"},
    },
}


def parse_request(raw: bytes) -> tuple[Graph, list[tuple[Document, list[Node]]]]:
    """The request graph and its contexts. rdflib's Turtle parser reads only the given string: no
    remote fetch and no entity expansion; LINCE_NIF_MAX_BYTES bounds the input before this runs."""
    g = Graph()
    try:
        g.parse(data=raw.decode("utf-8"), format="turtle", publicID=_BASE)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError(f"malformed NIF Turtle: {exc}") from exc
    for triple in g:
        for term in triple:
            if isinstance(term, URIRef) and term.startswith(_BASE):
                relative = term[len(_BASE) :]
                raise ValueError(f"relative IRI <{relative}>: send absolute IRIs or an @base")
    return g, nif_contexts(g, utf16=True, strict=True)


def nil_uri(surface: str) -> str:
    return NOT_IN_WIKI + quote(surface.replace(" ", "_"), safe="")


def answer(g: Graph, nodes: list[Node], doc: Document, entities: list[dict]) -> None:
    """Set ``itsrdf:taIdentRef`` on each phrase node; offsets and the rest of the input stay."""
    links = {(e["start"], e["start"] + e["offset"]): e["disambiguatedURL"] for e in entities}
    for mention, node in zip(doc.mentions, nodes, strict=True):
        g.remove((node, ITS.taIdentRef, None))
        uri = links.get((mention.start, mention.end)) or nil_uri(mention.surface)
        g.add((node, ITS.taIdentRef, URIRef(uri)))


def serialize(g: Graph) -> str:
    g.bind("nif", NIF)
    g.bind("itsrdf", ITS)
    return g.serialize(format="turtle")
