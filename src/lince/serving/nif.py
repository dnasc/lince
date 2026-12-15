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
# Relative IRIs resolve against this base rather than the server's working directory.
_BASE = "http://lince.invalid/nif/"

NIF_OPENAPI = {
    "openapi_extra": {"requestBody": {"required": True, "content": {t: {} for t in TURTLE}}},
    "responses": {
        200: {"content": {t: {} for t in TURTLE}},
        400: {"description": "malformed Turtle or invalid mention offsets"},
        413: {
            "description": "over LINCE_MAX_MENTIONS, LINCE_BATCH_MAX_DOCS, "
            "LINCE_BATCH_MAX_CHARS or LINCE_MAX_REQUEST_BYTES"
        },
        415: {"description": "Content-Type is not Turtle"},
    },
}


def parse_request(raw: bytes) -> tuple[Graph, list[tuple[Document, list[Node]]]]:
    """The request graph and its contexts. rdflib's Turtle parser reads only the given string: no
    remote fetch and no entity expansion; the body cap bounds the input before this runs."""
    g = Graph()
    try:
        g.parse(data=raw.decode("utf-8"), format="turtle", publicID=_BASE)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError(f"malformed NIF Turtle: {exc}") from exc
    return g, nif_contexts(g, utf16=True)


def nil_uri(surface: str) -> str:
    return NOT_IN_WIKI + quote(surface.replace(" ", "_"), safe="")


def answer(g: Graph, nodes: list[Node], doc: Document, entities: list[dict]) -> None:
    """Set ``itsrdf:taIdentRef`` on each phrase node; offsets and the rest of the input stay."""
    links = {e["start"]: e["disambiguatedURL"] for e in entities}
    for mention, node in zip(doc.mentions, nodes, strict=True):
        g.remove((node, ITS.taIdentRef, None))
        uri = links.get(mention.start) or nil_uri(mention.surface)
        g.add((node, ITS.taIdentRef, URIRef(uri)))


def serialize(g: Graph) -> str:
    g.bind("nif", NIF)
    g.bind("itsrdf", ITS)
    return g.serialize(format="turtle")
