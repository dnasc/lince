"""Read NIF corpora (KORE50, Reuters-128, ...) into documents with gold mentions."""

from __future__ import annotations

from pathlib import Path

from rdflib import Graph, Namespace
from rdflib.term import Node

from lince.core.document import Document, Mention

NIF = Namespace("http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#")
ITS = Namespace("http://www.w3.org/2005/11/its/rdf#")


def read_nif(path: str | Path) -> list[Document]:
    g = Graph()
    g.parse(str(path), format="turtle")
    return [doc for doc, _ in nif_contexts(g)]


def _utf16_to_index(text: str) -> dict[int, int] | None:
    if all(ord(ch) <= 0xFFFF for ch in text):
        return None
    index, unit = {}, 0
    for k, ch in enumerate(text):
        index[unit] = k
        unit += 2 if ord(ch) > 0xFFFF else 1
    index[unit] = len(text)
    return index


def nif_contexts(
    g: Graph, *, utf16: bool = False, strict: bool = False
) -> list[tuple[Document, list[Node]]]:
    """Each ``nif:Context`` as a document, with the phrase node of each mention in mention order.

    ``utf16``: offsets count UTF-16 code units, as Java's ``String`` (GERBIL) does; they are
    converted to code points, and an offset inside a surrogate pair is a ``ValueError``.
    ``strict``: a phrase without both indexes is a ``ValueError`` instead of being skipped."""
    docs: dict[Node, Document] = {}
    nodes: dict[Node, list[tuple[Mention, Node]]] = {}
    for ctx, text in g.subject_objects(NIF.isString):
        docs[ctx] = Document(str(ctx), str(text))
        nodes[ctx] = []
    units = {ctx: _utf16_to_index(d.text) for ctx, d in docs.items()} if utf16 else {}
    for phrase, ctx in g.subject_objects(NIF.referenceContext):
        if ctx not in docs:
            continue
        begin = g.value(phrase, NIF.beginIndex)
        end = g.value(phrase, NIF.endIndex)
        anchor = g.value(phrase, NIF.anchorOf)
        if begin is None or end is None:
            if strict:
                raise ValueError(f"phrase <{phrase}> has no nif:beginIndex or nif:endIndex")
            continue
        gold = g.value(phrase, ITS.taIdentRef)
        doc = docs[ctx]
        b, e = int(str(begin)), int(str(end))  # Literal is a str: same parse
        index = units.get(ctx)
        if index is not None:
            last = max(index)
            if not (0 <= b <= last and 0 <= e <= last):
                raise ValueError(f"invalid mention offsets ({b}, {e}) for {last} UTF-16 units")
            if b not in index or e not in index:
                raise ValueError(f"offsets ({b}, {e}) split a UTF-16 surrogate pair")
            b, e = index[b], index[e]
        mention = Mention(
            b,
            e,
            str(anchor) if anchor is not None else doc.text[b:e],
            str(gold) if gold is not None else None,
        )
        nodes[ctx].append((mention, phrase))
    out = []
    for ctx, doc in sorted(docs.items(), key=lambda item: item[1].id):
        pairs = sorted(nodes[ctx], key=lambda pair: pair[0].start)
        doc.mentions = [m for m, _ in pairs]
        out.append((doc, [node for _, node in pairs]))
    return out
