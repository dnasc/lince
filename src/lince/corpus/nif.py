"""Read NIF corpora (KORE50, Reuters-128, ...) into documents with gold mentions."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from rdflib import Graph, Namespace
from rdflib.term import Node

NIF = Namespace("http://persistence.uni-leipzig.org/nlp2rdf/ontologies/nif-core#")
ITS = Namespace("http://www.w3.org/2005/11/its/rdf#")


@dataclass(frozen=True)
class Mention:
    start: int
    end: int
    surface: str
    gold: str | None = None
    tag: str | None = None  # coarse NER type (PER/LOC/ORG/MISC) when the source provides it


@dataclass
class Document:
    id: str
    text: str
    mentions: list[Mention] = field(default_factory=list)

    @classmethod
    def from_annotated(cls, annotated: str, doc_id: str = "doc") -> Document:
        """Parse AGDISTIS's ``<entity>…</entity>`` input (``GetDisambiguation.textToDocument``)."""
        out, mentions, pos = [], [], 0
        cursor = 0
        while True:
            start = annotated.find("<entity>", pos)
            if start < 0:
                out.append(annotated[pos:])
                break
            end = annotated.find("</entity>", start)
            if end < 0:
                raise ValueError("unclosed <entity> tag")
            out.append(annotated[pos:start])
            cursor = sum(len(s) for s in out)
            surface = annotated[start + 8 : end]
            mentions.append(Mention(cursor, cursor + len(surface), surface))
            out.append(surface)
            pos = end + 9
        return cls(doc_id, "".join(out), mentions)


def read_nif(path: str | Path) -> list[Document]:
    g = Graph()
    g.parse(str(path), format="turtle")
    docs: dict[Node, Document] = {}
    for ctx, text in g.subject_objects(NIF.isString):
        docs[ctx] = Document(str(ctx), str(text))
    for phrase, ctx in g.subject_objects(NIF.referenceContext):
        if ctx not in docs:
            continue
        begin = g.value(phrase, NIF.beginIndex)
        end = g.value(phrase, NIF.endIndex)
        anchor = g.value(phrase, NIF.anchorOf)
        if begin is None or end is None:
            continue
        gold = g.value(phrase, ITS.taIdentRef)
        doc = docs[ctx]
        b, e = int(str(begin)), int(str(end))  # Literal is a str: same parse
        docs[ctx].mentions.append(
            Mention(
                b,
                e,
                str(anchor) if anchor is not None else doc.text[b:e],
                str(gold) if gold is not None else None,
            )
        )
    for d in docs.values():
        d.mentions.sort(key=lambda m: m.start)
    return sorted(docs.values(), key=lambda d: d.id)
