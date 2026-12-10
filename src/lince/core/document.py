"""Documents and their mentions: the unit every reader produces and every engine links."""

from __future__ import annotations

from dataclasses import dataclass, field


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
