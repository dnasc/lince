"""Documents and their mentions: the unit every reader produces and every engine links."""

from __future__ import annotations

from dataclasses import dataclass, field


class MentionLimitError(ValueError):
    """The document exceeds the caller's mention budget."""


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
    def from_annotated(
        cls, annotated: str, doc_id: str = "doc", *, max_mentions: int | None = None
    ) -> Document:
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
            if max_mentions is not None and len(mentions) >= max_mentions:
                raise MentionLimitError(f"document exceeds the limit of {max_mentions} mentions")
            out.append(annotated[pos:start])
            cursor += start - pos
            surface = annotated[start + 8 : end]
            mentions.append(Mention(cursor, cursor + len(surface), surface))
            out.append(surface)
            cursor += len(surface)
            pos = end + 9
        return cls(doc_id, "".join(out), mentions)

    @classmethod
    def from_offsets(
        cls,
        text: str,
        offsets: list[tuple[int, int]],
        doc_id: str = "doc",
        *,
        max_mentions: int | None = None,
    ) -> Document:
        """Use positions in the plain text, with exclusive end offsets."""
        if max_mentions is not None and len(offsets) > max_mentions:
            raise MentionLimitError(f"document exceeds the limit of {max_mentions} mentions")
        if "<entity>" in text or "</entity>" in text:
            raise ValueError("mention offsets require plain text without <entity> tags")
        mentions = []
        previous_end = 0
        for start, end in sorted(offsets):
            if not 0 <= start < end <= len(text):
                raise ValueError(
                    f"invalid mention offsets ({start}, {end}) for text of length {len(text)}"
                )
            if start < previous_end:
                raise ValueError("mention offsets overlap")
            mentions.append(Mention(start, end, text[start:end]))
            previous_end = end
        return cls(doc_id, text, mentions)
