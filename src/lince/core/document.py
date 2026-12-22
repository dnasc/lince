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
    def from_offsets(
        cls,
        text: str,
        offsets: list[tuple[int, int]],
        doc_id: str = "doc",
        *,
        max_mentions: int | None = None,
    ) -> Document:
        """Mentions at code point offsets of ``text`` (exclusive end), kept in text order."""
        if max_mentions is not None and len(offsets) > max_mentions:
            raise MentionLimitError(f"document exceeds the limit of {max_mentions} mentions")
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
