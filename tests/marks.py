"""Tests write mentions inline, ``<entity>Berlin</entity> is big.``, because offsets are hard to
read; these helpers turn that into what the code takes. The product never parses marks."""

from lince.core.document import Document

OPEN, CLOSE = "<entity>", "</entity>"


def spans(marked: str) -> tuple[str, list[tuple[int, int]]]:
    """The plain text and the (start, end) of each marked mention."""
    out, offsets, pos, cursor = [], [], 0, 0
    while (start := marked.find(OPEN, pos)) >= 0:
        end = marked.index(CLOSE, start)
        out.append(marked[pos:start])
        cursor += start - pos
        surface = marked[start + len(OPEN) : end]
        offsets.append((cursor, cursor + len(surface)))
        out.append(surface)
        cursor += len(surface)
        pos = end + len(CLOSE)
    out.append(marked[pos:])
    return "".join(out), offsets


def doc(marked: str, doc_id: str = "doc") -> Document:
    text, offsets = spans(marked)
    return Document.from_offsets(text, offsets, doc_id)


def body(marked: str, **extra) -> dict:
    """A ``/disambiguate`` request (or one batch document)."""
    text, offsets = spans(marked)
    return {"text": text, "mentions": [{"start": s, "end": e} for s, e in offsets], **extra}


def links(response: dict) -> dict:
    """``{surface: entity}`` of one answer."""
    return {e["surface"]: e["entity"] for e in response["entities"]}
