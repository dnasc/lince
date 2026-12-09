"""Annotated corpus format (JSONL) for priors, training and evaluation, independent of any KB.

One JSON object per line::

    {"id": "d1", "text": "O Santos venceu o Palmeiras.",
     "mentions": [{"start": 2, "end": 8, "surface": "Santos", "tag": "ORG",
                   "entity": "http://example.org/kg/resource/santos_fc"},
                  {"start": 20, "end": 29, "surface": "Palmeiras", "entity": null}]}

* ``start`` / ``end``: code-point offsets into ``text``, end exclusive.
* ``surface``: optional; when present it must equal ``text[start:end]`` (checked).
* ``tag``: optional coarse type from a tagger or an editorial desk (PER / ORG / LOC / MISC); it
  feeds the ``mention_tag`` / ``type_match`` features. Free strings are kept but only these four
  are used by the ranker.
* ``entity``: the gold entity URI in the KB's namespace, or ``null`` / absent for "no entity in
  the KB" (NIL). ``gold`` is accepted as an alias of ``entity``.

Editorial links (``<a href="/entidade/123">Santos</a>``) convert to this format by mapping the
href to the entity URI; see ``docs/own-kg.md``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from .nif import Document, Mention

TAGS = ("PER", "ORG", "LOC", "MISC")


class CorpusError(ValueError):
    pass


def parse_document(obj: dict, where: str = "") -> Document:
    """One JSONL record -> ``Document`` (validated)."""
    try:
        doc_id, text = str(obj["id"]), obj["text"]
    except KeyError as exc:
        raise CorpusError(f"{where}: missing field {exc}") from exc
    if not isinstance(text, str):
        raise CorpusError(f"{where}: text must be a string")
    mentions = []
    for k, m in enumerate(obj.get("mentions") or []):
        try:
            s, e = int(m["start"]), int(m["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CorpusError(f"{where} mention {k}: needs integer start and end") from exc
        if not 0 <= s < e <= len(text):
            raise CorpusError(f"{where} mention {k}: span ({s}, {e}) outside text of length {len(text)}")
        surface = m.get("surface")
        if surface is not None and surface != text[s:e]:
            raise CorpusError(f"{where} mention {k}: surface {surface!r} != text[{s}:{e}] = {text[s:e]!r}")
        gold = m.get("entity", m.get("gold"))
        mentions.append(Mention(s, e, text[s:e], gold or None, m.get("tag") or None))
    mentions.sort(key=lambda x: (x.start, x.end))
    return Document(doc_id, text, mentions)


def iter_jsonl(path: str | Path) -> Iterator[Document]:
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CorpusError(f"{path}:{n}: invalid JSON ({exc})") from exc
            yield parse_document(obj, f"{path}:{n}")


def read_jsonl(path: str | Path) -> list[Document]:
    docs = list(iter_jsonl(path))
    ids = [d.id for d in docs]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})[:3]
        raise CorpusError(f"{path}: duplicate document ids, e.g. {dup}")
    return docs


def to_record(doc: Document) -> dict:
    return {"id": doc.id, "text": doc.text,
            "mentions": [{"start": m.start, "end": m.end, "surface": m.surface,
                          **({"tag": m.tag} if m.tag else {}), "entity": m.gold} for m in doc.mentions]}


def write_jsonl(docs: Iterable[Document], path: str | Path) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(to_record(d), ensure_ascii=False) + "\n")
            n += 1
    return n


def stats(docs: list[Document]) -> dict:
    ms = [m for d in docs for m in d.mentions]
    return {"docs": len(docs), "mentions": len(ms), "linked": sum(m.gold is not None for m in ms),
            "nil": sum(m.gold is None for m in ms), "tagged": sum(m.tag is not None for m in ms),
            "distinct_entities": len({m.gold for m in ms if m.gold})}


# ----- converters ---------------------------------------------------------------------------------
def aida_to_jsonl(split: str, out: str | Path, root: str = "data/corpus/aida") -> int:
    """AIDA-CoNLL (Hugging Face parquet, Wikidata QIDs) -> JSONL; gold = ``…/entity/Q<id>`` URIs."""
    from .aida import read_aida
    return write_jsonl(read_aida(split, root), out)


def nif_to_jsonl(path: str | Path, out: str | Path) -> int:
    """A NIF Turtle file (KORE50, Reuters-128, ...) -> JSONL."""
    from .nif import read_nif
    return write_jsonl(read_nif(path), out)
