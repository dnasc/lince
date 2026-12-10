"""Read the AIDA-CoNLL benchmark (Hugging Face ``cyanic-selkie/aida-conll-yago-wikidata``).

Parquet columns: ``document_id``, ``text``, ``entities`` (struct with a ``list`` of
``start``, ``end`` (code points, end exclusive), ``tag``, ``pageid``, ``qid``, ``title``).
"""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from lince.core.document import Document, Mention

WIKIDATA_ENTITY = "http://www.wikidata.org/entity/"
SPLIT_FILES = {
    "train": "train",
    "testa": "validation",
    "validation": "validation",
    "testb": "test",
    "test": "test",
}


def to_document(doc_id, text: str, entities: list[dict] | None) -> Document:
    """Pure conversion of one parquet row into a ``Document``."""
    mentions = []
    for e in entities or []:
        s, t = int(e["start"]), int(e["end"])
        qid = e.get("qid")
        mentions.append(
            Mention(
                s,
                t,
                text[s:t],
                None if qid is None else f"{WIKIDATA_ENTITY}Q{int(qid)}",
                e.get("tag"),
            )
        )
    mentions.sort(key=lambda m: (m.start, m.end))
    return Document(str(doc_id), text, mentions)


def _entities(col) -> list[dict]:
    return col.get("list") or [] if isinstance(col, dict) else col or []


def read_aida(split: str, root: str = "data/corpus/aida") -> list[Document]:
    if split not in SPLIT_FILES:
        raise ValueError(f"unknown AIDA split {split!r}; expected one of {sorted(SPLIT_FILES)}")
    rows = pq.read_table(Path(root) / f"{SPLIT_FILES[split]}.parquet").to_pylist()
    return [to_document(r["document_id"], r["text"], _entities(r["entities"])) for r in rows]
