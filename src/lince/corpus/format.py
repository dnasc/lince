"""Annotated corpus format (JSONL or Parquet) for priors, training and evaluation, independent of any KB.

JSONL: one JSON object per line::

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

Parquet carries the same logical schema, one row per document (``CORPUS_SCHEMA``)::

    id: string, text: string,
    mentions: list<struct<start: int32, end: int32, surface: string, tag: string, entity: string>>

with ``tag`` / ``entity`` nullable (``gold`` is accepted as an alias of ``entity`` when reading). Use
``read_corpus`` / ``iter_corpus`` / ``write_corpus``: they pick the format from the path (``.jsonl``,
``.jsonl.gz``, ``.parquet``, or a directory of Parquet files / a partitioned dataset), so a JSONL to Parquet
to JSONL round trip is lossless.

Editorial links (``<a href="/entidade/123">Santos</a>``) convert to this format by mapping the
href to the entity URI; see ``docs/own-kg.md``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from lince.core.document import Document, Mention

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
            raise CorpusError(
                f"{where} mention {k}: span ({s}, {e}) outside text of length {len(text)}"
            )
        surface = m.get("surface")
        if surface is not None and surface != text[s:e]:
            raise CorpusError(
                f"{where} mention {k}: surface {surface!r} != text[{s}:{e}] = {text[s:e]!r}"
            )
        gold = m.get("entity", m.get("gold"))
        mentions.append(Mention(s, e, text[s:e], gold or None, m.get("tag") or None))
    mentions.sort(key=lambda x: (x.start, x.end))
    return Document(doc_id, text, mentions)


def _open_text(path: str | Path, mode: str = "r"):
    if str(path).endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def iter_jsonl(path: str | Path) -> Iterator[Document]:
    with _open_text(path) as f:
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
    return {
        "id": doc.id,
        "text": doc.text,
        "mentions": [
            {
                "start": m.start,
                "end": m.end,
                "surface": m.surface,
                **({"tag": m.tag} if m.tag else {}),
                "entity": m.gold,
            }
            for m in doc.mentions
        ],
    }


def write_jsonl(docs: Iterable[Document], path: str | Path) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with _open_text(path, "w") as f:
        for d in docs:
            f.write(json.dumps(to_record(d), ensure_ascii=False) + "\n")
            n += 1
    return n


# ----- Parquet ------------------------------------------------------------------------------------
MENTION_TYPE = pa.struct(
    [
        ("start", pa.int32()),
        ("end", pa.int32()),
        ("surface", pa.string()),
        ("tag", pa.string()),
        ("entity", pa.string()),
    ]
)
CORPUS_SCHEMA = pa.schema(
    [("id", pa.string()), ("text", pa.string()), ("mentions", pa.list_(MENTION_TYPE))]
)
_COLUMNS = ["id", "text", "mentions"]


def docs_to_table(docs: Iterable[Document]) -> pa.Table:
    return pa.Table.from_pylist([to_record(d) for d in docs], schema=CORPUS_SCHEMA)


def table_to_docs(table: pa.Table | pa.RecordBatch, where: str = "") -> list[Document]:
    """Rows of a (possibly partial) corpus table -> validated documents. ``tag`` / ``entity`` / ``surface``
    columns may be missing from the mention struct (pre-marked inputs), ``gold`` is read as ``entity``."""
    return [
        parse_document(r, f"{where}[{k}]") for k, r in enumerate(table.select(_COLUMNS).to_pylist())
    ]


def write_parquet(docs: Iterable[Document], path: str | Path, rows_per_group: int = 2000) -> int:
    """Stream documents into one Parquet file (never materialises more than ``rows_per_group`` rows)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n, buf = 0, []
    with pq.ParquetWriter(path, CORPUS_SCHEMA, compression="zstd") as w:
        for d in docs:
            buf.append(d)
            n += 1
            if len(buf) >= rows_per_group:
                w.write_table(docs_to_table(buf))
                buf = []
        if buf:
            w.write_table(docs_to_table(buf))
    return n


def parquet_files(path: str | Path) -> list[Path]:
    p = Path(path)
    return (
        [p]
        if p.is_file()
        else sorted(q for q in p.rglob("*.parquet") if not q.name.startswith((".", "_")))
    )


def iter_parquet(path: str | Path, batch_rows: int = 1000) -> Iterator[Document]:
    """Documents of a Parquet file or a directory (partitioned dataset), streamed in file order."""
    files = parquet_files(path)
    if not files:
        raise CorpusError(f"{path}: no Parquet files")
    for f in files:
        try:
            pf = pq.ParquetFile(f)
            names = set(pf.schema_arrow.names)
        except (OSError, pa.ArrowInvalid) as exc:
            raise CorpusError(f"{f}: not a Parquet file ({exc})") from exc
        miss = [c for c in ("id", "text") if c not in names]
        if miss:
            raise CorpusError(f"{f}: missing column(s) {miss}")
        cols = [c for c in _COLUMNS if c in names]
        seen = 0
        for batch in pf.iter_batches(batch_size=batch_rows, columns=cols):
            for r in batch.to_pylist():
                yield parse_document(r, f"{f}[{seen}]")
                seen += 1


def is_parquet(path: str | Path) -> bool:
    p = Path(path)
    return p.is_dir() or p.suffix == ".parquet"


def iter_corpus(path: str | Path) -> Iterator[Document]:
    """Stream documents from ``.jsonl``, ``.jsonl.gz``, ``.parquet`` or a directory of Parquet files."""
    if not Path(path).exists():
        raise CorpusError(f"{path}: no such file or directory")
    yield from iter_parquet(path) if is_parquet(path) else iter_jsonl(path)


def read_corpus(path: str | Path) -> list[Document]:
    docs = list(iter_corpus(path))
    ids = [d.id for d in docs]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i, c in Counter(ids).items() if c > 1})[:3]
        raise CorpusError(f"{path}: duplicate document ids, e.g. {dup}")
    return docs


def write_corpus(docs: Iterable[Document], path: str | Path) -> int:
    """Write by extension: ``.parquet`` -> Parquet, anything else (``.jsonl``, ``.jsonl.gz``) -> JSONL."""
    return write_parquet(docs, path) if str(path).endswith(".parquet") else write_jsonl(docs, path)


def iter_batches(docs: Iterable[Document], size: int) -> Iterator[list[Document]]:
    buf: list[Document] = []
    for d in docs:
        buf.append(d)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def corpus_fingerprint(path: str | Path) -> str:
    """sha256 of a corpus file's bytes, or of a directory (relative names plus contents of every file)."""
    p = Path(path)
    h = hashlib.sha256()
    files = sorted(q for q in p.rglob("*") if q.is_file()) if p.is_dir() else [p]
    for f in files:
        if p.is_dir():
            h.update(f.relative_to(p).as_posix().encode() + b"\0")
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def stats(docs: list[Document]) -> dict:
    ms = [m for d in docs for m in d.mentions]
    return {
        "docs": len(docs),
        "mentions": len(ms),
        "linked": sum(m.gold is not None for m in ms),
        "nil": sum(m.gold is None for m in ms),
        "tagged": sum(m.tag is not None for m in ms),
        "distinct_entities": len({m.gold for m in ms if m.gold}),
    }


# ----- converters ---------------------------------------------------------------------------------
def aida_to_jsonl(split: str, out: str | Path, root: str = "data/corpus/aida") -> int:
    """AIDA-CoNLL (Hugging Face parquet, Wikidata QIDs) -> JSONL or Parquet (by ``out``'s extension);
    gold = ``…/entity/Q<id>`` URIs."""
    from lince.corpus.aida import read_aida

    return write_corpus(read_aida(split, root), out)


def nif_to_jsonl(path: str | Path, out: str | Path) -> int:
    """A NIF Turtle file (KORE50, Reuters-128, ...) -> JSONL or Parquet (by ``out``'s extension)."""
    from lince.corpus.nif import read_nif

    return write_corpus(read_nif(path), out)


def corpus_to_corpus(path: str | Path, out: str | Path) -> int:
    """Any corpus format -> any corpus format (streaming)."""
    return write_corpus(iter_corpus(path), out)
