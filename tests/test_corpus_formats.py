"""Corpus formats: JSONL / JSONL.gz / Parquet (file, directory) share one schema and one reader."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lince.cli.main import main
from lince.corpus.format import (
    CORPUS_SCHEMA,
    CorpusError,
    corpus_fingerprint,
    iter_corpus,
    read_corpus,
    write_corpus,
    write_jsonl,
    write_parquet,
)
from lince.features.cache import file_hash, load_docs

CORPUS = Path(__file__).parent.parent / "examples" / "toy_kg" / "corpus"


def logical(path) -> list[dict]:
    """JSONL records parsed (key order does not matter)."""
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def test_round_trip_jsonl_parquet_jsonl(tmp_path):
    src = CORPUS / "train.jsonl"
    docs = read_corpus(src)
    write_corpus(docs, tmp_path / "c.parquet")
    back = read_corpus(tmp_path / "c.parquet")
    assert back == docs
    write_corpus(back, tmp_path / "back.jsonl")
    assert logical(tmp_path / "back.jsonl") == logical(src)
    # the Parquet file has the documented schema
    assert pq.read_schema(tmp_path / "c.parquet").remove_metadata().equals(CORPUS_SCHEMA)


def test_round_trip_edge_cases(tmp_path):
    rows = [
        {
            "id": "a",
            "text": "Olá São Paulo 🙂 e Santos",
            "mentions": [
                {
                    "start": 4,
                    "end": 13,
                    "surface": "São Paulo",
                    "tag": "LOC",
                    "entity": "http://x/sp",
                },
                {"start": 18, "end": 24, "surface": "Santos", "entity": None},
            ],
        },
        {"id": "b", "text": "sem menções", "mentions": []},
        {
            "id": "c",
            "text": "x",
            "mentions": [{"start": 0, "end": 1, "surface": "x", "entity": None}],
        },
    ]
    src = tmp_path / "e.jsonl"
    src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    docs = read_corpus(src)
    for ext in ("parquet", "jsonl.gz", "jsonl"):
        write_corpus(docs, tmp_path / f"x.{ext}")
        assert read_corpus(tmp_path / f"x.{ext}") == docs
    write_corpus(read_corpus(tmp_path / "x.parquet"), tmp_path / "again.jsonl")
    assert (
        logical(tmp_path / "again.jsonl") == rows
    )  # lossless: null gold and empty mentions included


def test_reader_dispatch_directory_and_gz(tmp_path):
    docs = read_corpus(CORPUS / "test.jsonl")
    write_jsonl(docs, tmp_path / "t.jsonl.gz")
    assert (tmp_path / "t.jsonl.gz").read_bytes()[:2] == b"\x1f\x8b"
    assert read_corpus(tmp_path / "t.jsonl.gz") == docs
    d = tmp_path / "ds"
    write_parquet(docs[:20], d / "part-0.parquet")
    write_parquet(
        docs[20:], d / "sub" / "part-1.parquet"
    )  # nested dirs: partitioned dataset layout
    assert read_corpus(d) == docs
    assert list(iter_corpus(d)) == docs  # streaming reader, same order
    with pytest.raises(CorpusError, match="no such file"):
        read_corpus(tmp_path / "missing.parquet")
    (tmp_path / "empty").mkdir()
    with pytest.raises(CorpusError, match="no Parquet files"):
        read_corpus(tmp_path / "empty")


def test_parquet_input_variants(tmp_path):
    """Pre-marked inputs: no tag / entity / surface in the struct, or ``gold`` instead of ``entity``."""
    st = pa.struct([("start", pa.int32()), ("end", pa.int32())])
    t = pa.table(
        {
            "id": ["a"],
            "text": ["O Santos venceu"],
            "mentions": pa.array([[{"start": 2, "end": 8}]], pa.list_(st)),
        }
    )
    pq.write_table(t, tmp_path / "bare.parquet")
    (m,) = read_corpus(tmp_path / "bare.parquet")[0].mentions
    assert (m.surface, m.gold, m.tag) == ("Santos", None, None)
    st = pa.struct([("start", pa.int32()), ("end", pa.int32()), ("gold", pa.string())])
    t = pa.table(
        {
            "id": ["a"],
            "text": ["O Santos venceu"],
            "mentions": pa.array([[{"start": 2, "end": 8, "gold": "http://x/s"}]], pa.list_(st)),
        }
    )
    pq.write_table(t, tmp_path / "gold.parquet")
    assert read_corpus(tmp_path / "gold.parquet")[0].mentions[0].gold == "http://x/s"
    pq.write_table(pa.table({"id": ["a"]}), tmp_path / "bad.parquet")
    with pytest.raises(CorpusError, match="missing column"):
        read_corpus(tmp_path / "bad.parquet")
    pq.write_table(pa.table({"id": ["a", "a"], "text": ["x", "y"]}), tmp_path / "dup.parquet")
    with pytest.raises(CorpusError, match="duplicate"):
        read_corpus(tmp_path / "dup.parquet")


def test_validation_applies_to_parquet(tmp_path):
    st = pa.struct([("start", pa.int32()), ("end", pa.int32()), ("surface", pa.string())])
    t = pa.table(
        {
            "id": ["a"],
            "text": ["abc"],
            "mentions": pa.array([[{"start": 0, "end": 2, "surface": "zz"}]], pa.list_(st)),
        }
    )
    pq.write_table(t, tmp_path / "v.parquet")
    with pytest.raises(CorpusError, match="surface"):
        read_corpus(tmp_path / "v.parquet")


def test_convert_cli_and_fingerprint(tmp_path):
    src = CORPUS / "dev.jsonl"
    main(["convert", "corpus", str(src), str(tmp_path / "dev.parquet")])
    main(["convert", "corpus", str(tmp_path / "dev.parquet"), str(tmp_path / "dev2.jsonl")])
    assert logical(tmp_path / "dev2.jsonl") == logical(src)
    # content based: a renamed part or other contents change the directory hash
    d = tmp_path / "ds"
    write_parquet(read_corpus(src), d / "part-0.parquet")
    h = corpus_fingerprint(d)
    assert file_hash(d) == h[:16] and h == corpus_fingerprint(d)
    (d / "part-0.parquet").rename(d / "part-1.parquet")
    assert corpus_fingerprint(d) != h
    other = tmp_path / "other"
    write_parquet(read_corpus(src)[:5], other / "part-1.parquet")
    assert corpus_fingerprint(other) != corpus_fingerprint(d)
    assert file_hash(tmp_path / "dev.parquet") == file_hash(tmp_path / "dev.parquet")


def test_featcache_loads_every_format(tmp_path):
    docs = read_corpus(CORPUS / "dev.jsonl")
    write_corpus(docs, tmp_path / "d.parquet")
    write_corpus(docs, tmp_path / "d.jsonl.gz")
    write_parquet(docs, tmp_path / "dir" / "part-0.parquet")
    for spec in ("d.parquet", "d.jsonl.gz", "dir"):
        assert load_docs(str(tmp_path / spec)) == docs
