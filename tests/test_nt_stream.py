"""The Rust N-Triples reader yields exactly the rows of DuckDB's PARSE_NT, and the same KB."""

from __future__ import annotations

import gzip
import json
import random
from collections import Counter
from pathlib import Path

import duckdb
import pytest

from lince.cli.main import main
from lince.core.text import sql_list
from lince.kb.adapters import ntriples_with_lang
from lince.kb.mapping import PredicateMap
from lince.kb.nt_stream import write_parquet
from lince.kb.schema import PARSE_NT, Config
from lince.kb.store import KnowledgeBase

R = "http://dbpedia.org/resource/"
O = "http://dbpedia.org/ontology/"
L = "http://www.w3.org/2000/01/rdf-schema#label"

# Every line kind PARSE_NT has to handle, malformed ones included (those it skips).
FIXTURE = "\n".join(
    [
        "# a comment line",
        f'<{R}Berlin> <{L}> "Berlin"@en .',
        f'<{R}Berlin> <{L}> "Berl\\u00EDn \\"quoted\\" \\\\ \\/ \\t\\n"@pt-BR .',
        f'<{R}Emoji> <{L}> "smile \\ud83d\\ude00 \\u0000 end"@en .',
        f'<{R}Typed> <{O}population> "3520031"^^<http://www.w3.org/2001/XMLSchema#integer> .',
        f'<{R}Plain> <{L}> "no tag" .',
        f'<{R}Empty> <{L}> ""@en .',
        f'<{R}Bad_tag> <{L}> "x"@en_GB .',
        f"<{R}Berlin>\t<{O}country>\t<{R}Germany>\t.",
        f"<{R}Berlin> <{O}country> <{R}Germany> .",
        f"<{R}Caf\u00e9\u0301> <{O}country> <{R}France>\u0301 .",
        f"<{R}Esc\\u0041> <{O}p> <{R}Iri\\u00e9> .",
        f"<{R}Ws>\x0c<{O}p>\x0c<{R}Ff>\x0c.\x0c",
        f"<{R}Lt> <{O}p> < .",
        f"<{R}Inner> <{O}p> <{R}a> <{R}b> .",
        f'<{R}Odd> <{O}p> <x> "@en .',
        f'<{R}Dots> <{L}> "two dots" ..',
        f"_:b0 <{O}p> <{R}Berlin> .",
        f"<> <{O}p> <{R}Berlin> .",
        f" <{R}Indented> <{O}p> <{R}Berlin> .",
        f"<{R}Vt>\x0b<{O}p> <{R}Berlin> .",
        f"<{R}Nbsp> <{O}p> <{R}Berlin> .",
        f"<{R}No_dot> <{O}p> <{R}Berlin>",
        f"<{R}No_ws> <{O}p>.",
        f"<{R}Trailing> <{O}p> <{R}Berlin> . # comment",
        "",
        "not a triple",
    ]
)

# Inputs that make PARSE_NT raise; the reader must refuse them too.
BROKEN = {
    "blank node object": f"<{R}a> <{O}p> _:b1 .\n",
    "empty object": f"<{R}a> <{O}p> .\n",
    "single quotes": f"<{R}a> <{O}p> 'x' .\n",
    "unterminated": f'<{R}a> <{O}p> "abc .\n',
    "bad escape": f'<{R}a> <{O}p> "a\\x" .\n',
    "8-digit escape": f'<{R}a> <{O}p> "a\\U0001F600" .\n',
    "short escape": f'<{R}a> <{O}p> "\\u12" .\n',
    "lone high surrogate": f'<{R}a> <{O}p> "\\ud800b" .\n',
    "lone low surrogate": f'<{R}a> <{O}p> "\\udc00" .\n',
    "bad low surrogate": f'<{R}a> <{O}p> "\\ud800\\u0041" .\n',
    "raw tab": f'<{R}a> <{O}p> "a\tb" .\n',
    "inner quote": f'<{R}a> <{O}p> "a"b"@en .\n',
    "two strings": f'<{R}a> <{O}p> "a" "b" .\n',
    "delimiter": f'<{R}a> <{O}p> "\x01\x02\x03\x04" .\n',
    "mixed terminators": f"<{R}a> <{O}p> <{R}b> .\r\n<{R}a> <{O}p> <{R}c> .\n",
}


def old_rows(con, files, lang: bool) -> Counter:
    paths: list[str | Path] = [str(f) for f in files]
    sql = ntriples_with_lang(paths) if lang else PARSE_NT.format(src=sql_list(paths))
    return Counter(con.execute(sql).fetchall())


def new_rows(con, files, out, lang: bool, chunk_rows: int = 100_000) -> Counter:
    n = write_parquet(files, out, lang=lang, chunk_rows=chunk_rows)
    rows = con.execute(f"SELECT * FROM read_parquet('{out}')").fetchall()  # noqa: S608 (tmp path)
    assert len(rows) == n
    return Counter(rows)


@pytest.fixture
def files(tmp_path):
    plain = tmp_path / "a.nt"
    plain.write_bytes(b"\xef\xbb\xbf" + FIXTURE.encode())
    crlf = tmp_path / "b.nt"
    crlf.write_bytes(FIXTURE.replace("\n", "\r\n").encode() + b"\r\n")
    cr = tmp_path / "c.nt"
    cr.write_bytes(FIXTURE.replace("\n", "\r").encode())
    gz = tmp_path / "d.nt.gz"
    data = FIXTURE.encode() + b"\n"
    gz.write_bytes(gzip.compress(data[:300]) + gzip.compress(data[300:]))
    return [plain, crlf, cr, gz]


@pytest.mark.parametrize("lang", [False, True])
@pytest.mark.parametrize("chunk_rows", [100_000, 3])
def test_rows_match_parse_nt(tmp_path, files, lang, chunk_rows):
    con = duckdb.connect()
    old = old_rows(con, files, lang)
    assert sum(old.values()) == 4 * 16  # the fixture's well-formed lines, per file
    assert old == new_rows(con, files, tmp_path / "out.parquet", lang, chunk_rows)


def test_languages_and_escapes(tmp_path, files):
    con = duckdb.connect()
    rows = new_rows(con, files[:1], tmp_path / "out.parquet", lang=True)
    by_s = {r[0].removeprefix(R): r for r in rows}
    assert by_s["Emoji"][2:] == ("smile \U0001f600 \x00 end", True, "en")
    assert by_s["Typed"][2:] == ("3520031", True, None)
    assert by_s["Bad_tag"][2:] == ("x", True, None)
    assert by_s["Lt"][2:] == ("<", False, None)
    assert by_s["Odd"][2:] == ('x> "@e', False, "en")
    # substr drops the last code point, not the last grapheme
    assert by_s["Caf\u00e9\u0301"][2] == R + "France>"
    assert by_s["Esc\\u0041"][2] == R + "Iri\\u00e9"
    assert ('Berlín "quoted" \\ / \t\n', "pt-BR") in {(r[2], r[4]) for r in rows}


@pytest.mark.parametrize("case", sorted(BROKEN))
def test_both_refuse_broken_input(tmp_path, case):
    f = tmp_path / "x.nt"
    f.write_bytes(BROKEN[case].encode())
    con = duckdb.connect()
    with pytest.raises(duckdb.Error):
        old_rows(con, [f], lang=False)
    with pytest.raises(ValueError, match="x.nt"):
        write_parquet([f], tmp_path / "out.parquet")


def test_refusals_of_the_reader_only(tmp_path):
    bad_utf8 = tmp_path / "u.nt"
    bad_utf8.write_bytes(f'<{R}a> <{O}p> "'.encode() + b'\xff" .\n')
    with pytest.raises(ValueError, match="UTF-8"):
        write_parquet([bad_utf8], tmp_path / "out.parquet")
    # DuckDB accepts this CR-then-LF file; the reader refuses rather than guess.
    cr_lf = tmp_path / "m.nt"
    cr_lf.write_bytes(f"<{R}a> <{O}p> <{R}b> .\r \n".encode())
    with pytest.raises(ValueError, match="mixed line terminators"):
        write_parquet([cr_lf], tmp_path / "out.parquet")
    bz2 = tmp_path / "x.nt.bz2"
    bz2.write_bytes(b"")
    with pytest.raises(ValueError, match=r"only plain and \.gz"):
        write_parquet([bz2], tmp_path / "out.parquet")
    with pytest.raises(ValueError, match="No such file"):
        write_parquet([tmp_path / "missing.nt"], tmp_path / "out.parquet")
    with pytest.raises(ValueError, match="chunk_rows"):
        write_parquet([cr_lf], tmp_path / "out.parquet", chunk_rows=0)


TOKENS = [
    "<", ">", " ", "\t", "\x0c", "\x0b", '"', "\\", "\\u", "d83d", "\\ude00", "00e9", "@", "en",
    "-", ".", "^^", "a", "é", "_:", " ", '\\"', "\\n", "'", "\\/", "\x00", "\r", "́",
]  # fmt: skip


def test_random_lines_agree(tmp_path):
    """Seeded differential check: same rows, or both refuse (the reader may refuse more)."""
    rnd = random.Random(24)
    con = duckdb.connect()
    f, out = tmp_path / "fz.nt", tmp_path / "out.parquet"
    stricter = 0
    for _ in range(300):
        body = "".join(rnd.choice(TOKENS) for _ in range(rnd.randint(0, 8)))
        line = f"<s{rnd.choice(['', '>'])}> <p> {body}{rnd.choice([' .', '.', ' . ', ''])}"
        f.write_bytes((line + rnd.choice(["\n", "\r\n", ""])).encode())
        for lang in (False, True):
            try:
                old = old_rows(con, [f], lang)
            except duckdb.Error:
                old = None
            try:
                new = new_rows(con, [f], out, lang)
            except ValueError:
                stricter += old is not None
                continue
            assert new == old, repr(line)
    assert stricter <= 10


def kb_tables(kb: KnowledgeBase) -> dict:
    tables = ("entities", "predicates", "labels", "label_tokens", "redirects", "disamb", "types")
    out = {
        t: sorted(kb.con.execute(f"SELECT * FROM {t}").fetchall())  # noqa: S608 (fixed names)
        for t in (*tables, "edges", "kb_meta")
    }
    out["versions"] = kb.con.execute("SELECT * EXCLUDE (created) FROM versions").fetchall()
    return out


MAPPED = Config(
    predicates=PredicateMap(label=(O + "name", L), exclude=(O + "population",), language="en")
)


@pytest.mark.parametrize("config", [Config(), MAPPED], ids=["default", "mapped"])
def test_kb_identical_with_config(tmp_path, files, config):
    a = KnowledgeBase(tmp_path / "a.duckdb", config=config)
    b = KnowledgeBase(tmp_path / "b.duckdb", config=config)
    a.ingest(files)
    b.ingest(files, parser="rust")
    ta = kb_tables(a)
    assert ta == kb_tables(b)
    assert ta["kb_meta"] and len(ta["versions"]) == 1
    a.close()
    b.close()


def test_failed_and_killed_stage_leave_nothing(tmp_path, files):
    bad = tmp_path / "bad.nt"
    bad.write_bytes(BROKEN["bad escape"].encode())
    kb = KnowledgeBase(tmp_path / "kb.duckdb")
    with pytest.raises(ValueError, match="bad.nt"):
        kb.ingest([*files, bad], parser="rust")
    assert not list(tmp_path.glob("*nt-stage-*"))
    stale = tmp_path / ".kb.duckdb.nt-stage-killed"
    stale.mkdir()
    (stale / "triples.parquet").write_bytes(b"partial")
    other = tmp_path / ".other.duckdb.nt-stage-live"
    other.mkdir()
    kb.ingest(files, parser="rust")
    assert not stale.exists() and other.exists()


def test_reader_thread_panic_is_an_error(tmp_path, files):
    import lince_core

    reader = lince_core.NtReader([str(f) for f in files], 3, False, _panic_after_chunks=2)
    with pytest.raises(RuntimeError, match="panicked: injected after 2 chunks"):
        for _ in reader:
            pass
    done = lince_core.NtReader([str(files[0])], 1000, False)
    assert len(list(done)) == 1
    with pytest.raises(StopIteration):
        next(done)


def test_kb_identical(tmp_path, files):
    a = KnowledgeBase(tmp_path / "a.duckdb")
    sa = a.ingest(files)
    b = KnowledgeBase(tmp_path / "b.duckdb")
    sb = b.ingest(files, parser="rust")
    assert {**sa, "seconds": 0} == {**sb, "seconds": 0}
    assert kb_tables(a) == kb_tables(b)
    assert not list(tmp_path.glob("*nt-stage-*"))
    with pytest.raises(ValueError, match="parser"):
        b.ingest(files, parser="oxttl")
    mem = KnowledgeBase(":memory:")
    mem.ingest(files, parser="rust")
    assert kb_tables(mem) == kb_tables(a)


def test_cli_parser_flag(tmp_path, files, capsys):
    main(["--kb", str(tmp_path / "kb.duckdb"), "ingest", "--nt-parser", "rust", *map(str, files)])
    assert json.loads(capsys.readouterr().out)["triples_read"] > 0
