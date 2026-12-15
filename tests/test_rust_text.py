"""Parity of lince_core.text functions with core/text.py and with DuckDB SQL/hash()."""

import random
from pathlib import Path

import duckdb
import pytest

from lince.core import text as T

core = pytest.importorskip("lince_core")
if not hasattr(core, "duck_hash"):
    pytest.skip("lince_core built without text module", allow_module_level=True)

CASES = [
    "",
    " ",
    "Barack Obama",
    "BARACK OBAMA",
    "barack obama",
    "BarackObama",
    "Müller-Lüdenscheidt",
    "São Paulo",
    "Ångström_unit",
    "U.S.A.",
    "#hashtag, ok",
    "İstanbul",
    "ΣΊΣΥΦΟΣ",
    "Straße",
    "Ⅷ ½ 9ª",
    "x y\x1fz",
    "Apple Inc.",
    "Siemens AG",
    "Foo Corp",
    "foo corp",
    "O'Brien's",
    "한국어 스카프",
    "日本語 テスト",
    "école",
    "Ǆ ǅ ǆ",
    "ﬁne ﬂuor",
    "a_b-c",
    "Z",
    "ab",
    "abcd",
    "ABCDE",
    "abcde",
    "McDonald",
]


def _labels(db: Path, n=3000):
    try:
        con = duckdb.connect(str(db), read_only=True)
    except duckdb.Error:
        return []
    ascii_ = [
        r[0]
        for r in con.execute(
            f"SELECT label FROM labels USING SAMPLE {n} ROWS (reservoir, 1)"
        ).fetchall()
    ]
    uni = [
        r[0]
        for r in con.execute(
            f"SELECT label FROM labels WHERE regexp_matches(label, '[^\\x00-\\x7F]') USING SAMPLE {n} ROWS (reservoir, 2)"
        ).fetchall()
    ]
    return ascii_ + uni


@pytest.fixture(scope="module")
def strings(request):
    """The fixed cases, plus KB labels when the real KB is present and its lock is ours."""
    try:
        db = request.getfixturevalue("real_kb_db")
    except pytest.skip.Exception:
        return CASES
    return CASES + _labels(db)


def test_text_functions_match_python(strings):
    for s in strings:
        assert core.tokens(s) == T.tokens(s), s
        assert core.label_key(s) == T.label_key(s), s
        assert core.preprocess(s) == T.preprocess(s), s
        assert core.clean_corporation_affix(s) == T.clean_corporation_affix(s), s


def test_ngram_similarity_matches_python(strings):
    rnd = random.Random(0)
    for _ in range(3000):
        a, b = rnd.choice(strings), rnd.choice(strings)
        assert core.ngram_similarity(a, b) == T.ngram_similarity.__wrapped__(a, b), (a, b)
    assert core.ngram_similarity("", "") == 1.0 and core.ngram_similarity("", "a") == 0.0


def test_heuristic_expansion_matches_python():
    rnd = random.Random(1)
    pool = [
        "Obama",
        "Barack Obama",
        "Barack Hussein Obama",
        "Merkel",
        "Angela Merkel",
        "Obama",
        "Bush",
        "Bush",
    ]
    for _ in range(200):
        ms = [rnd.choice(pool) for _ in range(6)]
        s1, s2 = [], []
        for m in ms:
            assert T.heuristic_expansion(s1, m) == core.heuristic_expansion(s2, m)
            assert s1 == s2


def test_duck_matches_duckdb(strings):
    con = duckdb.connect()
    rows = con.execute(
        r"""SELECT x, regexp_replace(lower(strip_accents(x)), '[^\p{L}\p{N}]+', '', 'g'),
                   regexp_split_to_array(strip_accents(lower(x)), '[^\p{L}]+'), hash(x)
            FROM unnest(?::VARCHAR[]) t(x)""",
        [strings],
    ).fetchall()
    assert len(rows) == len(strings)
    for x, key, toks, h in rows:
        assert core.duck_key(x) == key, x
        assert core.duck_tokens(x) == [t for t in toks if t], x
        assert core.duck_hash(x) == h, x
    assert list(core.duck_hash_many(strings)) == [r[3] for r in rows]
