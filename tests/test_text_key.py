"""The exact-match key computed in Python (``sql_key``) is the one DuckDB stores (``KEY_SQL``)."""

import duckdb
import pytest

from lince.core.text import sql_key, sql_tokens
from lince.kb.schema import KEY_SQL, TOKENS_SQL

# Compatibility characters, where NFKD and DuckDB's strip_accents (NFD) part ways: the stored
# key keeps the compatibility form, and "™" (a symbol, not a letter) drops out.
COMPAT = {
    "ﬁsh": "ﬁsh",
    "m²": "m²",
    "Ⅻ": "ⅻ",
    "ＡＢＣ１": "ａｂｃ１",
    "™": "",
    "Acme™": "acme",
    "ǅ": "ǆ",
    "Müller-Lüdenscheidt": "mullerludenscheidt",
}


@pytest.fixture(scope="module")
def duck():
    con = duckdb.connect()
    yield con
    con.close()


@pytest.mark.parametrize(("text", "key"), COMPAT.items())
def test_sql_key_is_the_stored_key(duck, text, key):
    (stored,) = duck.execute(f"SELECT {KEY_SQL.format(col='?')}", [text]).fetchone()  # noqa: S608 (constant SQL)
    assert sql_key(text) == stored == key


@pytest.mark.parametrize("text", COMPAT)
def test_sql_tokens_are_the_stored_tokens(duck, text):
    (stored,) = duck.execute(f"SELECT {TOKENS_SQL.format(col='?')}", [text]).fetchone()  # noqa: S608 (constant SQL)
    assert sql_tokens(text) == [t for t in stored if t]
