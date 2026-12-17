"""Anchor parsing and the prior join of scripts/build_wiki_prior.py, on a synthetic two-stream dump."""

from __future__ import annotations

import bz2
import gzip
import importlib
import json
from argparse import Namespace
from pathlib import Path

import duckdb
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def wp(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("build_wiki_prior")


def page(pid, title, text="", ns=0, redirect=None):
    red = f'<redirect title="{redirect}" />' if redirect else ""
    return (
        f"<page><title>{title}</title><ns>{ns}</ns><id>{pid}</id>{red}"
        f'<revision><id>9{pid}</id><text bytes="1" xml:space="preserve">{text}</text></revision></page>'
    )


def test_links_keep_article_targets_only(wp):
    got = wp.links(
        "[[Paris]] and [[paris_(city)#History|the '''city''']] [[File:x.png|thumb]] "
        "[[:Category:Y]] [[Category:Z]] [[wikt:dog|dog]] [[Star Wars: Episode I|Episode I]] "
        "[[Paris]] [[X|{{tpl}}]] [[ |empty]]"
    )
    assert got == {
        ("Paris", "Paris"): 2,
        ("the city", "Paris (city)"): 1,
        ("Episode I", "Star Wars: Episode I"): 1,
    }


def test_norm_title(wp):
    assert wp.norm_title("new_york&amp;co#Top") == "New york&co"
    assert wp.norm_title("  a   b ") == "A b"


def write_dump(d: Path, wp) -> None:
    s1 = (
        "<mediawiki><siteinfo/>"
        + page(1, "Paris", "[[France|French]] capital, [[Seine]]")
        + page(2, "Lutece", redirect="Paris")
    )
    s2 = (
        page(3, "France", "[[Lutece|Paris]] and [[Paris]] [[Category:Countries]]")
        + page(4, "Talk:France", "[[Paris]]", ns=1)
        + page(5, "Seine", "[[Nowhere]]")
        + "</mediawiki>"
    )
    b1, b2 = bz2.compress(s1.encode()), bz2.compress(s2.encode())
    (d / f"{wp.DUMP}-pages-articles-multistream.xml.bz2").write_bytes(b1 + b2)
    idx = f"0:1:Paris\n0:2:Lutece\n{len(b1)}:3:France\n{len(b1)}:4:Talk:France\n{len(b1)}:5:Seine\n"
    (d / f"{wp.DUMP}-pages-articles-multistream-index.txt.bz2").write_bytes(
        bz2.compress(idx.encode())
    )
    props = (
        "-- (9,'wikibase_item','Q9',NULL) in a comment\nINSERT INTO `page_props` VALUES\n"
        "(1,'wikibase_item','Q90',NULL),\n(1,'page_image','x.jpg',NULL),\n"
        "(3,'wikibase_item','Q142',NULL),(5,'wikibase_item','Q1471',NULL);\n"
    )
    (d / f"{wp.DUMP}-page_props.sql.gz").write_bytes(gzip.compress(props.encode()))


def parse_args(d: Path, **kw) -> Namespace:
    base = {
        "dir": str(d),
        "workers": 2,
        "per_task": 1,
        "no_check": True,
        "truncate": False,
        "batch": 1,
        "min_free_gib": 0.0,
        "plan": None,
        "plan_only": False,
    }
    return Namespace(**(base | kw))


def shards(d: Path) -> list:
    return sorted(
        (p["id"], p["title"], p["redirect"]) for p in pq.read_table(d / "pages").to_pylist()
    )


def test_truncating_parse_frees_the_dump_and_resumes(tmp_path, wp):
    write_dump(tmp_path, wp)
    xml = tmp_path / f"{wp.DUMP}-pages-articles-multistream.xml.bz2"
    plan = tmp_path / "plan.tsv"
    wp.parse(parse_args(tmp_path, plan=str(plan), plan_only=True))
    rows = plan.read_text().splitlines()
    assert rows[0] == "task\tstart\tend" and len(rows) == 3
    assert rows[2].endswith(f"\t{xml.stat().st_size}")
    assert not list((tmp_path / "anchors").glob("*.parquet"))
    wp.parse(parse_args(tmp_path, truncate=True))
    assert xml.stat().st_size == 0
    assert [p[0] for p in shards(tmp_path)] == [1, 2, 3, 5]
    # a rerun skips the tasks whose shards exist instead of reading the truncated file
    wp.parse(parse_args(tmp_path, truncate=True))
    assert json.loads((tmp_path / "parse_stats.json").read_text())["tasks_parsed_now"] == 0


def test_parse_stops_below_the_free_disk_floor(tmp_path, wp):
    write_dump(tmp_path, wp)
    with pytest.raises(SystemExit, match="free disk"):
        wp.parse(parse_args(tmp_path, truncate=True, min_free_gib=1e9))
    xml = tmp_path / f"{wp.DUMP}-pages-articles-multistream.xml.bz2"
    assert xml.stat().st_size > 0  # only the first (last-in-file) batch was cut


def test_parse_and_build(tmp_path, wp):
    write_dump(tmp_path, wp)
    wp.parse(parse_args(tmp_path))
    pages = pq.read_table(tmp_path / "pages").to_pylist()
    assert sorted((p["id"], p["title"], p["redirect"]) for p in pages) == [
        (1, "Paris", None),
        (2, "Lutece", "Paris"),
        (3, "France", None),
        (5, "Seine", None),
    ]
    kb = tmp_path / "kb.duckdb"
    con = duckdb.connect(str(kb))
    con.execute("CREATE TABLE entities (id INTEGER, uri VARCHAR)")
    con.execute(
        "INSERT INTO entities VALUES (0, 'http://www.wikidata.org/entity/Q90'), "
        "(1, 'http://www.wikidata.org/entity/Q142')"
    )
    con.close()
    out = tmp_path / "prior.parquet"
    wp.build(Namespace(dir=str(tmp_path), kb=str(kb), out=str(out), memory="1GB", no_check=True))
    rows = sorted(
        (r["mention"], r["qid"].rsplit("/", 1)[1], r["count"])
        for r in pq.read_table(out).to_pylist()
    )
    # Seine (Q1471) is not in the KB; "Nowhere" has no page; the redirect Lutece resolves to Paris
    assert rows == [("french", "Q142", 1), ("paris", "Q90", 2)]


def test_sha1_check_fails_on_other_bytes(tmp_path, wp, monkeypatch):
    name = f"{wp.DUMP}-page_props.sql.gz"
    (tmp_path / name).write_bytes(b"x")
    with pytest.raises(SystemExit, match="sha1"):
        wp.check_files(tmp_path, [name])
    monkeypatch.setitem(wp.SHA1, name, wp.sha1(tmp_path / name))
    wp.check_files(tmp_path, [name])
