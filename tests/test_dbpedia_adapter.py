"""The DBpedia adapter: dump files -> KB with derived altLabels and transitive types, then deltas."""

import gzip
import json
from pathlib import Path

import pytest

from lince.cli.main import main
from lince.kb.adapters import DBPEDIA, dbpedia_files
from lince.kb.mapping import stored_config
from lince.kb.store import KnowledgeBase
from lince.project.config import config_hash, resolve_config
from lince.project.sources import kb_config
from tests.test_kb import LABEL, TYPE, O, R, nt
from tests.test_kb import run as link

REDIRECT = O + "wikiPageRedirects"
DISAMB = O + "wikiPageDisambiguates"

# One synthetic release: a redirect (MSFT), a disambiguation page (Mercury) and a company whose
# whitelisted superclass (dbo:Organisation) is only in the transitive types.
DUMP = {
    "labels": [
        (R + "Microsoft", LABEL, "@Microsoft"),
        (R + "MSFT", LABEL, "@MSFT"),
        (R + "Mercury", LABEL, "@Mercury"),
        (R + "Freddie_Mercury", LABEL, "@Freddie Mercury"),
        (R + "Mercury_(planet)", LABEL, "@Mercury (planet)"),
        (R + "Queen_(band)", LABEL, "@Queen"),
    ],
    "redirects": [(R + "MSFT", REDIRECT, R + "Microsoft")],
    "disambiguations": [
        (R + "Mercury", DISAMB, R + "Freddie_Mercury"),
        (R + "Mercury", DISAMB, R + "Mercury_(planet)"),
    ],
    "instance_types": [
        (R + "Microsoft", TYPE, O + "Company"),
        (R + "Freddie_Mercury", TYPE, O + "MusicalArtist"),
        (R + "Mercury_(planet)", TYPE, O + "Planet"),
        (R + "Queen_(band)", TYPE, O + "Band"),
    ],
    "instance_types_transitive": [
        (R + "Microsoft", TYPE, O + "Organisation"),
        (R + "Freddie_Mercury", TYPE, O + "Person"),
        (R + "Queen_(band)", TYPE, O + "Organisation"),
    ],
    "mappingbased_objects": [(R + "Freddie_Mercury", O + "associatedBand", R + "Queen_(band)")],
}


def write_dump(root: Path, skip: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for name, triples in DUMP.items():
        if name == skip:
            continue
        text = "# started 2016-10-01\n" + nt(triples)
        if name == "mappingbased_objects":
            (root / f"{name}_en.nt.gz").write_bytes(gzip.compress(text.encode()))
        else:
            (root / f"{name}_en.ttl").write_text(text, encoding="utf-8")
    return root


def labels(kb: KnowledgeBase, kind: int = 1) -> set[tuple[str, str]]:
    return set(
        kb.con.execute(
            "SELECT e.uri, l.label FROM labels l JOIN entities e ON e.id = l.entity WHERE kind = ?",
            [kind],
        ).fetchall()
    )


def types(kb: KnowledgeBase, uri: str) -> set[str]:
    rows = kb.con.execute(
        "SELECT type FROM types JOIN entities e ON e.id = types.entity WHERE e.uri = ?", [uri]
    ).fetchall()
    return {r[0] for r in rows}


DERIVED = {
    (R + "Microsoft", "MSFT"),
    (R + "Freddie_Mercury", "Mercury"),
    (R + "Mercury_(planet)", "Mercury"),
}


@pytest.mark.parametrize("parser", ["duckdb", "rust"])
def test_cli_ingest_derives_alt_labels_and_loads_transitive_types(tmp_path, capsys, parser):
    dump = write_dump(tmp_path / "dump")
    db = tmp_path / "kb.duckdb"
    main(["--kb", str(db), "ingest", "--dbpedia", str(dump), "--nt-parser", parser,
          "--memory-limit", "1GB", "--threads", "2"])  # fmt: skip
    assert json.loads(capsys.readouterr().out)["version"] == 0
    kb = KnowledgeBase(db)
    try:
        assert labels(kb) == DERIVED
        assert types(kb, R + "Microsoft") == {O + "Company", O + "Organisation"}
        assert stored_config(kb.con) == DBPEDIA
        got, _ = link(kb, "<entity>Microsoft</entity> and <entity>Freddie Mercury</entity>")
        assert got == {"Microsoft": R + "Microsoft", "Freddie Mercury": R + "Freddie_Mercury"}
    finally:
        kb.close()


def test_without_transitive_types_the_whitelist_drops_the_company(tmp_path):
    files = [f for f in dbpedia_files(write_dump(tmp_path / "dump")) if "transitive" not in f.name]
    kb = KnowledgeBase(tmp_path / "kb.duckdb", DBPEDIA)
    kb.ingest(files)
    got, _ = link(kb, "<entity>Microsoft</entity>")
    assert got == {"Microsoft": None}
    kb.close()


def test_default_config_derives_nothing(tmp_path):
    kb = KnowledgeBase(tmp_path / "kb.duckdb")
    kb.ingest(dbpedia_files(write_dump(tmp_path / "dump")))
    assert labels(kb) == set()
    kb.close()


def test_missing_dump_file_and_conflicting_arguments(tmp_path):
    dump = write_dump(tmp_path / "dump", skip="instance_types_transitive")
    db = str(tmp_path / "kb.duckdb")
    with pytest.raises(SystemExit, match="missing instance_types_transitive_en"):
        main(["--kb", db, "ingest", "--dbpedia", str(dump)])
    with pytest.raises(SystemExit, match="--dbpedia takes a folder"):
        main(["--kb", db, "ingest", "--dbpedia", str(dump), "x.nt"])


def delta_file(tmp_path: Path, name: str, triples) -> Path:
    f = tmp_path / name
    f.write_text(nt(triples), encoding="utf-8")
    return f


@pytest.fixture(params=["sql", "memindex"])
def dbp(tmp_path, request):
    kb = KnowledgeBase(tmp_path / "kb.duckdb", DBPEDIA)
    kb.ingest(dbpedia_files(write_dump(tmp_path / "dump")))
    if request.param == "memindex":
        kb.load_index()
    yield kb
    kb.close()


def alt_hits(kb: KnowledgeBase, text: str) -> set[str]:
    [hits] = kb.search_exact([text], 1)
    return set(kb.uris([e for e, _ in hits]).values())


def touched(kb: KnowledgeBase) -> set[str]:
    rows = kb.con.execute(
        """SELECT e.uri FROM delta_touched t JOIN entities e ON e.id = t.entity
           WHERE t.version = (SELECT max(version) FROM versions)"""
    ).fetchall()
    return {r[0] for r in rows}


def test_delta_pairs_new_links_with_stored_labels_and_back(dbp, tmp_path):
    # the link first, the redirect page's label in a later version
    dbp.apply_delta([delta_file(tmp_path, "a.nt", [(R + "Macrosoft", REDIRECT, R + "Microsoft")])])
    assert alt_hits(dbp, "Macrosoft") == set()
    dbp.apply_delta([delta_file(tmp_path, "b.nt", [(R + "Macrosoft", LABEL, "@Macrosoft")])])
    assert alt_hits(dbp, "Macrosoft") == {R + "Microsoft"}
    assert R + "Microsoft" in touched(dbp)
    # a new disambiguation link to a page whose label is already stored
    dbp.apply_delta([delta_file(tmp_path, "c.nt", [(R + "Mercury", DISAMB, R + "Queen_(band)")])])
    assert alt_hits(dbp, "Mercury") == {
        R + "Freddie_Mercury",
        R + "Mercury_(planet)",
        R + "Queen_(band)",
    }


def test_delta_removes_a_derived_label_with_its_last_source(dbp, tmp_path):
    second = [
        (R + "Microsoft_Corp", LABEL, "@MSFT"),
        (R + "Microsoft_Corp", REDIRECT, R + "Microsoft"),
    ]
    dbp.apply_delta([delta_file(tmp_path, "add.nt", second)])
    gone = delta_file(tmp_path, "rm1.nt", DUMP["redirects"])
    dbp.apply_delta(removed=[gone])
    assert alt_hits(dbp, "MSFT") == {R + "Microsoft"}  # still named by Microsoft_Corp
    dbp.apply_delta(removed=[delta_file(tmp_path, "rm2.nt", [second[0]])])  # its label goes
    assert alt_hits(dbp, "MSFT") == set()
    assert R + "Microsoft" in touched(dbp)
    dbp.apply_delta(delete_entities=[R + "Mercury"])
    assert alt_hits(dbp, "Mercury") == set()
    assert (R + "Microsoft", "Microsoft") in labels(dbp, kind=0)


def test_removing_one_link_keeps_the_label_another_link_kind_supports(dbp, tmp_path):
    # MSFT both redirects to and disambiguates Microsoft: the disambiguation link survives
    dbp.apply_delta([delta_file(tmp_path, "d.nt", [(R + "MSFT", DISAMB, R + "Microsoft")])])
    dbp.apply_delta(removed=[delta_file(tmp_path, "rm.nt", DUMP["redirects"])])
    assert alt_hits(dbp, "MSFT") == {R + "Microsoft"}
    dbp.apply_delta(removed=[delta_file(tmp_path, "d.nt", [(R + "MSFT", DISAMB, R + "Microsoft")])])
    assert alt_hits(dbp, "MSFT") == set()


def label_rows(kb: KnowledgeBase) -> list[tuple[int, int]]:
    out = []
    for t in ("labels", "label_tokens"):
        row = kb.con.execute(f"SELECT count(*), count(DISTINCT ({t})) FROM {t}").fetchone()  # noqa: S608 (fixed names)
        assert row is not None
        out.append((row[0], row[1]))
    return out


def test_reapplying_an_added_delta_changes_nothing(dbp, tmp_path):
    f = delta_file(tmp_path, "a.nt", [(R + "Gates", REDIRECT, R + "Microsoft"),
                                      (R + "Gates", LABEL, "@Gates")])  # fmt: skip
    dbp.apply_delta([f])
    once = label_rows(dbp), labels(dbp)
    dbp.apply_delta([f])
    assert (label_rows(dbp), labels(dbp)) == once
    assert all(n == distinct for n, distinct in once[0])


def test_self_redirect_names_the_page_after_itself(dbp, tmp_path):
    # no special case: the page's own label also becomes its altLabel
    dbp.apply_delta(
        [delta_file(tmp_path, "s.nt", [(R + "Queen_(band)", REDIRECT, R + "Queen_(band)")])]
    )
    assert (R + "Queen_(band)", "Queen") in labels(dbp)


def test_redirect_chains_are_not_followed(dbp, tmp_path):
    # one hop only: the dumps resolve redirects to their final target already
    dbp.apply_delta([delta_file(tmp_path, "c.nt", [(R + "Micro_soft", LABEL, "@Micro soft"),
                                                   (R + "Micro_soft", REDIRECT, R + "MSFT")])])  # fmt: skip
    assert (R + "MSFT", "Micro soft") in labels(dbp)
    assert (R + "Microsoft", "Micro soft") not in labels(dbp)


def test_reopened_kb_keeps_deriving(tmp_path):
    db = tmp_path / "kb.duckdb"
    kb = KnowledgeBase(db, DBPEDIA)
    kb.ingest(dbpedia_files(write_dump(tmp_path / "dump")))
    kb.close()
    kb = KnowledgeBase(db)  # a bare --kb path: the stored config
    assert kb.config.alt_labels_from_redirects
    kb.apply_delta([delta_file(tmp_path, "a.nt", [(R + "Gates", REDIRECT, R + "Microsoft"),
                                                  (R + "Gates", LABEL, "@Gates")])])  # fmt: skip
    assert (R + "Microsoft", "Gates") in labels(kb)
    kb.close()


def test_project_option_reaches_the_kb_config_and_keeps_old_hashes():
    base = {"kb": {"files": ["kg.nt"]}}
    on = {"kb": {"files": ["kg.nt"], "alt_labels_from_redirects": True}}
    off = {"kb": {"files": ["kg.nt"], "alt_labels_from_redirects": False}}
    assert kb_config(resolve_config(on)).alt_labels_from_redirects
    assert not kb_config(resolve_config(base)).alt_labels_from_redirects
    assert config_hash(resolve_config(off)) == config_hash(resolve_config(base))
    assert config_hash(resolve_config(on)) != config_hash(resolve_config(base))
