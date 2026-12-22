"""Incremental refresh of derived artefacts after a delta (issue #12), on examples/toy_kg."""

import json
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from fastapi.testclient import TestClient

from lince.artefacts.refresh import SCRIPT_TYPES_KEPT
from lince.artefacts.types import TypeIndex
from lince.index.dense import DenseIndex
from lince.project.builder import build_project
from lince.project.project import Project, ProjectError
from lince.serving.api import create_app
from tests import marks
from tests.test_kb_delta import wait_job
from tests.test_project import TOY, project, trained  # noqa: F401  (fixtures)

R = "http://example.org/kg/resource/"
P = "http://example.org/kg/prop/"
C = "http://example.org/kg/class/"
LABEL = "http://www.w3.org/2000/01/rdf-schema#label"
ALT = "http://www.w3.org/2004/02/skos/core#altLabel"
TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
DESC = "http://purl.org/dc/terms/description"
CLUB = R + "clube_novo_esporte"
ATHLETE = R + "atleta_caio_novo"
SANTOS = R + "clube_santos_futebol_clube"

DELTA = f"""\
<{CLUB}> <{LABEL}> "Novo Esporte Clube" .
<{CLUB}> <{ALT}> "Novo Esporte" .
<{CLUB}> <{TYPE}> <{C}Clube> .
<{CLUB}> <{DESC}> "Clube de futebol recém fundado, com torcida e elenco jovem." .
<{CLUB}> <{P}sediadoEm> <{R}cidade_santos> .
<{ATHLETE}> <{LABEL}> "Caio Novo" .
<{ATHLETE}> <{TYPE}> <{C}Atleta> .
<{ATHLETE}> <{DESC}> "Atacante do Novo Esporte Clube, revelado nas categorias de base." .
<{ATHLETE}> <{P}atuaPor> <{CLUB}> .
"""

TEXT = "O <entity>Novo Esporte</entity> venceu com gol de <entity>Caio Novo</entity>."


@pytest.fixture
def work(trained, tmp_path):  # noqa: F811
    copy = tmp_path / "p"
    shutil.copytree(trained.root, copy)
    return Project.open(copy)


def apply(proj, text=DELTA, **kw):
    f = proj.root / "delta.nt"
    f.write_text(text, encoding="utf-8")
    kb = proj.kb(read_only=False, load_index=False)
    try:
        return kb.apply_delta([f], **kw)
    finally:
        kb.close()


def ids_of(proj, *uris):
    kb = proj.kb(load_index=False)
    try:
        return kb.ids(uris)
    finally:
        kb.close()


def types_of(proj, e):
    t = TypeIndex.load(proj.path("types"))
    return {t.vocab[i] for i in t.types(e)}


def coarse_of(proj):
    kb = proj.kb(load_index=False)
    try:
        return np.array(kb.coarse_types())
    finally:
        kb.close()


def link(proj, text=TEXT):
    kb = proj.kb()
    try:
        res, _ = proj.disambiguator(kb, "fast").run(marks.doc(text))
        return [r.uri for r in res]
    finally:
        kb.close()


def test_incremental_refresh_matches_a_full_rebuild_where_exact(work, trained, tmp_path):  # noqa: F811
    full = tmp_path / "full"
    shutil.copytree(trained.root, full)
    full = Project.open(full)
    for p in (work, full):
        apply(p)
        assert p.derived_status()["current"] is False
        with pytest.raises(ProjectError, match="refresh"):
            kb = p.kb()
            try:
                p.disambiguator(kb, "fast")
            finally:
                kb.close()

    out = work.refresh(log=lambda _m: None)
    assert out["mode"] == "incremental" and out["touched"] >= 4
    assert full.refresh(full=True, log=lambda _m: None)["mode"] == "full"
    assert work.derived_status()["current"] and full.derived_status()["current"]

    club, ath = ids_of(work, CLUB, ATHLETE)[CLUB], ids_of(work, ATHLETE)[ATHLETE]
    assert ids_of(full, CLUB, ATHLETE) == {CLUB: club, ATHLETE: ath}
    dw, df = DenseIndex.load(work.path("dense")), DenseIndex.load(full.path("dense"))
    for e in (club, ath):  # same text, same encoder: the same row
        assert dw.has[e] and np.array_equal(dw.vectors[e], df.vectors[e])
    assert np.array_equal(coarse_of(work), coarse_of(full))
    assert types_of(work, club) == types_of(full, club) and types_of(work, ath) == types_of(
        full, ath
    )
    assert any(t.endswith("Organizacao") for t in types_of(work, club))
    # FastRP: inductive from neighbours (a rebuild draws new random projections, so only compare shape)
    kw = DenseIndex.load(work.path("kge"))
    for e in (club, ath):
        assert kw.has[e] and abs(np.linalg.norm(kw.vectors[e].astype(np.float32)) - 1) < 1e-2
    nb = DenseIndex.load(work.path("kge")).vectors[ids_of(work, SANTOS)[SANTOS]].astype(np.float32)
    assert (
        float(kw.vectors[club].astype(np.float32) @ nb) > 0.3
    )  # a neighbour-mean is near its neighbours
    assert work.manifest.refresh.mode == "incremental"
    assert full.manifest.refresh is not None
    assert full.manifest.refresh.mode == "full" and full.manifest.refresh.stale_fraction == 0

    # both link the new entities with their own features
    for p in (work, full):
        assert link(p) == [CLUB, ATHLETE]
    kb = work.kb(load_index=False)
    log = kb.refresh_log()
    kb.close()
    assert log and log["version"] == 1 and log["mode"] == "incremental"
    assert set(log["artefacts"]) >= {"dense", "kge", "pagerank", "coarse_types", "fine_types"}


def test_pagerank_of_a_new_node_comes_from_its_in_neighbours(work):
    apply(work)
    work.refresh(log=lambda _m: None)
    pr = np.load(work.path("graph") / "pagerank.npy")
    club, ath = ids_of(work, CLUB, ATHLETE)[CLUB], ids_of(work, ATHLETE)[ATHLETE]
    assert len(pr) > max(club, ath) and pr[club] > pr[ath] > 0  # the athlete links to the club


def test_removals_do_not_leave_features_behind(work):
    apply(work)
    work.refresh(log=lambda _m: None)
    club, ath = ids_of(work, CLUB, ATHLETE)[CLUB], ids_of(work, ATHLETE)[ATHLETE]
    assert DenseIndex.load(work.path("kge")).has[ath]
    kb = work.kb(read_only=False, load_index=False)
    gone = work.root / "gone.nt"
    gone.write_text(
        f'<{ATHLETE}> <{P}atuaPor> <{CLUB}> .\n<{ATHLETE}> <{DESC}> "Atacante do Novo Esporte Clube, revelado nas categorias de base." .\n'
    )
    kb.apply_delta(removed=[gone])
    kb.apply_delta(removed=[], added=[], delete_entities=[CLUB])
    kb.close()
    out = work.refresh(log=lambda _m: None)
    assert out["mode"] == "incremental"
    kw = DenseIndex.load(work.path("kge"))
    dn = DenseIndex.load(work.path("dense"))
    assert not kw.has[ath] and not np.any(
        kw.vectors[ath]
    )  # isolated: no neighbour left to point at
    assert not kw.has[club] and not dn.has[club] and not np.any(dn.vectors[club])
    assert not dn.has[ath]  # its description was removed
    assert coarse_of(work)[club] == 0 and types_of(work, club) == set()
    assert CLUB not in link(work, "<entity>Novo Esporte</entity>")


def test_full_rebuild_is_chosen_when_the_log_has_a_gap_or_drift_is_high(work):
    apply(work)
    out = work.refresh(
        threshold=0.0001, log=lambda _m: None
    )  # 0.0001 of the entities: tiny drift is enough
    assert out["mode"] == "full" and "touched" in out["reason"]
    assert work.derived_status()["stale_fraction"] == 0
    assert work.refresh(log=lambda _m: None)["mode"] == "current"
    # a version without touched rows (written before the log existed) cannot be replayed
    apply(work, f'<{R}x1> <{LABEL}> "Xis Um" .\n')
    kb = work.kb(read_only=False, load_index=False)
    kb.con.execute("DELETE FROM delta_touched WHERE version = 2")
    kb.close()
    out = work.refresh(log=lambda _m: None)
    assert out["mode"] == "full" and out["reason"] == "delta predates the touched log"


def test_online_refresh_refuses_a_catch_up_past_the_threshold(work):
    apply(work)
    apply(work, f'<{R}x1> <{LABEL}> "Xis Um" .\n')
    kb = work.kb(read_only=False, load_index=False)
    app = create_app(kb, writable=True, disambiguator=_Null(), refresher=work.refresher(0.0001))
    with TestClient(app) as c:
        r = c.post("/kb/delta?refresh=true", content=f'<{R}x2> <{LABEL}> "Xis Dois" .\n')
        rec = wait_job(c, r.json()["job_id"])
    kb.close()
    assert rec["status"] == "done" and rec["result"]["version"] == 3
    refresh = rec["result"]["refresh"]
    assert refresh["needs_full"] is True
    assert "of entities touched" in refresh["error"] and "lince refresh --full" in refresh["error"]
    d = Project.open(work.root).describe()["derived"]
    assert d["artefacts_version"] == 0 and d["full_recommended"] is True
    assert "of entities touched" in d["full_required"]
    out = work.refresh(threshold=0.0001, log=lambda _m: None)
    d = Project.open(work.root).derived_status()
    assert out["mode"] == "full" and d["current"] is True and d["full_required"] == ""


def test_a_build_after_deltas_starts_the_stale_count_there(project, tmp_path):  # noqa: F811
    root = tmp_path / "p"
    shutil.copytree(project.root, root)
    proj = Project.open(root)
    many = "".join(f'<{R}novo_{i}> <{LABEL}> "Novo {i}" .\n' for i in range(40))
    apply(proj, many)
    build_project(TOY / "config.yaml", root, log=lambda _m: None)
    proj = Project.open(root)
    res = apply(proj, f'<{R}x1> <{LABEL}> "Xis Um" .\n', refresher=proj.refresher())
    assert res["refresh"].get("mode") == "incremental", res["refresh"]
    proj = Project.open(root)
    assert proj.full_version() == 1
    proj.manifest.refresh = None
    assert proj.full_version() == proj.built_version() == 2


def test_artefacts_newer_than_a_restored_kb_need_a_full_refresh(work, tmp_path):
    saved = tmp_path / "kb-before"
    shutil.copytree(work.root / "kb", saved)
    apply(work)
    assert work.refresh(log=lambda _m: None)["mode"] == "incremental"
    shutil.rmtree(work.root / "kb")
    shutil.copytree(saved, work.root / "kb")
    out = Project.open(work.root).refresh(log=lambda _m: None)
    assert out["mode"] == "full" and out["reason"] == (
        "the artefacts describe version 1, newer than the KB (0)"
    )
    assert Project.open(work.root).derived_status()["artefacts_version"] == 0
    f = work.root / "delta.nt"
    f.write_text(DELTA, encoding="utf-8")
    proj = Project.open(work.root)
    assert proj.manifest.refresh is not None
    proj.manifest.refresh.version = 2
    proj.save()
    kb = proj.kb(read_only=False, load_index=False)
    try:
        res = kb.apply_delta([f], refresher=proj.refresher())
    finally:
        kb.close()
    assert "newer than the KB (1)" in res["refresh"]["error"]


def test_derived_status_reports_staleness_in_info(work):
    assert work.describe()["derived"]["current"] is True
    apply(work)
    d = work.describe()["derived"]
    assert d["kb_version"] == 1 and d["artefacts_version"] == 0 and d["current"] is False
    work.refresh(log=lambda _m: None)
    d = work.describe()["derived"]
    assert d["current"] is True and d["mode"] == "incremental" and d["stale_fraction"] > 0


def test_delta_with_refresh_publishes_rows_in_the_same_version(work):
    kb = work.kb(read_only=True)
    app = create_app(kb, disambiguator=work.disambiguator(kb, "fast"), refresher=work.refresher())
    kb.follow()
    with TestClient(app) as c:
        r = c.post(
            "/kb/delta?refresh=true&batch_id=r1",
            content=DELTA,
            headers={"content-type": "text/plain"},
        )
        rec = wait_job(c, r.json()["job_id"])
        assert rec["status"] == "done", rec
        assert rec["result"]["refresh"]["mode"] == "incremental"
        out = c.post("/disambiguate", json=marks.body(TEXT)).json()
        assert out["kb_version"] == 1
        assert [e["entity"] for e in out["entities"]] == [CLUB, ATHLETE]
        club = ids_of(work, CLUB)[CLUB]
        dense = DenseIndex.load(work.path("dense"))
        assert dense.has[club] and np.linalg.norm(dense.vectors[club].astype(np.float32)) > 0.99
        # a delta that touches nothing still records the refresh
        r = c.post("/kb/delta?refresh=true", content="", headers={"content-type": "text/plain"})
        rec = wait_job(c, r.json()["job_id"])
        assert rec["status"] == "done", rec
    kb.close()
    assert Project.open(work.root).derived_status()["current"] is True
    app = create_app(
        work.kb(read_only=False, load_index=False), writable=True, disambiguator=_Null()
    )
    with TestClient(app) as c:
        assert c.post("/kb/delta?refresh=true", content=DELTA).status_code == 400


class _Null:
    def warm(self):
        pass


WORKER = textwrap.dedent(
    """
    import json, sys
    import numpy as np
    from lince.index.dense import DenseIndex
    from lince.core.document import Document
    from lince.project.project import Project

    proj = Project.open(sys.argv[1])
    kb = proj.kb(read_only=True)
    dis = proj.disambiguator(kb, "fast")
    dis.warm()
    kb.follow()
    print("ready", flush=True)
    club = int(sys.stdin.readline())
    kb.refresh()
    body = json.loads(sys.argv[2])
    offsets = [(m["start"], m["end"]) for m in body["mentions"]]
    res, _ = dis.run(Document.from_offsets(body["text"], offsets))
    d, k = DenseIndex.load(proj.path("dense")), DenseIndex.load(proj.path("kge"))
    print(json.dumps({
        "version": kb.version,
        "linked": [r.uri for r in res],
        "dense": bool(d.has[club]),
        "kge": bool(k.has[club]),
        "coarse": int(kb.coarse_types()[club]),
    }), flush=True)
    """
)


def test_every_worker_sees_the_refreshed_rows(work):
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", WORKER, str(work.root), json.dumps(marks.body(TEXT))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    try:
        for p in procs:
            assert p.stdout is not None
            assert p.stdout.readline().strip() == "ready"
        kb = work.kb(read_only=False, load_index=False, lock_timeout=10)
        f = work.root / "delta.nt"
        f.write_text(DELTA, encoding="utf-8")
        res = kb.apply_delta([f], refresher=work.refresher())
        assert res["refresh"]["mode"] == "incremental"
        club = kb.ids([CLUB])[CLUB]
        kb.close()
        for p in procs:
            out, _ = p.communicate(f"{club}\n", timeout=120)
            got = json.loads(out.strip().splitlines()[-1])
            assert got["version"] == 1 and got["linked"] == [CLUB, ATHLETE]
            assert got["dense"] and got["kge"] and got["coarse"] > 0
    finally:
        for p in procs:
            p.kill()
            p.wait()
    # the record carries the rows; without them the workers would have indexed past the arrays
    rec = json.loads((work.root / "kb" / "kb.duckdb.deltas" / "v00000001.json").read_text())
    assert rec["artefacts"]["n"] > club


def _fine_rows(proj):
    t = TypeIndex.load(proj.path("types"))
    return [t.indices[t.indptr[e] : t.indptr[e + 1]].tolist() for e in range(len(t.indptr) - 1)]


def _refresh_fine(proj):
    assert proj.refresh(log=lambda _m: None)["mode"] == "incremental"
    kb = proj.kb(load_index=False)
    log = kb.refresh_log()
    kb.close()
    return log["artefacts"]["fine_types"]["rows"]


def _changed(before, after):
    return {e: after[e] for e in range(len(before)) if after[e] != before[e]}


def test_refreshing_one_instance_keeps_the_other_fine_type_rows(work):
    before = _fine_rows(work)
    assert sum(bool(r) for r in before) > 1
    apply(work, f'<{SANTOS}> <{ALT}> "Peixe" .\n')
    assert _refresh_fine(work) == 0
    assert _fine_rows(work)[: len(before)] == before


def test_removed_type_and_deleted_entity_publish_only_their_empty_rows(work):
    santos, palmeiras = (
        ids_of(work, SANTOS)[SANTOS],
        ids_of(work, R + "clube_palmeiras")[R + "clube_palmeiras"],
    )
    before = _fine_rows(work)
    assert before[santos] and before[palmeiras]
    kb = work.kb(read_only=False, load_index=False)
    gone = work.root / "gone.nt"
    gone.write_text(f"<{SANTOS}> <{TYPE}> <{C}Clube> .\n")
    kb.apply_delta(removed=[gone])
    kb.close()
    assert _refresh_fine(work) == 1
    assert _changed(before, _fine_rows(work)) == {santos: []}
    kb = work.kb(read_only=False, load_index=False)
    kb.apply_delta(delete_entities=[R + "clube_palmeiras"])
    kb.close()
    assert _refresh_fine(work) == 1
    assert _changed(before, _fine_rows(work)) == {santos: [], palmeiras: []}


def test_touching_a_class_recomputes_its_instances(work):
    from lince.artefacts.types import fine_type_rows

    vocab = TypeIndex.load(work.path("types")).vocab
    pessoa = vocab.index(C + "Pessoa")
    clube, santos = ids_of(work, C + "Clube")[C + "Clube"], ids_of(work, SANTOS)[SANTOS]
    kb = work.kb(load_index=False)
    try:
        assert fine_type_rows(kb, vocab, ids=[santos]).csr is None
        assert fine_type_rows(kb, vocab, ids=[clube]).csr is not None
    finally:
        kb.close()
    before = _fine_rows(work)
    clubs = {e for e, r in enumerate(before) if C + "Clube" in {vocab[i] for i in r}}
    assert santos in clubs and len(clubs) > 1
    apply(work, f"<{C}Clube> <{TYPE}> <{C}Pessoa> .\n")  # how a subclass fact is stored
    assert _refresh_fine(work) == len(clubs)
    changed = _changed(before, _fine_rows(work))
    assert set(changed) == clubs
    assert all(r == sorted({*before[e], pessoa}) for e, r in changed.items())


SUBCLASS = "http://www.w3.org/2000/01/rdf-schema#subClassOf"


def _types_table(proj, uri):
    kb = proj.kb(load_index=False)
    try:
        return {
            r[0]
            for r in kb.con.execute(
                "SELECT t.type FROM types t JOIN entities e ON e.id = t.entity WHERE e.uri = ?",
                [uri],
            ).fetchall()
        }
    finally:
        kb.close()


def test_a_subclass_delta_is_stored_as_a_type_fact_like_ingest(work):
    vocab = TypeIndex.load(work.path("types")).vocab
    pessoa, org = vocab.index(C + "Pessoa"), vocab.index(C + "Organizacao")
    assert _types_table(work, C + "Clube") == {C + "Organizacao"}
    before = _fine_rows(work)
    clubs = {e for e, r in enumerate(before) if C + "Clube" in {vocab[i] for i in r}}
    assert len(clubs) > 1 and all(org in before[e] for e in clubs)

    apply(work, f"<{C}Clube> <{SUBCLASS}> <{C}Pessoa> .\n")
    assert _types_table(work, C + "Clube") == {C + "Organizacao", C + "Pessoa"}
    assert _refresh_fine(work) == len(clubs)
    assert all(pessoa in _fine_rows(work)[e] for e in clubs)

    kb = work.kb(read_only=False, load_index=False)
    gone = work.root / "gone.nt"
    gone.write_text(f"<{C}Clube> <{SUBCLASS}> <{C}Organizacao> .\n")
    kb.apply_delta(removed=[gone])
    kb.close()
    assert _types_table(work, C + "Clube") == {C + "Pessoa"}
    assert _refresh_fine(work) == len(clubs)
    after = _fine_rows(work)
    assert all(org not in after[e] and pessoa in after[e] for e in clubs)


def _labels(proj, uri):
    kb = proj.kb(load_index=False)
    try:
        return {
            r[0]
            for r in kb.con.execute(
                "SELECT l.label FROM labels l JOIN entities e ON e.id = l.entity WHERE e.uri = ?",
                [uri],
            ).fetchall()
        }
    finally:
        kb.close()


def test_a_delta_keeps_only_labels_in_the_project_language(work):
    apply(work, f'<{SANTOS}> <{LABEL}> "Santos FC"@en .\n<{SANTOS}> <{ALT}> "Alvinegro"@pt-BR .\n')
    labels = _labels(work, SANTOS)
    assert "Alvinegro" in labels and "Santos FC" not in labels


def test_removing_a_label_in_another_language_keeps_the_stored_one(work):
    gone = work.root / "gone.nt"
    gone.write_text(f'<{SANTOS}> <{LABEL}> "Santos Futebol Clube"@en .\n')
    kb = work.kb(read_only=False, load_index=False)
    kb.apply_delta(removed=[gone])
    kb.close()
    assert "Santos Futebol Clube" in _labels(work, SANTOS)
    gone.write_text(f'<{SANTOS}> <{LABEL}> "Santos Futebol Clube"@pt .\n')
    kb = work.kb(read_only=False, load_index=False)
    kb.apply_delta(removed=[gone])
    kb.close()
    assert "Santos Futebol Clube" not in _labels(work, SANTOS)


def test_a_bare_kb_path_gets_the_mapping_the_kb_was_built_with(work, capsys):
    from lince.cli.main import main

    add = work.root / "sub.nt"
    add.write_text(f"<{C}Clube> <{SUBCLASS}> <{C}Pessoa> .\n")
    main(["--kb", str(work.kb_path), "delta", "--add", str(add)])
    assert json.loads(capsys.readouterr().out)["added_triples"] == 1
    assert _types_table(work, C + "Clube") == {C + "Organizacao", C + "Pessoa"}


def _script_index(proj):
    """Rewrite the project's fine types the way ``scripts/build_types.py`` builds Wikidata5M's: bare
    class ids and ancestors from a parent map outside the KB (ReFinED's P279 LMDB there)."""
    from lince.artefacts.types import ancestor_closure, build_vocab

    kb = proj.kb(load_index=False)
    try:
        n = kb.n_entities()
        rows = kb.con.execute("SELECT entity, replace(type, ?, '') FROM types", [C]).fetchall()
    finally:
        kb.close()
    classes = {c for _, c in rows}
    closure = ancestor_closure({c: ["Q_ancestor"] for c in classes}, classes)
    vocab, indptr, indices = build_vocab(rows, closure, n, min_count=1, max_frac=1.0)
    t = proj.path("types")
    (t / "vocab.json").write_text(json.dumps(vocab))
    np.save(t / "indptr.npy", indptr)
    np.save(t / "indices.npy", indices)
    card = {"vocab": len(vocab), "source": {"P31": "KB types table", "P279": "subclasses.lmdb"}}
    (t / "card.json").write_text(json.dumps(card))
    assert "Q_ancestor" in vocab and "Clube" in vocab
    return vocab


def test_refresh_keeps_the_rows_of_a_script_built_fine_type_index(work):
    vocab = _script_index(work)
    santos = ids_of(work, SANTOS)[SANTOS]
    before = _fine_rows(work)
    assert {vocab[i] for i in before[santos]} >= {"Clube", "Q_ancestor"}
    apply(work, f'<{SANTOS}> <{ALT}> "Peixe" .\n')
    assert _refresh_fine(work) == 0
    assert _fine_rows(work)[: len(before)] == before
    assert TypeIndex.load(work.path("types")).vocab == vocab
    kb = work.kb(load_index=False)
    info = kb.refresh_log()["artefacts"]["fine_types"]
    kb.close()
    assert info == {"rows": 0, "stale": 1, "status": SCRIPT_TYPES_KEPT}


def test_full_refresh_keeps_a_script_built_fine_type_index(work):
    vocab = _script_index(work)
    before = _fine_rows(work)
    apply(work, f'<{SANTOS}> <{ALT}> "Peixe" .\n')
    out = work.refresh(full=True, log=lambda _m: None)
    assert out["mode"] == "full"
    assert out["artefacts"]["fine_types"] == {"rows": 0, "stale": 1, "status": SCRIPT_TYPES_KEPT}
    assert TypeIndex.load(work.path("types")).vocab == vocab
    assert _fine_rows(work)[: len(before)] == before


def test_only_a_card_naming_a_p279_source_marks_a_script_built_index(work, tmp_path):
    from lince.artefacts.types import built_by_script

    assert not built_by_script(tmp_path / "missing")
    assert not built_by_script(work.path("types"))
    _script_index(work)
    assert built_by_script(work.path("types"))


def test_build_keeps_a_script_built_fine_type_index(work):
    vocab = _script_index(work)
    before = _fine_rows(work)
    apply(work, f'<{SANTOS}> <{ALT}> "Peixe" .\n')  # the KB fingerprint no longer matches
    _, steps = build_project(
        TOY / "config.yaml", work.root, only=["fine_types"], log=lambda _m: None
    )
    step = next(s for s in steps if s.name == "fine_types")
    assert step.status == "skipped" and step.detail.startswith(SCRIPT_TYPES_KEPT)
    assert TypeIndex.load(work.path("types")).vocab == vocab
    assert _fine_rows(work) == before
