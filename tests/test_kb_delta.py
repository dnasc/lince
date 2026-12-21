"""Inline deltas, batch ids, jobs, and followers in other processes (issue #3)."""

import socket
import subprocess
import sys
import textwrap
import time

import duckdb
import pytest
from fastapi.testclient import TestClient

from lince.kb.store import KnowledgeBase
from lince.serving.api import create_app
from lince.serving.deltas import spec_from_ops
from tests.test_kb import ALT, BASE, LABEL, O, R, nt


def make_kb(tmp_path, index=True) -> KnowledgeBase:
    f = tmp_path / "base.nt"
    f.write_text(nt(BASE), encoding="utf-8")
    kb = KnowledgeBase(tmp_path / "kb.duckdb")
    kb.ingest([f])
    if index:
        kb.load_index()
    return kb


def wait_job(client, job_id, timeout=20.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rec = client.get(f"/kb/jobs/{job_id}").json()
        if rec["status"] in ("done", "failed"):
            return rec
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def link(client, text) -> dict:
    r = client.post("/disambiguate", json={"text": text}).json()
    return {e["namedEntity"]: e["disambiguatedURL"] for e in r["entities"]}


NEW = R + "Hamburg"
NEW_NT = f'<{NEW}> <{LABEL}> "Hamburg"@en .\n<{NEW}> <{O}country> <{R}Germany> .\n'


@pytest.fixture
def client(tmp_path):
    kb = make_kb(tmp_path)
    with TestClient(create_app(kb)) as c:
        c.kb = kb  # type: ignore[attr-defined]
        yield c
    kb.close()


def test_inline_ntriples_is_a_202_job(client):
    assert link(client, "<entity>Hamburg</entity>") == {"Hamburg": None}
    r = client.post(
        "/kb/delta?batch_id=b1&note=hh", content=NEW_NT, headers={"content-type": "text/plain"}
    )
    assert r.status_code == 202 and r.headers["location"] == f"/kb/jobs/{r.json()['job_id']}"
    rec = wait_job(client, r.json()["job_id"])
    assert rec["status"] == "done" and rec["result"]["version"] == 1
    assert rec["result"]["added_edges"] == 1 and rec["batch_id"] == "b1"
    assert link(client, "<entity>Hamburg</entity>") == {"Hamburg": NEW}
    assert client.get("/kb/stats").json()["version"] == 1


def test_json_ops_add_remove_delete_entity(client):
    ops = [
        {"op": "add", "s": NEW, "p": LABEL, "literal": "Hamburg", "lang": "en"},
        {"op": "add", "s": NEW, "p": ALT, "literal": 'Hansestadt "Hamburg"'},
        {"op": "add", "s": NEW, "p": O + "country", "o": R + "Germany"},
    ]
    r = client.post("/kb/delta", json={"ops": ops, "batch_id": "a"})
    assert r.status_code == 202
    assert wait_job(client, r.json()["job_id"])["status"] == "done"
    assert link(client, '<entity>Hansestadt "Hamburg"</entity>') == {'Hansestadt "Hamburg"': NEW}

    r = client.post(
        "/kb/delta",
        json={"ops": [{"op": "remove", "s": NEW, "p": ALT, "literal": 'Hansestadt "Hamburg"'}]},
    )
    assert wait_job(client, r.json()["job_id"])["status"] == "done"
    assert link(client, '<entity>Hansestadt "Hamburg"</entity>') == {'Hansestadt "Hamburg"': None}

    # Berlin is the object of Merkel's residence, the subject of its country and label rows,
    # and the target of a redirect-like disambiguation page
    g0 = client.kb.graph  # type: ignore[attr-defined]
    r = client.post("/kb/delta", json={"ops": [{"op": "delete_entity", "entity": R + "Berlin"}]})
    rec = wait_job(client, r.json()["job_id"])
    assert rec["status"] == "done", rec.get("error")
    assert rec["result"]["removed_edges"] >= 2
    con = client.kb.con  # type: ignore[attr-defined]
    ids = client.kb.ids([R + "Berlin"])  # type: ignore[attr-defined]
    b = ids[R + "Berlin"]
    for sql in (
        "SELECT count(*) FROM edges WHERE src = ? OR dst = ?",
        "SELECT count(*) FROM labels WHERE entity = ? OR entity = ?",
        "SELECT count(*) FROM types WHERE entity = ? OR entity = ?",
        "SELECT count(*) FROM disamb WHERE entity = ? OR target = ?",
    ):
        assert con.execute(sql, [b, b]).fetchone()[0] == 0, sql
    assert link(client, "<entity>Berlin</entity>")["Berlin"] != R + "Berlin"
    assert g0.version < client.kb.graph.version  # type: ignore[attr-defined]


def test_batch_id_is_idempotent_and_logged(client):
    body = {
        "ops": [{"op": "add", "s": NEW, "p": LABEL, "literal": "Hamburg", "lang": "en"}],
        "batch_id": "once",
    }
    first = wait_job(client, client.post("/kb/delta", json=body).json()["job_id"])
    again = wait_job(client, client.post("/kb/delta", json=body).json()["job_id"])
    assert first["result"]["version"] == again["result"]["version"] == 1
    assert first["result"]["duplicate"] is False and again["result"]["duplicate"] is True
    assert client.get("/kb/stats").json()["version"] == 1
    rows = client.kb.con.execute(
        "SELECT version, batch_id FROM versions ORDER BY version"
    ).fetchall()  # type: ignore[attr-defined]
    assert rows == [(0, None), (1, "once")]


def test_job_failure_and_validation(client):
    r = client.post("/kb/delta", json={"added": ["/no/such/file.nt"], "async": True})
    assert r.status_code == 202
    rec = wait_job(client, r.json()["job_id"])
    assert rec["status"] == "failed" and "no/such/file.nt" in rec["error"]
    assert client.get("/kb/stats").json()["version"] == 0  # rolled back, nothing published
    assert client.get("/kb/jobs/0123456789abcdef").status_code == 404
    assert client.get("/kb/jobs/..%2Fx").status_code == 404
    for bad in (
        {"ops": [{"op": "frob"}]},
        {"ops": [{"op": "add", "s": NEW, "p": LABEL}]},
        {"ops": [{"op": "delete_entity", "entity": "has space"}]},
        {"ops": "nope"},
    ):
        assert client.post("/kb/delta", json=bad).status_code == 400, bad
    assert (
        client.post(
            "/kb/delta", content=b"\xff", headers={"content-type": "text/plain"}
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/kb/delta?mode=zap", content="x", headers={"content-type": "text/plain"}
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/kb/delta", content="[]", headers={"content-type": "application/json"}
        ).status_code
        == 400
    )


def test_path_form_is_still_synchronous(client, tmp_path):
    f = tmp_path / "add.nt"
    f.write_text(NEW_NT, encoding="utf-8")
    r = client.post("/kb/delta", json={"added": [str(f)], "note": "paths"})
    assert r.status_code == 200 and r.json()["version"] == 1
    assert client.post("/kb/delta", json={"added": ["/no/such.nt"]}).status_code == 500
    r = client.post(
        "/kb/delta?mode=remove", content=NEW_NT, headers={"content-type": "application/n-triples"}
    )
    assert wait_job(client, r.json()["job_id"])["status"] == "done"
    assert link(client, "<entity>Hamburg</entity>") == {"Hamburg": None}


def test_old_kb_file_gets_the_batch_id_column(tmp_path):
    path = tmp_path / "old.duckdb"
    con = duckdb.connect(str(path))
    con.execute(
        "CREATE TABLE versions (version INTEGER, created TIMESTAMP, added BIGINT, removed BIGINT, note VARCHAR)"
    )
    con.execute("INSERT INTO versions VALUES (0, now(), 1, 0, 'old')")
    con.close()
    kb = KnowledgeBase(path)
    cols = [r[0] for r in kb.con.execute("DESCRIBE versions").fetchall()]
    assert cols[-2:] == ["batch_id", "refreshed"]
    assert kb.con.execute("SELECT batch_id FROM versions").fetchall() == [(None,)]
    kb.close()
    KnowledgeBase(path, read_only=True).close()  # idempotent, and read-only opens still work


def test_spec_from_ops_orders_nothing_but_collects():
    spec = spec_from_ops(
        {
            "ops": [
                {"op": "delete_entity", "entity": NEW},
                {"op": "add", "s": NEW, "p": LABEL, "literal": "é\n"},
            ]
        }
    )
    assert spec.delete_entities == [NEW] and '"é\\n"' in spec.added_nt


def test_follower_replays_delta_and_refuses_compaction(tmp_path):
    kb = make_kb(tmp_path)
    kb.close()
    kb = KnowledgeBase(tmp_path / "kb.duckdb", read_only=True)
    kb.load_index()
    app = create_app(kb, writable=True)
    kb.follow()
    with TestClient(app) as c:
        assert c.get("/kb/stats").json()["version"] == 0
        r = c.post("/kb/delta", content=NEW_NT, headers={"content-type": "text/plain"})
        assert wait_job(c, r.json()["job_id"])["status"] == "done"
        assert c.get("/kb/stats").json()["version"] == 1
        assert link(c, "<entity>Hamburg</entity>") == {"Hamburg": NEW}
        assert c.post("/kb/compact").status_code == 409
        # a record pruned or lost: the follower reloads from DuckDB instead of diverging
        kb2 = KnowledgeBase(tmp_path / "kb.duckdb")
        kb2.apply_delta(
            removed=[], added=[_nt_file(tmp_path, f'<{R}Kiel> <{LABEL}> "Kiel"@en .\n')]
        )
        kb2.close()
        (tmp_path / "kb.duckdb.deltas" / "v00000002.json").unlink()
        assert c.get("/kb/stats").json()["version"] == 2
        assert link(c, "<entity>Kiel</entity>") == {"Kiel": R + "Kiel"}
    kb.close()


def test_artefact_hooks_are_injected(tmp_path):
    """Writer and follower hand a record's patch to ``on_patch``; a lost record calls ``on_reset``."""
    make_kb(tmp_path).close()
    path = tmp_path / "kb.duckdb"
    seen = []

    def hooks(who):
        return {
            "on_patch": lambda kb, patch: seen.append((who, "patch", patch["n"])),
            "on_reset": lambda kb: seen.append((who, "reset", kb.version)),
        }

    follower = KnowledgeBase(path, read_only=True, **hooks("follower"))
    follower.load_index()
    follower.follow()
    writer = KnowledgeBase(path, **hooks("writer"))
    out = writer.apply_delta(
        added=[_nt_file(tmp_path, NEW_NT)],
        refresher=lambda kb, version, n, touched: ({"n": n}, {"touched": len(touched)}),
    )
    n = writer.n_entities()
    assert out["refresh"] == {"touched": 2} and (writer.refresh_log() or {})["touched"] == 2
    assert follower.refresh() and follower.version == 1
    assert seen == [("writer", "patch", n), ("follower", "patch", n)]

    def failing(kb, version, n, touched):
        raise ValueError("boom")

    out = writer.apply_delta(
        added=[_nt_file(tmp_path, f'<{R}Kiel> <{LABEL}> "Kiel"@en .\n')], refresher=failing
    )
    assert out["refresh"] == {"error": "ValueError: boom"}
    writer.close()
    (tmp_path / "kb.duckdb.deltas" / "v00000002.json").unlink()
    assert follower.refresh() and follower.version == 2
    assert seen[2:] == [("follower", "reset", 2)]
    assert not follower.refresh()
    follower.close()


def test_truncate_description_prefers_a_word_boundary():
    from lince.core.text import truncate_description

    assert truncate_description("short") == "short"
    assert truncate_description("alpha beta gamma", max_chars=12) == "alpha beta"
    assert truncate_description("alpha beta gamma", max_chars=11) == "alpha beta"
    assert truncate_description("abcdefghijklmnop", max_chars=8) == "abcdefgh"


def _nt_file(tmp_path, text):
    f = tmp_path / f"extra{time.monotonic_ns()}.nt"
    f.write_text(text, encoding="utf-8")
    return f


FOLLOWER = textwrap.dedent(
    """
    import sys
    from lince.ranking.disambiguate import Disambiguator, Settings
    from lince.kb.store import KnowledgeBase
    from lince.core.document import Document

    kb = KnowledgeBase(sys.argv[1], read_only=True)
    kb.load_index()
    d = Disambiguator(kb, Settings())
    kb.follow()
    print("ready", kb.version, flush=True)
    sys.stdin.readline()
    kb.refresh()
    res, _ = d.run(Document.from_annotated("<entity>Hamburg</entity>"))
    print("seen", kb.version, res[0].uri, flush=True)
    """
)


def test_other_process_sees_the_new_version(tmp_path):
    make_kb(tmp_path).close()
    path = str(tmp_path / "kb.duckdb")
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", FOLLOWER, path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    try:
        for p in procs:
            assert p.stdout is not None
            assert p.stdout.readline().split() == ["ready", "0"]
        # both readers are up and hold no DuckDB lock, so a writer can open the file
        w = KnowledgeBase(path, lock_timeout=5)
        w.apply_delta(added=[_nt_file(tmp_path, NEW_NT)], batch_id="x")
        w.close()
        for p in procs:
            out, _ = p.communicate("go\n", timeout=60)
            assert out.split() == ["seen", "1", NEW]
    finally:
        for p in procs:
            p.kill()
            p.wait()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_multi_worker_server_serves_new_version_from_every_worker(tmp_path):
    make_kb(tmp_path, index=False).close()
    port = free_port()
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "lince.cli.main",
            "--kb",
            str(tmp_path / "kb.duckdb"),
            "serve",
            "--workers",
            "3",
            "--writable",
            "--port",
            str(port),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    import httpx

    try:
        deadline = time.monotonic() + 90
        while True:
            try:
                if httpx.get(f"{base}/kb/stats", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            assert time.monotonic() < deadline and server.poll() is None, "server did not start"
            time.sleep(0.2)
        r = httpx.post(
            f"{base}/kb/delta?batch_id=mw", content=NEW_NT, headers={"content-type": "text/plain"}
        )
        assert r.status_code == 202
        job = r.json()["job_id"]
        rec: dict = {}
        for _ in range(200):
            rec = httpx.get(f"{base}/kb/jobs/{job}").json()
            if rec["status"] in ("done", "failed"):
                break
            time.sleep(0.1)
        assert rec["status"] == "done", rec
        # fresh connections spread over the workers; every one must answer with version 1
        for _ in range(30):
            with httpx.Client() as c:
                assert c.get(f"{base}/kb/stats").json()["version"] == 1
                out = c.post(
                    f"{base}/disambiguate", json={"text": "<entity>Hamburg</entity>"}
                ).json()
                assert out["entities"][0]["disambiguatedURL"] == NEW and out["kb_version"] == 1
        offset_doc = {"text": "🙂 Hamburg", "mentions": [{"start": 2, "end": 9}]}
        batch = httpx.post(
            f"{base}/disambiguate/batch", json={"documents": [offset_doc]}, timeout=5
        )
        batch.raise_for_status()
        assert batch.json()["kb_version"] == 1
        entity = batch.json()["results"][0]["entities"][0]
        assert (entity["disambiguatedURL"], entity["start"], entity["offset"]) == (NEW, 2, 7)
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def _rows(kb, sql):
    return {tuple(r) for r in kb.con.execute(sql).fetchall()}


def test_delta_applies_the_ingest_predicate_mapping(tmp_path):
    from lince.kb.adapters import WIKIDATA
    from lince.kb.mapping import PredicateMap
    from lince.kb.schema import Config

    x = "http://x.org/"
    cfg = Config(
        node_type=R,
        edge_type=O,
        predicates=PredicateMap(
            label=(x + "name",),
            alias=(x + "nick",),
            type=(x + "isa",),
            subclass=(x + "sub",),
            redirect=(x + "redir",),
            disambiguation=(x + "dis",),
            exclude=(O + "junk",),
            language="en",
        ),
    )
    kb = make_kb(tmp_path, index=False)
    kb.close()
    kb = KnowledgeBase(tmp_path / "kb.duckdb", cfg)
    add = tmp_path / "add.nt"
    add.write_text(
        f'<{R}Kiel> <{x}name> "Kiel"@en .\n'
        f'<{R}Kiel> <{x}name> "Kil"@de .\n'
        f'<{R}Kiel> <{x}nick> "Sprotten"@en-GB .\n'
        f"<{R}Kiel> <{x}name> <{R}Kiel_label> .\n"
        f"<{R}Kiel> <{x}isa> <{O}Place> .\n"
        f"<{O}Place> <{x}sub> <{O}Location> .\n"
        f"<{R}Kiel_(city)> <{x}redir> <{R}Kiel> .\n"
        f"<{R}Kiel_(dis)> <{x}dis> <{R}Kiel> .\n"
        f"<{R}Kiel> <{O}junk> <{R}Germany> .\n"
        f'<{R}Kiel> <{O}population> "246000" .\n'
        f"<{R}Kiel> <{O}country> <{R}Germany> .\n",
        encoding="utf-8",
    )
    kb.apply_delta([add])
    kiel = kb.ids([R + "Kiel"])[R + "Kiel"]
    assert _rows(kb, f"SELECT kind, label FROM labels WHERE entity = {kiel}") == {
        (0, "Kiel"),
        (1, "Sprotten"),
    }
    assert _rows(
        kb,
        "SELECT e.uri, t.type FROM types t JOIN entities e ON e.id = t.entity "
        f"WHERE e.uri IN ('{R}Kiel', '{O}Place')",
    ) == {(R + "Kiel", O + "Place"), (O + "Place", O + "Location")}
    assert _rows(kb, f"SELECT dst FROM redirects WHERE dst = {kiel}") == {(kiel,)}
    assert _rows(kb, f"SELECT target FROM disamb WHERE target = {kiel}") == {(kiel,)}
    assert _rows(
        kb, f"SELECT p.uri FROM edges e JOIN predicates p ON p.id = e.pred WHERE e.src = {kiel}"
    ) == {(O + "country",)}
    assert not kb.ids([R + "Kiel_label"])

    gone = tmp_path / "gone.nt"
    gone.write_text(
        f'<{R}Kiel> <{x}name> "Kiel"@en .\n<{O}Place> <{x}sub> <{O}Location> .\n', encoding="utf-8"
    )
    kb.apply_delta(removed=[gone])
    assert _rows(kb, f"SELECT kind, label FROM labels WHERE entity = {kiel}") == {(1, "Sprotten")}
    assert not _rows(
        kb, f"SELECT 1 FROM types t JOIN entities e ON e.id = t.entity WHERE e.uri = '{O}Place'"
    )
    kb.close()

    wd = WIKIDATA.node_type
    wkb = KnowledgeBase(tmp_path / "wd.duckdb", WIKIDATA)
    base = tmp_path / "wd.nt"
    base.write_text(f'<{wd}Q1> <{LABEL}> "one" .\n<{wd}Q5> <{LABEL}> "human" .\n', encoding="utf-8")
    wkb.ingest([base])
    p31 = tmp_path / "p31.nt"
    p31.write_text(f"<{wd}Q1> <{WIKIDATA.edge_type}P31> <{wd}Q5> .\n", encoding="utf-8")
    assert wkb.apply_delta([p31])["added_edges"] == 0
    assert _rows(wkb, "SELECT type FROM types") == {(wd + "Q5",)}
    wkb.close()


def test_a_kb_opened_with_the_default_config_reads_the_ingested_one(tmp_path):
    from lince.kb.adapters import WIKIDATA
    from lince.kb.schema import Config

    wd = WIKIDATA.node_type
    f = tmp_path / "wd.nt"
    f.write_text(f'<{wd}Q1> <{LABEL}> "one" .\n', encoding="utf-8")
    kb = KnowledgeBase(tmp_path / "wd.duckdb", WIKIDATA)
    kb.ingest([f])
    kb.close()
    kb = KnowledgeBase(tmp_path / "wd.duckdb", read_only=True)
    assert kb.config == WIKIDATA
    kb.close()
    kb = make_kb(tmp_path, index=False)
    assert kb.config == Config()
    kb.con.execute("DROP TABLE kb_meta")  # a KB ingested before the table existed
    kb.close()
    kb = KnowledgeBase(tmp_path / "kb.duckdb", read_only=True)
    assert kb.config == Config()
    kb.close()


CRASH_BEFORE_PUBLISH = textwrap.dedent(
    """
    import os, sys
    from lince.kb import versions
    from lince.kb.store import KnowledgeBase

    versions.publish = lambda *a, **kw: os._exit(73)
    KnowledgeBase(sys.argv[1]).apply_delta(added=[sys.argv[2]], batch_id="crashed")
    """
)


def _follower(tmp_path) -> KnowledgeBase:
    kb = KnowledgeBase(tmp_path / "kb.duckdb", read_only=True)
    kb.load_index()
    kb.follow()
    return kb


def _sees_hamburg(kb) -> bool:
    return bool(kb.search_exact(["Hamburg"], 0)[0])


def test_a_writer_that_dies_between_commit_and_publish_is_repaired_on_restart(tmp_path):
    make_kb(tmp_path).close()
    follower = _follower(tmp_path)
    delta = _nt_file(tmp_path, NEW_NT)
    crashed = subprocess.run(
        [sys.executable, "-c", CRASH_BEFORE_PUBLISH, str(tmp_path / "kb.duckdb"), str(delta)]
    )
    assert crashed.returncode == 73
    assert not follower.refresh() and follower.version == 0
    KnowledgeBase(tmp_path / "kb.duckdb").close()  # restart: no new delta, no retry
    assert follower.refresh() and follower.version == 1 and _sees_hamburg(follower)
    follower.close()


def test_a_failed_publication_reports_the_commit_and_a_retry_publishes_it(tmp_path, monkeypatch):
    from lince.kb import versions
    from lince.serving.deltas import DeltaJobs, DeltaSpec

    writer = make_kb(tmp_path)
    publish = versions.publish

    def disk_full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(versions, "publish", disk_full)
    jobs = DeltaJobs(writer)
    try:
        rec = jobs.run(DeltaSpec(added_nt=NEW_NT, batch_id="b1"))
    finally:
        jobs.close()
    # committed, so not "failed": a failed job promises an unchanged KB
    assert rec["status"] == "done" and writer.version == 1
    assert rec["result"]["published"] is False
    assert "No space left" in rec["result"]["publish_error"]
    assert versions.head(writer.delta_dir) < 1
    monkeypatch.setattr(versions, "publish", publish)
    assert writer.apply_delta(batch_id="b1")["duplicate"]
    assert versions.head(writer.delta_dir) == 1
    writer.close()


@pytest.mark.parametrize(
    "body",
    [
        {"added": None},
        {"added": True},
        {"removed": 1},
        {"added": "/one/path.nt"},
        {"added": ["/ok.nt", 3]},
        {"added": [], "batch_id": 7},
    ],
    ids=["added-null", "added-true", "removed-int", "added-str", "added-int-item", "batch-id-int"],
)
def test_malformed_path_form_is_400_without_a_job(client, body):
    r = client.post("/kb/delta", json=body)
    assert r.status_code == 400, r.text
    jobs = client.kb.delta_dir / "jobs"
    assert not jobs.exists() or not any(jobs.glob("*.json"))
    assert client.get("/kb/stats").json()["version"] == 0
