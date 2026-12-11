from fastapi.testclient import TestClient

from lince.kb.store import KnowledgeBase
from lince.serving.api import create_app
from tests.test_kb import BASE, R, nt


def test_api_roundtrip(tmp_path):
    f = tmp_path / "base.nt"
    f.write_text(nt(BASE), encoding="utf-8")
    kb = KnowledgeBase(tmp_path / "kb.duckdb")
    kb.ingest([f])
    client = TestClient(create_app(kb))
    text = "<entity>Angela Merkel</entity> lives in <entity>Berlin</entity>."
    r = client.post("/disambiguate", json={"text": text})
    assert r.status_code == 200
    got = {e["namedEntity"]: e["disambiguatedURL"] for e in r.json()["entities"]}
    assert got == {"Angela Merkel": R + "Angela_Merkel", "Berlin": R + "Berlin"}
    r = client.post("/AGDISTIS", data={"text": text, "type": "agdistis"})
    assert r.status_code == 200 and len(r.json()) == 2
    assert client.post("/disambiguate", json={"text": "<entity>open"}).status_code == 400
    assert client.get("/kb/stats").json()["version"] == 0


def test_read_only_server_refuses_writes(tmp_path):
    f = tmp_path / "base.nt"
    f.write_text(nt(BASE), encoding="utf-8")
    kb = KnowledgeBase(tmp_path / "kb.duckdb")
    kb.ingest([f])
    client = TestClient(create_app(kb, writable=False))
    assert client.post("/kb/delta", json={"added": []}).status_code == 403
    assert client.post("/kb/compact").status_code == 403
    assert client.post("/disambiguate", json={"text": "<entity>Berlin</entity>"}).status_code == 200


def test_stats_on_a_read_only_kb_without_refresh_column(tmp_path):
    triples = tmp_path / "base.nt"
    triples.write_text(nt(BASE), encoding="utf-8")
    path = tmp_path / "old.duckdb"
    kb = KnowledgeBase(path)
    kb.ingest([triples])
    kb.con.execute("ALTER TABLE versions DROP COLUMN refreshed")
    kb.close()
    kb = KnowledgeBase(path, read_only=True)
    try:
        with TestClient(create_app(kb, writable=False)) as client:
            stats = client.get("/kb/stats").json()
        assert stats["version"] == 0
        assert stats["refreshed_version"] is None
    finally:
        kb.close()


def test_read_only_server_writes_nothing_next_to_the_kb(tmp_path):
    # The Docker image mounts the project read-only; startup must not create the jobs directory.
    f = tmp_path / "base.nt"
    f.write_text(nt(BASE), encoding="utf-8")
    kb = KnowledgeBase(tmp_path / "kb.duckdb")
    kb.ingest([f])
    assert kb.delta_dir is not None
    client = TestClient(create_app(kb, writable=False))
    assert client.post("/disambiguate", json={"text": "<entity>Berlin</entity>"}).status_code == 200
    assert client.get("/kb/jobs/0123456789abcdef").status_code == 404
    assert not (kb.delta_dir / "jobs").exists()


def test_writable_server_on_an_unwritable_kb_dir_answers_503(tmp_path):
    # `--writable` on a read-only mount: the job record cannot be written. A file where the
    # deltas directory should be fails the same way, also when tests run as root.
    f = tmp_path / "base.nt"
    f.write_text(nt(BASE), encoding="utf-8")
    kb = KnowledgeBase(tmp_path / "kb.duckdb")
    kb.ingest([f])
    assert kb.delta_dir is not None and not kb.delta_dir.exists()
    kb.delta_dir.write_text("")
    client = TestClient(create_app(kb, writable=True))
    for body in ({"added": [str(f)]}, {"added": [str(f)], "async": True}):
        r = client.post("/kb/delta", json=body)
        assert r.status_code == 503, body
        assert "KB directory is not writable" in r.json()["detail"]
