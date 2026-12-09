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
