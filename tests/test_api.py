from unittest.mock import ANY

import pytest
from fastapi.testclient import TestClient

from lince.kb.store import KnowledgeBase
from lince.serving.api import create_app
from tests import marks
from tests.test_kb import BASE, R, nt


def make_client(tmp_path) -> TestClient:
    f = tmp_path / "base.nt"
    f.write_text(nt(BASE), encoding="utf-8")
    kb = KnowledgeBase(tmp_path / "kb.duckdb")
    kb.ingest([f])
    return TestClient(create_app(kb))


def test_api_roundtrip(tmp_path):
    client = make_client(tmp_path)
    text = "Angela Merkel lives in Berlin."
    mentions = [{"start": 23, "end": 29}, {"start": 0, "end": 13}]  # not in text order
    r = client.post("/disambiguate", json={"text": text, "mentions": mentions})
    assert r.status_code == 200
    assert r.json() == {
        "kb_version": 0,
        "entities": [
            {"start": 23, "end": 29, "surface": "Berlin", "entity": R + "Berlin", "score": ANY},
            {
                "start": 0,
                "end": 13,
                "surface": "Angela Merkel",
                "entity": R + "Angela_Merkel",
                "score": ANY,
            },
        ],
    }
    r = client.post("/disambiguate", json={"text": "<entity>Berlin</entity>", "mentions": []})
    assert r.json() == {"kb_version": 0, "entities": []}  # marks are plain text
    assert client.post("/AGDISTIS", data={"text": "x", "type": "agdistis"}).status_code == 404
    assert client.get("/kb/stats").json()["version"] == 0


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"text": "Berlin"}, 422),  # mentions are required
        ({"text": "Berlin", "mentions": None}, 422),
        ({"text": "Berlin", "mentions": [{"start": 0, "end": 6, "tag": "LOC"}]}, 422),
        ({"text": "Berlin", "mentions": [{"start": 0}]}, 422),
        ({"text": "Berlin", "mentions": [{"start": "0", "end": 6}]}, 422),
        ({"text": "Berlin", "mentions": [{"start": 0, "end": 7}]}, 400),
        ({"text": "Berlin", "mentions": [{"start": 3, "end": 3}]}, 400),
        ({"text": "Berlin", "mentions": [{"start": -1, "end": 2}]}, 400),
        ({"text": "Berlin", "mentions": [{"start": 0, "end": 4}, {"start": 2, "end": 6}]}, 400),
    ],
)
def test_request_validation(tmp_path, body, status):
    assert make_client(tmp_path).post("/disambiguate", json=body).status_code == status


def test_read_only_server_refuses_writes(tmp_path):
    f = tmp_path / "base.nt"
    f.write_text(nt(BASE), encoding="utf-8")
    kb = KnowledgeBase(tmp_path / "kb.duckdb")
    kb.ingest([f])
    client = TestClient(create_app(kb, writable=False))
    assert client.post("/kb/delta", json={"added": []}).status_code == 403
    assert client.post("/kb/compact").status_code == 403
    assert (
        client.post("/disambiguate", json=marks.body("<entity>Berlin</entity>")).status_code == 200
    )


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
    assert (
        client.post("/disambiguate", json=marks.body("<entity>Berlin</entity>")).status_code == 200
    )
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
