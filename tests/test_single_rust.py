"""/disambiguate and /AGDISTIS on the batch route's engine (#181): same answers as Python."""

import shutil

import pytest
from fastapi.testclient import TestClient

from lince.core.env import AnnotationEnv
from lince.serving.api import create_app, project_batch_engine
from tests.test_batch_api import TEXTS, FakeRust, _items, kb, singles, toy  # noqa: F401
from tests.test_kb import R


def legacy(client, texts):
    return [{"entities": client.post("/AGDISTIS", data={"text": t}).json()} for t in texts]


def _round(rows):
    return [[{**e, "score": round(e["score"], 6)} for e in r["entities"]] for r in rows]


def test_toy_project_single_routes_on_rust_equal_python(toy, tmp_path):  # noqa: F811
    pytest.importorskip("lince_core")
    from lince.project.project import Project
    from tests.test_incremental_refresh import DELTA
    from tests.test_rust_engine import REFRESH_TEXTS

    root = tmp_path / "p"
    shutil.copytree(toy.root, root)
    proj = Project.open(root)
    store = proj.kb(read_only=False)
    dis = proj.disambiguator(store, "fast")
    rust = project_batch_engine(proj, store, "fast", dis.s, AnnotationEnv(batch_engine="rust"))
    apps = {
        "rust": TestClient(create_app(store, disambiguator=dis, batch_engine=rust)),
        "python": TestClient(create_app(store, disambiguator=dis)),
    }
    texts = [*TEXTS, *REFRESH_TEXTS, "<entity>Santos</entity> venceu."]
    for version in (0, 1):
        got = {name: _items(singles(c, texts)) for name, c in apps.items()}
        assert got["rust"] == got["python"], version
        assert {x["kb_version"] for x in got["rust"]} == {version}
        assert _round(legacy(apps["rust"], texts)) == _round(legacy(apps["python"], texts))
        if version == 0:
            (tmp_path / "delta.nt").write_text(DELTA, encoding="utf-8")
            store.apply_delta([tmp_path / "delta.nt"], refresher=proj.refresher())
    assert rust is not None and rust.versioned._state is not None  # the single routes built it
    assert apps["rust"].get("/health").json() == {
        "kb_version": 1,
        "profile": "fast",
        "engine": "rust",
        "engine_fallback": None,
    }
    assert apps["python"].get("/health").json()["engine"] == "python"
    store.close()


def test_single_routes_use_the_engine_snapshot(kb):  # noqa: F811
    fake = FakeRust()
    client = TestClient(create_app(kb, writable=False, batch_engine=fake))
    body = client.post("/disambiguate", json={"text": TEXTS[0]}).json()
    assert body["kb_version"] == 7
    assert [e["disambiguatedURL"] for e in body["entities"]] == ["urn:x", "urn:x"]
    assert client.post("/AGDISTIS", data={"text": TEXTS[0]}).json() == body["entities"]
    assert client.post("/disambiguate", json={"text": TEXTS[2]}).json()["entities"] == []
    assert fake.calls == [1, 1, 1]


def test_an_engine_fault_is_the_single_requests_500(kb):  # noqa: F811
    fake = FakeRust()
    app = create_app(kb, writable=False, batch_engine=fake)
    client = TestClient(app, raise_server_exceptions=False)
    assert client.post("/disambiguate", json={"text": TEXTS[1]}).status_code == 500
    assert client.post("/AGDISTIS", data={"text": TEXTS[1]}).status_code == 500
    assert fake.calls == [1, 1]  # no Python retry: the batch route does not retry on Python


def test_single_routes_fall_back_like_the_batch_route(kb, caplog):  # noqa: F811
    fake = FakeRust(build_error="no artefacts")
    auto = TestClient(create_app(kb, writable=False, batch_engine=fake))
    body = auto.post("/disambiguate", json={"text": TEXTS[0]}).json()
    assert body["kb_version"] == 0 and body["entities"][1]["disambiguatedURL"] == R + "Berlin"
    assert "Python engine from now on (no artefacts)" in caplog.text
    assert fake.calls == []
    forced = create_app(
        kb, writable=False, batch_engine=fake, limits=AnnotationEnv(batch_engine="rust")
    )
    r = TestClient(forced).post("/disambiguate", json={"text": TEXTS[0]})
    assert r.status_code == 500 and "cannot be built: no artefacts" in r.json()["detail"]


def test_health_reports_the_engine_and_flips_when_a_build_fails_under_auto(kb):  # noqa: F811
    fake = FakeRust(build_error="artefact gone")
    client = TestClient(create_app(kb, writable=False, batch_engine=fake))
    before = client.get("/health")
    assert before.status_code == 200
    assert before.json() == {
        "kb_version": 0,
        "profile": None,
        "engine": "rust",
        "engine_fallback": None,
    }
    assert fake.calls == []  # the probe neither builds the engine nor annotates
    client.post("/disambiguate", json={"text": TEXTS[0]})
    after = client.get("/health").json()
    assert (after["engine"], after["engine_fallback"]) == ("python", "artefact gone")


def test_health_without_an_engine_is_python(kb):  # noqa: F811
    body = TestClient(create_app(kb, writable=False)).get("/health").json()
    assert (body["engine"], body["engine_fallback"]) == ("python", None)


def test_a_ranker_missing_at_the_lazy_build_falls_back_under_auto(toy, tmp_path):  # noqa: F811
    pytest.importorskip("lince_core")
    from lince.project.project import Project

    root = tmp_path / "p"
    shutil.copytree(toy.root, root)
    proj = Project.open(root)
    store = proj.kb()
    dis = proj.disambiguator(store, "fast")
    auto = project_batch_engine(proj, store, "fast", dis.s, AnnotationEnv(batch_engine="auto"))
    rust = project_batch_engine(proj, store, "fast", dis.s, AnnotationEnv(batch_engine="rust"))
    dis.warm()
    (
        root / proj.manifest.models["ranker"].path
    ).unlink()  # Python holds the model; the Rust build reads it
    client = TestClient(create_app(store, writable=False, disambiguator=dis, batch_engine=auto))
    r = client.post("/disambiguate", json={"text": TEXTS[0]})
    assert r.status_code == 200 and r.json()["entities"]
    health = client.get("/health").json()
    assert health["engine"] == "python"
    assert "ranker.cbm" in health["engine_fallback"]
    forced = create_app(
        store,
        writable=False,
        disambiguator=dis,
        batch_engine=rust,
        limits=AnnotationEnv(batch_engine="rust"),
    )
    r = TestClient(forced).post("/disambiguate", json={"text": TEXTS[0]})
    assert r.status_code == 500 and "ranker.cbm" in r.json()["detail"]
    store.close()
