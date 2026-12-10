"""POST /disambiguate/batch: same answers as one request per document, per-document errors, limits."""

import pytest
from fastapi.testclient import TestClient

from lince.core.env import BatchEnv, EnvError, read
from lince.kb.store import KnowledgeBase
from lince.serving.api import create_app, project_batch_engine
from tests.test_concurrency import docs as random_docs
from tests.test_kb import BASE, R, nt
from tests.test_memindex import make_kb

TEXTS = [
    "<entity>Angela Merkel</entity> lives in <entity>Berlin</entity>.",
    "<entity>Obama</entity> visited <entity>Japan</entity>.",
    "No marks at all.",
]


@pytest.fixture
def kb(tmp_path):
    f = tmp_path / "base.nt"
    f.write_text(nt(BASE), encoding="utf-8")
    kb = KnowledgeBase(tmp_path / "kb.duckdb")
    kb.ingest([f])
    yield kb
    kb.close()


def batch(client, texts, ids=None):
    documents = [
        {"text": t} if ids is None else {"id": i, "text": t} for t, i in zip(texts, ids or texts)
    ]
    return client.post("/disambiguate/batch", json={"documents": documents})


def singles(client, texts):
    return [client.post("/disambiguate", json={"text": t}).json() for t in texts]


def test_batch_equals_single_requests_with_errors_in_place(kb):
    client = TestClient(create_app(kb, writable=False))
    texts = [*TEXTS[:2], "<entity>open", TEXTS[2]]
    r = batch(client, texts)
    assert r.status_code == 200
    body = r.json()
    assert body["kb_version"] == 0
    ok = [x for x in body["results"] if "error" not in x]
    assert [x["id"] for x in body["results"]] == ["0", "1", "2", "3"]
    assert body["results"][2] == {
        "id": "2",
        "error": {"status": 400, "detail": "unclosed <entity> tag"},
    }
    want = singles(client, [t for k, t in enumerate(texts) if k != 2])
    assert [{"kb_version": x["kb_version"], "entities": x["entities"]} for x in ok] == want
    assert ok[0]["entities"][1]["disambiguatedURL"] == R + "Berlin"
    named = batch(client, TEXTS[:1], ids=["a/1"]).json()["results"]
    assert named[0]["id"] == "a/1"


def test_a_failing_document_does_not_fail_the_batch(kb):
    from lince.ranking.disambiguate import Disambiguator, Settings

    real = Disambiguator(kb, Settings())

    class Flaky:
        s = real.s

        def warm(self):
            real.warm()

        def run(self, doc, graph=None):
            if "Obama" in doc.text:
                raise RuntimeError("boom")
            return real.run(doc, graph)

    client = TestClient(create_app(kb, writable=False, disambiguator=Flaky()))
    res = batch(client, TEXTS).json()["results"]
    assert res[1] == {"id": "1", "error": {"status": 500, "detail": "boom"}}
    assert res[0]["entities"] and res[2]["entities"] == []


def test_limits(kb):
    lim = BatchEnv(batch_max_docs=2, batch_max_chars=80)
    client = TestClient(create_app(kb, writable=False, limits=lim))
    r = batch(client, TEXTS)
    assert r.status_code == 413 and "LINCE_BATCH_MAX_DOCS" in r.json()["detail"]
    r = batch(client, ["x" * 50, "y" * 31])
    assert r.status_code == 413 and "LINCE_BATCH_MAX_CHARS" in r.json()["detail"]
    assert batch(client, ["x" * 50, "y" * 30]).status_code == 200
    assert client.post("/disambiguate/batch", json={"documents": [{"id": "a"}]}).status_code == 422
    assert client.post("/disambiguate/batch", json={"text": "x"}).status_code == 422
    empty = client.post("/disambiguate/batch", json={"documents": []}).json()
    assert empty == {"kb_version": 0, "results": []}


def test_limits_from_the_environment(monkeypatch, kb):
    monkeypatch.setenv("LINCE_BATCH_MAX_DOCS", "1")
    monkeypatch.setenv("LINCE_BATCH_THREADS", "3")
    lim = read(BatchEnv)
    assert (lim.batch_max_docs, lim.threads(), lim.batch_engine) == (1, 3, "auto")
    assert batch(TestClient(create_app(kb, writable=False)), TEXTS[:2]).status_code == 413
    monkeypatch.setenv("LINCE_BATCH_MAX_DOCS", "0")
    with pytest.raises(EnvError, match="LINCE_BATCH_MAX_DOCS"):
        read(BatchEnv)
    monkeypatch.setenv("LINCE_BATCH_ENGINE", "gpu")
    monkeypatch.delenv("LINCE_BATCH_MAX_DOCS")
    with pytest.raises(EnvError, match="LINCE_BATCH_ENGINE"):
        read(BatchEnv)


@pytest.mark.parametrize("serialize", [False, True])
def test_parallel_batch_equals_sequential_singles(tmp_path, serialize):
    kb, _, _ = make_kb(tmp_path)
    kb.load_index(cache=None)
    client = TestClient(create_app(kb, writable=False, serialize=serialize))
    texts = random_docs(60)
    got = batch(client, texts).json()["results"]
    assert [{"kb_version": x["kb_version"], "entities": x["entities"]} for x in got] == singles(
        client, texts
    )


def test_writable_server_batch_sees_the_new_version(kb, tmp_path):
    client = TestClient(create_app(kb, writable=True))
    f = tmp_path / "add.nt"
    f.write_text(nt([(R + "Berlin_2", BASE[0][1], "@Berlin")]), encoding="utf-8")
    assert client.post("/kb/delta", json={"added": [str(f)]}).status_code == 200
    body = batch(client, TEXTS[:1]).json()
    assert body["kb_version"] == 1 and body["results"][0]["kb_version"] == 1


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    from tests.test_annotate import toy_project

    proj = toy_project(tmp_path_factory.mktemp("batch") / "toy", no_dense=True)
    return proj


def _items(results):
    return [
        {
            "kb_version": x["kb_version"],
            "entities": [{**e, "score": round(e["score"], 6)} for e in x["entities"]],
        }
        for x in results
    ]


def test_toy_project_rust_and_python_batches_equal_single_requests(toy, tmp_path):
    """The Rust path (one ``annotate_batch``) and the Python pool answer as N single requests,
    also after a delta the batch engine has to rebuild for (writable server)."""
    pytest.importorskip("lince_core")
    import shutil

    from lince.project.project import Project
    from tests.test_incremental_refresh import DELTA
    from tests.test_rust_engine import REFRESH_TEXTS

    root = tmp_path / "p"
    shutil.copytree(toy.root, root)
    proj = Project.open(root)
    kb = proj.kb(read_only=False)
    dis = proj.disambiguator(kb, "fast")
    rust = project_batch_engine(proj, kb, "fast", dis.s, BatchEnv(batch_engine="rust"))
    assert rust is not None
    apps = {
        "rust": TestClient(create_app(kb, disambiguator=dis, batch_engine=rust)),
        "python": TestClient(create_app(kb, disambiguator=dis)),
    }
    texts = [*TEXTS, *REFRESH_TEXTS, "<entity>Santos</entity> venceu.", "<entity>"]
    for version in (0, 1):
        want = _items(singles(apps["python"], [t for t in texts if t != "<entity>"]))
        for name, client in apps.items():
            res = batch(client, texts).json()["results"]
            assert res[-1]["error"]["status"] == 400, name
            assert _items(res[:-1]) == want, (name, version)
            assert {x["kb_version"] for x in res[:-1]} == {version}
        if version == 0:
            (tmp_path / "delta.nt").write_text(DELTA, encoding="utf-8")
            kb.apply_delta([tmp_path / "delta.nt"], refresher=proj.refresher())
    kb.close()


def test_project_batch_engine_choice(toy, caplog):
    pytest.importorskip("lince_core")
    kb = toy.kb(read_only=True)
    s = toy.settings("fast")
    assert project_batch_engine(toy, kb, "fast", s, BatchEnv(batch_engine="python")) is None
    assert project_batch_engine(toy, kb, "fast", s, BatchEnv()) is not None
    assert project_batch_engine(toy, kb, "quality", s, BatchEnv()) is None
    assert "runs in Python only" in caplog.text
    with pytest.raises(ValueError, match="runs in Python only"):
        project_batch_engine(toy, kb, "quality", s, BatchEnv(batch_engine="rust"))
    kb.close()
