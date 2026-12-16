"""POST /disambiguate/batch: same answers as one request per document, per-document errors, limits."""

import pytest
from fastapi.testclient import TestClient

from lince.core.env import AnnotationEnv, EnvError, read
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


def test_mention_offsets_match_inline_marks_for_single_and_batch(kb):
    client = TestClient(create_app(kb, writable=False))
    marked = "🙂 À <entity>Berlin</entity>, <entity>Angela Merkel</entity>."
    plain = "🙂 À Berlin, Angela Merkel."
    offsets = {
        "text": plain,
        "mentions": [{"start": 12, "end": 25}, {"start": 4, "end": 10}],
    }
    expected = singles(client, [marked])[0]
    assert [e["start"] for e in expected["entities"]] == [4, 12]
    single = client.post("/disambiguate", json=offsets)
    assert single.status_code == 200 and single.json() == expected
    result = client.post(
        "/disambiguate/batch", json={"documents": [offsets, {"text": plain, "mentions": []}]}
    )
    assert result.status_code == 200
    assert result.json()["results"] == [
        {"id": "0", **expected},
        {"id": "1", "kb_version": 0, "entities": []},
    ]


@pytest.mark.parametrize(
    ("text", "spans", "status"),
    [
        ("Berlin", [(-1, 4)], 400),
        ("Berlin", [(0, 7)], 400),
        ("Berlin", [(2, 2)], 400),
        ("Berlin", [(3, 2)], 400),
        ("Berlin", [(2, 5), (0, 3)], 400),
        ("Berlin", [(0, 6), (1, 3)], 400),
        ("A Berlin", [(0, 1), (2, 8)], 413),
    ],
)
def test_mention_offset_errors_stay_per_document(kb, text, spans, status):
    limit = 1 if status == 413 else 2
    client = TestClient(create_app(kb, writable=False, limits=AnnotationEnv(max_mentions=limit)))
    wrong = {"text": text, "mentions": [{"start": start, "end": end} for start, end in spans]}
    assert client.post("/disambiguate", json=wrong).status_code == status
    response = client.post(
        "/disambiguate/batch",
        json={"documents": [wrong, {"text": "Berlin", "mentions": [{"start": 0, "end": 6}]}]},
    )
    assert response.status_code == 200
    bad, good = response.json()["results"]
    assert bad["error"]["status"] == status
    assert good["entities"][0]["disambiguatedURL"] == R + "Berlin"


@pytest.mark.parametrize("start", ["0", 0.0, False])
def test_mention_offsets_require_json_integers(kb, start):
    client = TestClient(create_app(kb, writable=False))
    invalid = {"text": "Berlin", "mentions": [{"start": start, "end": 6}]}
    assert client.post("/disambiguate", json=invalid).status_code == 422
    documents = [{"text": "<entity>Berlin</entity>"}, invalid]
    assert client.post("/disambiguate/batch", json={"documents": documents}).status_code == 422


def test_mentions_over_the_cap_are_counted_before_parsing(kb):
    # items past the cap are malformed: validating them would answer 422 for the request
    client = TestClient(create_app(kb, writable=False, limits=AnnotationEnv(max_mentions=2)))
    spans = [{"start": 0, "end": 6}, {"start": 7, "end": 8}, {"start": "x"}, {}]
    over = {"text": "Berlin y", "mentions": spans}
    single = client.post("/disambiguate", json=over)
    assert single.status_code == 413 and "LINCE_MAX_MENTIONS" in single.json()["detail"]
    ok = {"text": "Berlin", "mentions": spans[:1]}
    r = client.post("/disambiguate/batch", json={"documents": [over, ok]})
    assert r.status_code == 200
    bad, good = r.json()["results"]
    assert bad["error"]["status"] == 413
    assert good["entities"][0]["disambiguatedURL"] == R + "Berlin"
    at_cap = {"text": "Berlin y", "mentions": [*spans[:1], {"start": "x"}]}
    assert client.post("/disambiguate", json=at_cap).status_code == 422


def test_offsets_accept_literal_entity_tags_in_plain_text(kb):
    client = TestClient(create_app(kb, writable=False))
    text = "<entity>: Berlin</entity>"
    r = client.post("/disambiguate", json={"text": text, "mentions": [{"start": 10, "end": 16}]})
    assert r.status_code == 200
    (entity,) = r.json()["entities"]
    assert (entity["namedEntity"], entity["start"]) == ("Berlin", 10)
    assert entity["disambiguatedURL"] == R + "Berlin"


def test_single_routes_share_the_character_cap(kb):
    client = TestClient(create_app(kb, writable=False, limits=AnnotationEnv(batch_max_chars=30)))
    for text, status in [("x" * 30, 200), ("x" * 31, 413)]:
        single = client.post("/disambiguate", json={"text": text})
        legacy = client.post("/AGDISTIS", data={"text": text, "type": "agdistis"})
        assert (single.status_code, legacy.status_code) == (status, status)
    assert "LINCE_BATCH_MAX_CHARS" in single.json()["detail"]
    assert "LINCE_BATCH_MAX_CHARS" in legacy.json()["detail"]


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
    lim = AnnotationEnv(batch_max_docs=2, batch_max_chars=80)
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
    lim = read(AnnotationEnv)
    assert (lim.batch_max_docs, lim.threads(), lim.batch_engine) == (1, 3, "auto")
    assert batch(TestClient(create_app(kb, writable=False)), TEXTS[:2]).status_code == 413
    monkeypatch.setenv("LINCE_BATCH_MAX_DOCS", "0")
    with pytest.raises(EnvError, match="LINCE_BATCH_MAX_DOCS"):
        read(AnnotationEnv)
    monkeypatch.setenv("LINCE_BATCH_ENGINE", "gpu")
    monkeypatch.delenv("LINCE_BATCH_MAX_DOCS")
    with pytest.raises(EnvError, match="LINCE_BATCH_ENGINE"):
        read(AnnotationEnv)


@pytest.mark.parametrize("rust", [False, True])
def test_mention_limit_applies_to_single_legacy_and_batch(kb, monkeypatch, rust):
    monkeypatch.setenv("LINCE_MAX_MENTIONS", "1")
    engine = FakeRust() if rust else None
    with TestClient(create_app(kb, writable=False, batch_engine=engine)) as client:
        single = client.post("/disambiguate", json={"text": TEXTS[0]})
        legacy = client.post("/AGDISTIS", data={"text": TEXTS[0]})
        grouped = batch(client, [TEXTS[0], "<entity>Berlin</entity>"])
    assert single.status_code == legacy.status_code == 413
    assert "LINCE_MAX_MENTIONS" in single.json()["detail"]
    assert grouped.status_code == 200
    first, second = grouped.json()["results"]
    assert first["error"] == {"status": 413, "detail": single.json()["detail"]}
    assert len(second["entities"]) == 1
    if engine is not None:
        assert engine.calls == [1]


def test_annotation_body_limit_runs_before_json_parsing(kb, monkeypatch):
    monkeypatch.setenv("LINCE_MAX_REQUEST_BYTES", "32")
    with TestClient(create_app(kb, writable=False)) as client:
        oversized = client.post(
            "/disambiguate", content=b"{" * 33, headers={"content-type": "application/json"}
        )
        assert client.post("/disambiguate", json={"text": ""}).status_code == 200
    assert oversized.status_code == 413
    assert "LINCE_MAX_REQUEST_BYTES" in oversized.json()["detail"]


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
    rust = project_batch_engine(proj, kb, "fast", dis.s, AnnotationEnv(batch_engine="rust"))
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


def test_project_batch_engine_choice(toy, tmp_path, caplog):
    import dataclasses

    from lince.project.project import ProjectError

    pytest.importorskip("lince_core")
    kb = toy.kb(read_only=True)
    s = toy.settings("fast")
    rust = AnnotationEnv(batch_engine="rust")
    assert project_batch_engine(toy, kb, "fast", s, AnnotationEnv(batch_engine="python")) is None
    lazy = project_batch_engine(toy, kb, "fast", s, AnnotationEnv())
    assert lazy is not None and lazy.versioned._state is None  # built on the first batch
    assert project_batch_engine(toy, kb, "quality", s, AnnotationEnv()) is None
    assert "runs in Python only" in caplog.text
    with pytest.raises(ProjectError, match="LINCE_BATCH_ENGINE=rust is not possible: profile"):
        project_batch_engine(toy, kb, "quality", s, rust)
    # a dense stage needs the local model2vec directory (serve --model-dir)
    dense = dataclasses.replace(s, dense_path=str(tmp_path / "dense"))
    assert project_batch_engine(toy, kb, "fast", dense, AnnotationEnv()) is None
    with pytest.raises(ProjectError, match=r"--model-dir"):
        project_batch_engine(toy, kb, "fast", dense, rust)
    assert project_batch_engine(toy, kb, "fast", dense, rust, model_dir=str(tmp_path)) is not None
    kb.close()
    no_index = toy.kb(read_only=True, load_index=False)
    with pytest.raises(ProjectError, match="in-memory index"):
        project_batch_engine(toy, no_index, "fast", s, rust)
    no_index.close()


@pytest.mark.parametrize("workers", [1, 2])
def test_serve_card_uses_ranker_and_rust_batch(toy, monkeypatch, workers):
    import os

    import uvicorn

    from lince.cli.main import main
    from lince.ranking.modelcard import model_card_path
    from lince.serving.api import app_from_env

    pytest.importorskip("lince_core")
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setenv("LINCE_BATCH_ENGINE", "rust")
    got = []

    def run(app, **kwargs):
        if kwargs.get("factory"):
            app = app_from_env()
        with TestClient(app) as client:
            texts = ["O <entity>Santos</entity> venceu."]
            res = batch(client, texts).json()["results"]
            assert _items(res) == _items(singles(client, texts))
            got.extend(res[0]["entities"])

    monkeypatch.setattr(uvicorn, "run", run)
    model = toy.settings("fast").model_path
    main(
        [
            "--kb",
            str(toy.kb_path),
            "serve",
            "--model-card",
            model_card_path(model),
            "--workers",
            str(workers),
        ]
    )
    assert got and "santos" in got[0]["disambiguatedURL"].lower()


def test_serve_card_rejects_conflicting_inputs(tmp_path, monkeypatch):
    from lince.cli.main import main
    from lince.serving.api import app_from_env

    card = str(tmp_path / "unknown.cbm.json")
    with pytest.raises(SystemExit, match="apply to --kb files"):
        main(["serve", "--project", str(tmp_path), "--model-card", card])
    with pytest.raises(SystemExit, match="requires read-only serving without ranking overrides"):
        main(["--kb", "kb.duckdb", "serve", "--model-card", card, "--algorithm", "hits"])
    with pytest.raises(SystemExit, match="expected a model sidecar"):
        main(["--kb", "kb.duckdb", "serve", "--model-card", card])
    (tmp_path / "unknown.cbm").touch()
    with pytest.raises(SystemExit, match="invalid ranker card"):
        main(["--kb", "kb.duckdb", "serve", "--model-card", card])
    monkeypatch.setenv("LINCE_KB", "kb.duckdb")
    monkeypatch.setenv("LINCE_MODEL_CARD", card)
    monkeypatch.setenv("LINCE_WRITABLE", "1")
    with pytest.raises(ValueError, match="requires read-only serving"):
        app_from_env()


class FakeRust:
    """A batch engine whose ``annotate`` fails on documents that mention Obama."""

    def __init__(self, build_error=None):
        self.calls, self.build_error = [], build_error

    def snapshot(self):
        if self.build_error:
            raise ValueError(self.build_error)
        return 7, "engine"

    def annotate(self, eng, docs):
        self.calls.append(len(docs))
        if any("Obama" in d.text for d in docs):
            raise RuntimeError("engine fault")
        return [[("urn:x", 0.5, None) for _ in d.mentions] for d in docs]


def test_a_failing_document_on_the_rust_path_does_not_fail_the_batch(kb):
    fake = FakeRust()
    client = TestClient(create_app(kb, writable=False, batch_engine=fake))
    body = batch(client, TEXTS).json()
    assert body["kb_version"] == 7
    res = body["results"]
    assert res[1] == {"id": "1", "error": {"status": 500, "detail": "engine fault"}}
    assert [e["disambiguatedURL"] for e in res[0]["entities"]] == ["urn:x", "urn:x"]
    assert res[2]["entities"] == []
    assert fake.calls == [3, 1, 1, 1]  # the batch, then each document on the same engine


def test_default_mention_cap_admits_the_longest_testb_document_size(kb):
    engine = FakeRust()
    with TestClient(create_app(kb, writable=False, batch_engine=engine)) as client:
        response = batch(client, [" <entity>Berlin</entity>" * 140])
    assert response.status_code == 200
    assert len(response.json()["results"][0]["entities"]) == 140


def test_an_engine_that_cannot_be_built(kb, caplog):
    fake = FakeRust(build_error="no artefacts")
    auto = TestClient(create_app(kb, writable=False, batch_engine=fake))
    res = batch(auto, TEXTS[:1]).json()["results"]
    assert res[0]["entities"][1]["disambiguatedURL"] == R + "Berlin"  # the Python pool answered
    assert "Python engine from now on (no artefacts)" in caplog.text
    forced = create_app(
        kb, writable=False, batch_engine=fake, limits=AnnotationEnv(batch_engine="rust")
    )
    r = batch(TestClient(forced), TEXTS[:1])
    assert r.status_code == 500 and "cannot be built: no artefacts" in r.json()["detail"]


def test_versioned_engine_builds_once_for_concurrent_callers(tmp_path):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from lince.engines.rust import VersionedEngine

    kb, _, _ = make_kb(tmp_path)
    kb.load_index(cache=None)
    builds = []
    gate = threading.Event()

    def build():
        builds.append(1)
        gate.wait(5)
        time.sleep(0.05)
        return object()

    ve = VersionedEngine(kb, build, lazy=True)
    assert builds == []
    with ThreadPoolExecutor(8) as ex:
        futs = [ex.submit(ve.snapshot) for _ in range(8)]
        time.sleep(0.1)
        gate.set()
        got = {f.result()[1] for f in futs}
    assert len(builds) == 1 and len(got) == 1


def test_a_document_without_marks_or_mentions_gets_a_warning(kb):
    client = TestClient(create_app(kb, writable=False))
    bare = client.post("/disambiguate", json={"text": "Berlin is big."}).json()
    assert bare["entities"] == [] and "no <entity>…</entity> marks" in bare["warnings"][0]
    empty = client.post("/disambiguate", json={"text": "Berlin is big.", "mentions": []}).json()
    assert empty == {"kb_version": 0, "entities": []}
    marked = client.post("/disambiguate", json={"text": "<entity>Berlin</entity>."}).json()
    assert "warnings" not in marked
    docs = [
        {"text": "Berlin."},
        {"text": "Berlin.", "mentions": []},
        {"text": "<entity>Xyzzy Qwv</entity>"},
    ]
    results = client.post("/disambiguate/batch", json={"documents": docs}).json()["results"]
    assert ["warnings" in r for r in results] == [True, False, False]
    assert results[2]["entities"][0]["disambiguatedURL"] is None  # NIL stays in the answer
