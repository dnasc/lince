"""One request, one KB version: labels, graph and the reported version (issue #250).

Each test publishes a delta that adds a label at the worst moment, after the version is taken
and before candidates are looked up, instead of racing threads.
"""

import threading

import pytest
from fastapi.testclient import TestClient

from lince.core.document import Document
from lince.kb.store import KnowledgeBase
from lince.ranking.disambiguate import Disambiguator
from lince.serving.api import create_app
from tests.test_kb import BASE, LABEL, O, R, nt

BERLIN = R + "Berlin"


def make_kb(tmp_path) -> KnowledgeBase:
    source = tmp_path / "base.nt"
    source.write_text(nt(BASE))
    kb = KnowledgeBase(tmp_path / "kb.duckdb")
    kb.ingest([source])
    kb.load_index(cache=None)
    return kb


def novel_delta(tmp_path):
    delta = tmp_path / "delta.nt"
    delta.write_text(nt([(BERLIN, LABEL, "@Novel")]))
    return delta


def publish_before_candidates(monkeypatch, dis, publish) -> None:
    original, once = dis._candidates, threading.Lock()

    def interleaved(document):
        if once.acquire(blocking=False):  # a batch runs its documents on several threads
            publish()
        return original(document)

    monkeypatch.setattr(dis, "_candidates", interleaved)


def test_run_uses_the_labels_of_the_version_it_reports(tmp_path, monkeypatch):
    kb = make_kb(tmp_path)
    dis = Disambiguator(kb)
    delta = novel_delta(tmp_path)
    publish_before_candidates(monkeypatch, dis, lambda: kb.apply_delta(added=[delta]))
    result, trace = dis.run(Document.from_annotated("<entity>Novel</entity>"))
    assert (trace.kb_version, result[0].uri) == (0, None)
    result, trace = dis.run(Document.from_annotated("<entity>Novel</entity>"))
    assert (trace.kb_version, result[0].uri) == (1, BERLIN)
    kb.close()


def test_a_follower_run_uses_the_labels_of_the_version_it_reports(tmp_path, monkeypatch):
    make_kb(tmp_path).close()
    follower = KnowledgeBase(tmp_path / "kb.duckdb", read_only=True)
    follower.load_index(cache=None)
    follower.follow()
    dis = Disambiguator(follower)
    delta = novel_delta(tmp_path)

    def write_and_adopt():
        follower.release_connection()
        writer = KnowledgeBase(tmp_path / "kb.duckdb", lock_timeout=10)
        writer.apply_delta(added=[delta])
        writer.close()
        assert follower.refresh()

    publish_before_candidates(monkeypatch, dis, write_and_adopt)
    result, trace = dis.run(Document.from_annotated("<entity>Novel</entity>"))
    assert (trace.kb_version, result[0].uri) == (0, None)
    assert dis.run(Document.from_annotated("<entity>Novel</entity>"))[0][0].uri == BERLIN
    follower.close()


def test_a_batch_answers_from_the_version_it_reports(tmp_path, monkeypatch):
    kb = make_kb(tmp_path)
    dis = Disambiguator(kb)
    delta = novel_delta(tmp_path)
    publish_before_candidates(monkeypatch, dis, lambda: kb.apply_delta(added=[delta]))
    docs = [{"id": str(i), "text": "<entity>Novel</entity>"} for i in range(4)]
    with TestClient(create_app(kb, writable=False, disambiguator=dis)) as client:
        body = client.post("/disambiguate/batch", json={"documents": docs}).json()
        assert body["kb_version"] == 0
        assert {r["entities"][0]["disambiguatedURL"] for r in body["results"]} == {None}
        body = client.post("/disambiguate/batch", json={"documents": docs}).json()
        assert body["kb_version"] == 1
        assert {r["entities"][0]["disambiguatedURL"] for r in body["results"]} == {BERLIN}
    kb.close()


def test_rust_snapshot_is_built_on_the_version_it_reports(tmp_path):
    rc = pytest.importorskip("lince_core")
    if not hasattr(rc, "Engine"):
        pytest.skip("lince_core built without the engine module")
    from lince.engines.rust import VersionedEngine, make_engine

    kb = make_kb(tmp_path)
    delta = novel_delta(tmp_path)
    published = []

    def build(*pinned):
        if not published:
            published.append(kb.apply_delta(added=[delta]))
        return make_engine(pinned[0] if pinned else kb)

    def links_novel(eng) -> bool:
        per_mention = eng.candidates("Novel", [(0, 5)])[0]
        return BERLIN in {eng.uri(e) for e in per_mention[0]}

    ve = VersionedEngine(kb, build, lazy=True)  # the build runs inside snapshot()
    version, eng = ve.snapshot()
    assert (version, links_novel(eng)) == (0, False)
    version, eng = ve.snapshot()
    assert (version, links_novel(eng)) == (1, True)
    kb.close()


def test_in_degree_of_an_older_pin_survives_a_newer_one_interleaved(tmp_path):
    kb = make_kb(tmp_path)
    g0 = kb.graph
    delta = tmp_path / "edge.nt"
    delta.write_text(nt([(R + "Hamburg", O + "country", R + "Germany")]))
    kb.apply_delta(added=[delta])
    g1 = kb.graph
    assert g1.n > g0.n
    expected0 = kb.in_degree(g0).copy()

    class Interleaved(KnowledgeBase):
        """A request on g1 runs just before the g0 request's last cache write (its key)."""

        interleaved = False

        def __setattr__(self, name, value):
            if name in ("_deg_version", "_deg_cache") and not Interleaved.interleaved:
                Interleaved.interleaved = True
                self.in_degree(g1)
            object.__setattr__(self, name, value)

    object.__setattr__(kb, "_deg_cache", None)
    object.__setattr__(kb, "_deg_version", None)
    kb.__class__ = Interleaved
    got = kb.in_degree(g0)
    assert Interleaved.interleaved
    assert len(got) == g0.n
    assert (got == expected0).all()
    kb.__class__ = KnowledgeBase
    kb.close()
