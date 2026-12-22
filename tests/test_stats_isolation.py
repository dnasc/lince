"""GET /kb/stats next to a delta using the KB's DuckDB connection (issue #244).

DuckDB refuses a second call on a busy connection instead of waiting. A Python UDF holds a
connection inside one statement until the test releases it, so the overlap is deterministic.
"""

import threading

from fastapi.testclient import TestClient

from lince.kb import store
from lince.kb.store import KnowledgeBase
from lince.serving.api import create_app
from tests.test_kb import LABEL
from tests.test_kb_delta import NEW, NEW_NT, link, make_kb, wait_job


class Hold:
    """Keeps a connection inside ``SELECT hold(1)`` until :meth:`release`."""

    def __init__(self) -> None:
        self.entered, self.released = threading.Event(), threading.Event()

    def _udf(self, x: int) -> int:
        self.entered.set()
        self.released.wait(10)
        return x

    def run(self, con) -> None:
        con.execute("SELECT 1").fetchall()  # create_function refuses while a result is unfetched
        con.create_function("hold", self._udf, ["BIGINT"], "BIGINT")
        con.execute("SELECT hold(1)").fetchall()

    def release(self) -> None:
        self.released.set()


def hold_in_thread(con) -> tuple[Hold, threading.Thread]:
    h = Hold()
    t = threading.Thread(target=h.run, args=(con,))
    t.start()
    assert h.entered.wait(10)
    return h, t


def add_op(label: str) -> dict:
    return {"ops": [{"op": "add", "s": NEW, "p": LABEL, "literal": label, "lang": "en"}]}


def test_stats_answers_while_a_write_holds_the_connection(tmp_path):
    kb = make_kb(tmp_path)
    with TestClient(create_app(kb), raise_server_exceptions=False) as client:
        h, t = hold_in_thread(kb.con)
        try:
            r = client.get("/kb/stats")
        finally:
            h.release()
            t.join()
        assert r.status_code == 200, r.text
        assert r.json()["version"] == 0
    kb.close()


def test_delta_commits_while_stats_runs_and_both_recover(tmp_path, monkeypatch):
    kb = make_kb(tmp_path)
    h = Hold()
    real = store.scalar

    def scalar(con, sql):
        if not h.entered.is_set():
            h.run(con)
        return real(con, sql)

    with TestClient(create_app(kb), raise_server_exceptions=False) as client:
        monkeypatch.setattr(store, "scalar", scalar)
        out = []
        t = threading.Thread(target=lambda: out.append(client.get("/kb/stats")))
        t.start()
        try:
            assert h.entered.wait(10)
            job = client.post("/kb/delta", json=add_op("Hansestadt")).json()["job_id"]
            rec = wait_job(client, job)
        finally:
            h.release()
            t.join()
        assert rec["status"] == "done", rec
        assert out[0].status_code == 200, out[0].text
        r = client.post("/kb/delta", content=NEW_NT, headers={"content-type": "text/plain"})
        assert wait_job(client, r.json()["job_id"])["status"] == "done"
        assert client.get("/kb/stats").json()["version"] == 2
        assert link(client, "<entity>Hansestadt</entity>") == {"Hansestadt": NEW}
    kb.close()


def test_follower_stats_while_its_connection_is_open_for_a_reload(tmp_path):
    make_kb(tmp_path).close()
    kb = KnowledgeBase(tmp_path / "kb.duckdb", read_only=True)
    kb.load_index()
    kb.follow()
    with TestClient(create_app(kb, writable=False), raise_server_exceptions=False) as client:
        h, t = hold_in_thread(kb.con)  # reopened read-only, as versions.reload does
        try:
            r = client.get("/kb/stats")
        finally:
            h.release()
            t.join()
        assert r.status_code == 200, r.text
        assert r.json()["version"] == 0
    kb.close()
