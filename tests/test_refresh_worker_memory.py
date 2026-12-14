import importlib
from pathlib import Path

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lince.kb.adapters import WIKIDATA
from lince.kb.store import KnowledgeBase

Q42 = "http://www.wikidata.org/entity/Q42"


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench"))
    return importlib.import_module("refresh_worker_memory")


def test_refresh_worker_memory_publishes_rows_on_scratch_snapshot(benchmark, tmp_path):
    base = tmp_path / "base.nt"
    base.write_text(f'<{Q42}> <http://www.w3.org/2000/01/rdf-schema#label> "Douglas Adams" .\n')
    kb_path = tmp_path / "kb.duckdb"
    kb = KnowledgeBase(kb_path, WIKIDATA)
    try:
        kb.ingest([base])
        kb.load_index()
        version = kb.fingerprint()["version"]
    finally:
        kb.close()
    for name in ("dense", "kge"):
        artefact = tmp_path / name
        artefact.mkdir()
        np.save(artefact / "vectors.npy", np.ones((2, 4), dtype=np.float16))
        np.save(artefact / "has.npy", np.ones(2, dtype=bool))
        (artefact / "card.json").write_text('{"model":"hash:4","dim":4}')

    base_description = tmp_path / "source.parquet"
    pq.write_table(
        pa.table({"qid": ["Q42", "Q15"], "text": ["Author", "Continent"]}), base_description
    )
    selected = tmp_path / "description.parquet"
    benchmark.select_description(base_description, selected, Q42)
    assert pq.read_table(selected).to_pylist() == [{"uri": Q42, "text": "Author"}]

    result = benchmark.refresh(kb_path, tmp_path, selected, Q42)
    assert result["version"] == version + 1
    assert result["refresh"]["dense"] == {"rows": 1, "encoded": 1}
    assert result["refresh"]["kge"]["rows"] == 1


@pytest.mark.parametrize("returned_version", [5, 6])
def test_refresh_worker_probe_requires_each_pid_and_exact_version(
    benchmark, monkeypatch, returned_version
):
    seen = []
    pids = iter([123, 456])

    def respond(request):
        pid = next(pids)
        return httpx.Response(
            200,
            headers={"X-Lince-Bench-Worker": str(pid)},
            json={
                "kb_version": returned_version,
                "results": [
                    {
                        "id": "0",
                        "kb_version": returned_version,
                        "entities": [{"disambiguatedURL": Q42}],
                    }
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(benchmark.httpx, "Client", lambda **kwargs: client)
    monkeypatch.setattr(benchmark, "worker_memory", lambda pid: {"pid": pid})
    if returned_version != 6:
        with pytest.raises(RuntimeError, match="version 6"):
            benchmark.observe_workers(["http://a", "http://b"], ["doc"], 6, seen)
        assert not seen
    else:
        assert len(benchmark.observe_workers(["http://a", "http://b"], ["doc"], 6, seen)) == 64
        assert seen == [{"pid": 123}, {"pid": 456}]
