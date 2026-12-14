import importlib
from pathlib import Path

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lince.kb.adapters import WIKIDATA
from lince.kb.store import KnowledgeBase
from lince.ranking.modelcard import serving_settings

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


def test_refresh_scratch_isolates_both_models(benchmark, monkeypatch, tmp_path):
    import json
    import shutil

    source = tmp_path / "source"
    source.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    kb = source / "kb.duckdb"
    kb.touch()
    for suffix in (".index", ".csr"):
        Path(f"{kb}{suffix}").mkdir()
    card = source / "ranker.cbm.json"
    card.with_suffix("").write_bytes(b"stage 2 model")
    prune_model = source / "prune.cbm"
    prune_model.write_bytes(b"stage 1 model")
    prune_card = Path(f"{prune_model}.json")
    prune_card.write_text('{"stage": 1}')
    card.write_text(
        json.dumps(
            {
                "settings": {
                    "model_path": str(source / "missing-original-location.cbm"),
                    "prune_model_path": str(prune_model),
                    "graph_dir": "graph",
                    "graph_extra": ["pr"],
                }
            }
        )
    )

    def copy(source, target):
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copyfile(source, target)

    monkeypatch.setattr(benchmark, "clone", copy)
    (source / "graph").mkdir()
    monkeypatch.chdir(source)
    card = benchmark.prepare_scratch(kb, card, scratch)
    settings = json.loads(card.read_text())["settings"]
    # the refresh writes PageRank into graph_dir, so the card points at the scratch clone
    assert serving_settings(str(card)).graph_dir == str((scratch / "graph").resolve())
    assert "model_path" not in settings
    assert card.with_suffix("").read_bytes() == b"stage 2 model"
    relocated = Path(settings["prune_model_path"])
    assert relocated.is_relative_to(scratch) and relocated.read_bytes() == b"stage 1 model"
    assert Path(f"{relocated}.json").read_text() == prune_card.read_text()
    # the Settings default graph_dir need not exist when graph_extra does not read it
    original = source / "ranker.cbm.json"
    original.write_text(json.dumps({"settings": {"graph_dir": "data/kb/graph", "graph_extra": []}}))
    (tmp_path / "scratch2").mkdir()
    card = benchmark.prepare_scratch(kb, original, tmp_path / "scratch2")
    assert json.loads(card.read_text())["settings"]["graph_dir"] == "data/kb/graph"


def test_concurrent_probe_and_peak_sampler(benchmark, monkeypatch):
    def respond(request):
        port = request.url.host
        return httpx.Response(
            200,
            headers={"X-Lince-Bench-Worker": {"a": "1", "b": "2"}[port]},
            json={
                "kb_version": 3,
                "results": [{"id": "0", "kb_version": 3, "entities": [{"disambiguatedURL": Q42}]}],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(benchmark.httpx, "Client", lambda **kwargs: client)
    sizes = {1: iter([5, 9, 7]), 2: iter([4, 4, 4])}
    monkeypatch.setattr(
        benchmark,
        "worker_memory",
        lambda pid: {"pid": pid, "physical_footprint_bytes": next(sizes[pid], 1)},
    )
    seen, peak = [], {}
    with benchmark.peak_footprint([1, 2], peak, every=0.01):
        benchmark.observe_workers(["http://a", "http://b"], ["doc"], 3, seen, concurrent=True)
    assert [r["pid"] for r in seen] == [1, 2]
    assert peak["peak_footprint_bytes"][1] >= 5 and peak["peak_total_footprint_bytes"] >= 9


def test_refresh_scratch_clones_each_artefact_once(benchmark, monkeypatch, tmp_path):
    import json
    import shutil

    source = tmp_path / "source"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    kb = source / "kb.duckdb"
    for d in (Path(f"{kb}.index"), Path(f"{kb}.csr"), source / "types", source / "graph"):
        d.mkdir(parents=True)
    kb.touch()
    card = source / "ranker.cbm.json"
    card.with_suffix("").write_bytes(b"model")
    types, graph = str(source / "types"), str(source / "graph")
    card.write_text(
        json.dumps({"settings": {"type_path": types, "tcoh_path": types, "graph_dir": graph}})
    )
    calls = []

    def copy(src, target):
        calls.append(src)
        (shutil.copytree if src.is_dir() else shutil.copyfile)(src, target)

    monkeypatch.setattr(benchmark, "clone", copy)
    settings = json.loads(benchmark.prepare_scratch(kb, card, scratch).read_text())["settings"]
    assert settings["type_path"] == settings["tcoh_path"] == str(scratch / "types")
    assert settings["graph_dir"] == str(scratch / "graph")
    assert calls.count((source / "types").resolve()) == 1
