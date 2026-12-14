"""Standalone ranker cards: KB fingerprint, unknown settings, artefact paths, real workers."""

import dataclasses
import json
import logging
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lince.core.settings import Settings
from lince.ranking.modelcard import (
    check_card_kb,
    check_model_card,
    model_card_path,
    serving_settings,
)

FP = {"version": 0, "entities": 3, "labels": 5, "edges": 2, "types": 1, "redirects": 0, "pem": 4}


def _card(model: Path, **settings) -> Path:
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"")
    card = Path(model_card_path(str(model)))
    stored = {**dataclasses.asdict(Settings()), **settings}
    card.write_text(json.dumps({"features": ["a"], "settings": stored, "kb": {"fingerprint": FP}}))
    return card


def test_card_paths_resolve_against_the_card_root_not_the_cwd(tmp_path, monkeypatch):
    root = tmp_path / "assets"
    (root / "data" / "kb" / "kge").mkdir(parents=True)
    (root / "data" / "kb" / "graph").mkdir()
    card = _card(
        root / "data" / "kb" / "r.cbm",
        kge_path="data/kb/kge",
        graph_extra=["pr"],
        tcoh_path="data/kb/types",
    )
    monkeypatch.chdir(tmp_path)
    s = serving_settings(str(card.relative_to(tmp_path)))
    model = str(root / "data" / "kb" / "r.cbm")
    assert s.model_path == model
    assert (s.kge_path, s.graph_dir) == (
        str(root / "data" / "kb" / "kge"),
        str(root / "data" / "kb" / "graph"),
    )
    # unused by this card (no "tc"), so not required to exist, but still not cwd-relative
    assert s.tcoh_path == str(root / "data" / "kb" / "types")
    assert s.algorithm == "ranker" and s.graph_extra == ("pr",)
    # the check at load time compares the card's relative paths with the resolved ones
    no_kge = dataclasses.replace(s, kge_path=None)  # the synthetic card has no FastRP card
    check_model_card(model, ("a",), no_kge)
    with pytest.raises(ValueError, match="tcoh_path"):
        check_model_card(model, ("a",), dataclasses.replace(no_kge, tcoh_path="elsewhere"))


def test_card_with_missing_artefacts_or_unknown_settings_is_refused(tmp_path):
    card = _card(tmp_path / "r.cbm", kge_path="data/kb/kge")
    with pytest.raises(ValueError, match=r"artefacts \['data/kb/kge'\] are not under"):
        serving_settings(str(card))
    card = _card(tmp_path / "u.cbm", kge_pathh="kge", second_pass=False)
    with pytest.raises(ValueError, match=r"unknown to this version of lince: \['kge_pathh'\]"):
        serving_settings(str(card))


def test_card_kb_fingerprint(tmp_path, caplog):
    card = str(_card(tmp_path / "r.cbm"))
    check_card_kb(card, {**FP, "label_chars": 9})  # a key the card does not record
    with pytest.raises(ValueError, match=r"KB differs from training .*'labels': \(5, 6\)"):
        check_card_kb(card, {**FP, "labels": 6})
    with caplog.at_level(logging.WARNING):
        check_card_kb(card, {**FP, "labels": 6}, allow_mismatch=True)
    assert "served anyway" in caplog.text
    Path(card).write_text(json.dumps({"settings": {}}))
    with pytest.raises(ValueError, match="records no KB fingerprint"):
        check_card_kb(card, FP)


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    from tests.test_annotate import toy_project

    return toy_project(tmp_path_factory.mktemp("card") / "toy", no_dense=True)


def _standalone(toy, root: Path, **card_changes) -> Path:
    """The toy ranker as a standalone card whose artefact paths are relative to ``root``."""
    models = Path(toy.settings("fast").model_path).parent
    kb_dir = root / "data" / "kb"
    kb_dir.mkdir(parents=True)
    for name in ("ranker.cbm", "prune.cbm", "prune.cbm.json"):
        shutil.copy(models / name, kb_dir / name)
    shutil.copytree(toy.root / "kge", kb_dir / "kge")
    card = json.loads((models / "ranker.cbm.json").read_text())
    card["settings"].update(kge_path="data/kb/kge", prune_model_path="data/kb/prune.cbm")
    card.update(card_changes)
    (kb_dir / "ranker.cbm.json").write_text(json.dumps(card))
    return kb_dir / "ranker.cbm.json"


def test_serve_refuses_a_card_trained_on_another_kb(toy, tmp_path, monkeypatch, caplog):
    import uvicorn

    from lince.cli.main import main
    from lince.serving.api import app_from_env

    fp = json.loads(Path(model_card_path(toy.settings("fast").model_path)).read_text())["kb"]
    card = str(_standalone(toy, tmp_path, kb={"fingerprint": {**fp["fingerprint"], "edges": 1}}))
    serve = ["--kb", str(toy.kb_path), "serve", "--model-card", card]
    monkeypatch.setenv("LINCE_BATCH_ENGINE", "python")
    with pytest.raises(SystemExit, match=r"KB differs from training .*'edges': \(1, "):
        main(serve)
    ran = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **_: ran.append(app))
    with caplog.at_level(logging.WARNING):
        main([*serve, "--allow-kb-mismatch"])
    assert ran and "served anyway" in caplog.text
    monkeypatch.setenv("LINCE_KB", str(toy.kb_path))
    monkeypatch.setenv("LINCE_MODEL_CARD", card)
    with pytest.raises(ValueError, match="KB differs from training"):
        app_from_env()


def test_model_dir_without_a_card_is_refused(tmp_path, monkeypatch):
    from lince.cli.main import main
    from lince.serving.api import app_from_env

    with pytest.raises(SystemExit, match="--model-dir with --kb needs --model-card"):
        main(["--kb", "kb.duckdb", "serve", "--model-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="--allow-kb-mismatch applies to --model-card"):
        main(["--kb", "kb.duckdb", "serve", "--allow-kb-mismatch"])
    with pytest.raises(SystemExit, match="apply to --kb files"):
        main(["serve", "--project", str(tmp_path), "--allow-kb-mismatch"])
    monkeypatch.setenv("LINCE_KB", "kb.duckdb")
    monkeypatch.setenv("LINCE_MODEL_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="LINCE_MODEL_DIR with LINCE_KB needs LINCE_MODEL_CARD"):
        app_from_env()


def _items(results):
    return [
        {
            "kb_version": x["kb_version"],
            "entities": [{**e, "score": round(e["score"], 6)} for e in x["entities"]],
        }
        for x in results
    ]


def test_spawned_workers_serve_a_card_from_another_cwd_on_a_read_only_mount(toy, tmp_path):
    """Real uvicorn workers, a card with relative artefact paths, a cwd that does not resolve
    them, and a model directory where the CatBoost JSON cannot be written."""
    pytest.importorskip("lince_core")
    import httpx

    from lince.serving.api import create_app
    from tests.test_kb_delta import free_port
    from tests.test_rust_engine import REFRESH_TEXTS

    texts = ["O <entity>Santos</entity> venceu.", *REFRESH_TEXTS]
    kb = toy.kb(read_only=True)
    with TestClient(create_app(kb, disambiguator=toy.disambiguator(kb, "fast"))) as client:
        want = _items([client.post("/disambiguate", json={"text": t}).json() for t in texts])
    kb.close()
    assert any(r["entities"] for r in want)

    card = _standalone(toy, tmp_path / "assets")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    kb_dir = card.parent
    kb_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
    port = free_port()
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "lince.cli.main",
            "--kb",
            str(toy.kb_path),
            "serve",
            "--model-card",
            str(card),
            "--workers",
            "2",
            "--port",
            str(port),
        ],
        cwd=elsewhere,
        env={**os.environ, "LINCE_BATCH_ENGINE": "rust"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 90
        while True:
            try:
                if httpx.get(f"{base}/kb/stats", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if server.poll() is not None:
                pytest.fail(f"server exited: {server.communicate()[1][-2000:]}")
            assert time.monotonic() < deadline, "server did not start"
            time.sleep(0.2)
        documents = [{"text": t} for t in texts]
        for _ in range(6):  # fresh connections spread over both workers
            with httpx.Client(base_url=base, timeout=30) as c:
                singles = [c.post("/disambiguate", json=d).json() for d in documents]
                batch = c.post("/disambiguate/batch", json={"documents": documents})
                batch.raise_for_status()
                assert _items(singles) == want
                assert _items(batch.json()["results"]) == want
        assert not (kb_dir / "ranker.model.json").exists()
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        kb_dir.chmod(stat.S_IRWXU)
