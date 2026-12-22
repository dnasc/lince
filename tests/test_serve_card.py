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
from tests import marks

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


def test_card_root_override_for_a_card_copied_away(tmp_path, monkeypatch, caplog):
    from lince.ranking import modelcard

    monkeypatch.setattr(modelcard, "_GIVEN_ROOTS", set())
    assets = tmp_path / "assets"
    (assets / "data" / "kb" / "types").mkdir(parents=True)
    card = _card(tmp_path / "copied" / "r.cbm", type_path="data/kb/types")
    with pytest.raises(ValueError, match="--card-root names another directory"):
        serving_settings(str(card))
    with pytest.raises(ValueError, match=r"\['data/kb/types'\] are not under --card-root"):
        serving_settings(str(card), str(tmp_path))
    with caplog.at_level(logging.INFO, logger="lince.ranking.modelcard"):
        s = serving_settings(str(card), str(assets))
    assert s.type_path == str(assets / "data" / "kb" / "types")
    assert f"resolve against {assets}" in caplog.text
    check_model_card(str(tmp_path / "copied" / "r.cbm"), ("a",), s)
    serving_settings(str(card), str(assets))
    assert {assets} == modelcard._GIVEN_ROOTS


@pytest.mark.parametrize(
    ("now", "refused"),
    [
        ({**FP, "version": 0, "labels": 6}, r"older than the card's 2"),
        (
            {**FP, "version": 2, "labels": 6},
            r"differs from training at version 2 .*'labels': \(5, 6\)",
        ),
        ({**FP, "version": 2, "label_chars": 9}, None),  # a key the card does not record
        ({**FP, "version": 3, "labels": 6, "edges": 9}, None),  # deltas since training
    ],
)
def test_card_kb_fingerprint(tmp_path, caplog, now, refused):
    card = tmp_path / "r.cbm.json"
    card.write_text(json.dumps({"kb": {"fingerprint": {**FP, "version": 2}}}))
    with caplog.at_level(logging.WARNING):
        if refused is None:
            check_card_kb(str(card), now)
            assert ("deltas since training" in caplog.text) == (now["version"] == 3)
            return
        with pytest.raises(ValueError, match=refused):
            check_card_kb(str(card), now)
        check_card_kb(str(card), now, allow_mismatch=True)
    assert "served anyway" in caplog.text


def test_card_kb_fingerprint_must_be_recorded(tmp_path):
    card = tmp_path / "r.cbm.json"
    card.write_text(json.dumps({"settings": {}}))
    with pytest.raises(ValueError, match="records no KB fingerprint"):
        check_card_kb(str(card), FP)
    card.write_text(json.dumps({"kb": "wd5m.duckdb"}))
    with pytest.raises(ValueError, match="kb is not an object"):
        check_card_kb(str(card), FP)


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


def test_serve_refuses_a_card_trained_on_another_kb(toy, tmp_path, monkeypatch, caplog, capsys):
    import uvicorn

    from lince.cli.main import main
    from lince.serving.api import app_from_env

    fp = json.loads(Path(model_card_path(toy.settings("fast").model_path)).read_text())["kb"]
    card = str(_standalone(toy, tmp_path, kb={"fingerprint": {**fp["fingerprint"], "edges": 1}}))
    serve = ["--kb", str(toy.kb_path), "serve", "--model-card", card]
    monkeypatch.setenv("LINCE_BATCH_ENGINE", "python")
    with pytest.raises(SystemExit, match=r"KB differs from training at version 0 .*'edges'"):
        main(serve)
    ran = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **_: ran.append(app))
    with caplog.at_level(logging.WARNING):
        main([*serve, "--allow-kb-mismatch"])
    assert ran and "served anyway" in caplog.text
    assert f"artefact paths resolve against {tmp_path}" in capsys.readouterr().err
    monkeypatch.setenv("LINCE_KB", str(toy.kb_path))
    monkeypatch.setenv("LINCE_MODEL_CARD", card)
    with pytest.raises(ValueError, match="KB differs from training"):
        app_from_env()


def test_model_dir_without_a_card_is_refused(tmp_path, monkeypatch):
    from lince.cli.main import main
    from lince.serving.api import app_from_env

    with pytest.raises(SystemExit, match="--model-dir with --kb needs --model-card"):
        main(["--kb", "kb.duckdb", "serve", "--model-dir", str(tmp_path)])
    for flag in (["--allow-kb-mismatch"], ["--card-root", str(tmp_path)]):
        with pytest.raises(SystemExit, match="--card-root apply to --model-card"):
            main(["--kb", "kb.duckdb", "serve", *flag])
        with pytest.raises(SystemExit, match="apply to --kb files"):
            main(["serve", "--project", str(tmp_path), *flag])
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


def _spawn(kb: Path, card: Path, cwd: Path, log: Path):
    from tests.test_kb_delta import free_port

    port = free_port()
    argv = ["--kb", str(kb), "serve", "--model-card", str(card), "--workers", "2"]
    server = subprocess.Popen(
        [sys.executable, "-m", "tests.card_worker_app", *argv, "--port", str(port)],
        cwd=cwd,
        env={
            **os.environ,
            "LINCE_BATCH_ENGINE": "rust",
            "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
        },
        stdout=subprocess.DEVNULL,
        stderr=log.open("w"),
    )
    return server, f"http://127.0.0.1:{port}", log


def _wait_ready(server, base: str, log: Path) -> None:
    import httpx

    deadline = time.monotonic() + 90
    while True:
        try:
            if httpx.get(f"{base}/kb/stats", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        if server.poll() is not None:
            pytest.fail(f"server exited: {log.read_text()[-2000:]}")
        assert time.monotonic() < deadline, "server did not start"
        time.sleep(0.2)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes to a read-only directory")
def test_spawned_workers_serve_a_card_from_another_cwd_on_a_read_only_mount(toy, tmp_path):
    """Two real uvicorn workers, a card with relative artefact paths, a cwd that does not resolve
    them, and a model directory where the CatBoost JSON cannot be written."""
    pytest.importorskip("lince_core")
    import httpx

    from lince.serving.api import create_app
    from tests.test_rust_engine import REFRESH_TEXTS

    texts = ["O <entity>Santos</entity> venceu.", *REFRESH_TEXTS]
    kb = toy.kb(read_only=True)
    with TestClient(create_app(kb, disambiguator=toy.disambiguator(kb, "fast"))) as client:
        want = _items([client.post("/disambiguate", json=marks.body(t)).json() for t in texts])
    kb.close()
    assert any(r["entities"] for r in want)

    card = _standalone(toy, tmp_path / "assets")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    kb_dir = card.parent
    kb_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
    server, base, log = _spawn(toy.kb_path, card, elsewhere, tmp_path / "server.log")
    try:
        _wait_ready(server, base, log)
        documents = [marks.body(t) for t in texts]
        pids = set()
        deadline = time.monotonic() + 60
        while len(pids) < 2 and time.monotonic() < deadline:
            # a fresh connection each round; which worker accepts it is up to the kernel
            with httpx.Client(base_url=base, timeout=30) as c:
                singles = [c.post("/disambiguate", json=d) for d in documents]
                batch = c.post("/disambiguate/batch", json={"documents": documents})
                batch.raise_for_status()
                assert _items([r.json() for r in singles]) == want
                assert _items(batch.json()["results"]) == want
                pids |= {int(r.headers["X-Test-Worker"]) for r in (*singles, batch)}
            time.sleep(0.05)
        assert len(pids) == 2 and server.pid not in pids, pids
        assert not (kb_dir / "ranker.model.json").exists()
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        kb_dir.chmod(stat.S_IRWXU)


def test_docker_entrypoint_passes_the_card_options(tmp_path):
    fake = tmp_path / "lince"
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    env = {
        "PATH": f"{tmp_path}:/usr/bin:/bin",
        "LINCE_HOST": "127.0.0.1",
        "LINCE_PORT": "8080",
        "LINCE_WORKERS": "2",
        "LINCE_KB": "/lince/data/kb/wd5m.duckdb",
        "LINCE_MODEL_CARD": "/lince/data/kb/r.cbm.json",
        "LINCE_CARD_ROOT": "/lince",
        "LINCE_ALLOW_KB_MISMATCH": "1",
    }
    entrypoint = Path(__file__).resolve().parents[1] / "docker" / "entrypoint.sh"
    out = subprocess.run(
        ["/bin/sh", str(entrypoint), "--mmap"], env=env, capture_output=True, text=True, check=True
    ).stdout.split("\n")
    args = " ".join(out)
    assert "--allow-kb-mismatch" in out and "--card-root /lince" in args
    assert out[-2] == "--mmap"
    env["LINCE_ALLOW_KB_MISMATCH"] = "0"
    del env["LINCE_CARD_ROOT"]
    out = subprocess.run(
        ["/bin/sh", str(entrypoint)], env=env, capture_output=True, text=True, check=True
    ).stdout.split("\n")
    assert "--allow-kb-mismatch" not in out and "--card-root" not in out
