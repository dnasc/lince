"""Each `lince` subcommand through `main`, on the synthetic KB and the toy project (no data/kb)."""

import gzip
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import ANY

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from fastapi.testclient import TestClient

from lince.cli.main import main
from tests import marks
from tests.test_kb import BASE, R, nt

TOY = Path(__file__).parent.parent / "examples" / "toy_kg"
NEW_NT = f'<{R}Hamburg> <http://www.w3.org/2000/01/rdf-schema#label> "Hamburg" .\n'


def run(argv: list[str], capsys) -> dict:
    main(argv)
    return json.loads(capsys.readouterr().out)


@pytest.fixture
def kb_file(tmp_path, capsys) -> str:
    f = tmp_path / "base.nt"
    f.write_text(nt(BASE), encoding="utf-8")
    kb = str(tmp_path / "kb.duckdb")
    out = run(["--kb", kb, "ingest", str(f)], capsys)
    assert out["version"] == 0
    return kb


@pytest.fixture
def served(monkeypatch) -> list:
    """Stand-in for `uvicorn.run`; records each call. `os.environ` and the mmap switch are
    restored after the test."""
    calls: list = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: calls.append((app, kw)))
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr("lince.index.dense.set_mmap", lambda on: calls.append(("set_mmap", on)))
    return calls


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("cli") / "project"
    main(["build", str(TOY / "config.yaml"), "--out", str(root)])
    return root


@pytest.fixture(scope="module")
def trained(built, tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("cli_trained") / "project"
    shutil.copytree(built, root)
    corpus = TOY / "corpus"
    main(["prior", str(root), str(corpus / "train.jsonl")])
    main(
        [
            "train",
            str(root),
            str(corpus / "train.jsonl"),
            "--dev",
            str(corpus / "dev.jsonl"),
            "--iterations",
            "30",
            "--threads",
            "2",
        ]
    )
    return root


def test_kb_commands(kb_file, tmp_path, capsys, monkeypatch):
    assert run(["--kb", kb_file, "stats"], capsys)["version"] == 0
    request = json.dumps(marks.body("<entity>Berlin</entity> is big."))
    out = run(["--kb", kb_file, "disambiguate", request], capsys)
    assert out == {
        "kb_version": 0,
        "entities": [
            {"start": 0, "end": 6, "surface": "Berlin", "entity": R + "Berlin", "score": ANY}
        ],
    }
    stdin = json.dumps(marks.body("<entity>Angela Merkel</entity> spoke."))
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    out = run(["--kb", kb_file, "disambiguate", "-", "--algorithm", "prior"], capsys)
    assert [e["entity"] for e in out["entities"]] == [R + "Angela_Merkel"]
    request_file = tmp_path / "request.json"
    request_file.write_text(stdin, encoding="utf-8")
    out = run(["--kb", kb_file, "disambiguate", str(request_file), "--algorithm", "prior"], capsys)
    assert [e["entity"] for e in out["entities"]] == [R + "Angela_Merkel"]

    add = tmp_path / "add.nt"
    add.write_text(NEW_NT, encoding="utf-8")
    out = run(["--kb", kb_file, "delta", "--add", str(add), "--note", "hh"], capsys)
    assert out["version"] == 1
    assert "version" in run(["--kb", kb_file, "compact"], capsys)
    assert run(["--kb", kb_file, "stats"], capsys)["version"] == 1

    pem = tmp_path / "pem.parquet"
    pq.write_table(
        pa.table({"mention": ["Berlin", "Berlin"], "qid": ["Berlin", "Nowhere"], "count": [3, 1]}),
        pem,
    )
    out = run(["--kb", kb_file, "pem", str(pem)], capsys)
    assert out["pairs"] == 1 and out["keys"] == 1


def test_ingest_wikidata5m(tmp_path, capsys):
    root = tmp_path / "wd5m"
    (root / "alias").mkdir(parents=True)
    (root / "triples").mkdir()
    (root / "alias" / "wikidata5m_entity.txt").write_text("Q1\tAlpha\tA\nQ2\tBeta\n")
    (root / "triples" / "t.txt").write_text("Q1\tP17\tQ2\n")
    kb = str(tmp_path / "wd.duckdb")
    out = run(["--kb", kb, "--wikidata", "ingest", "--wd5m", str(root)], capsys)
    assert out["version"] == 0
    stats = run(["--kb", kb, "--wikidata", "stats"], capsys)
    assert stats["entities"] == 2


def test_delta_retry_with_the_same_batch_id_applies_nothing(kb_file, tmp_path, capsys):
    add = tmp_path / "add.nt"
    add.write_text(NEW_NT, encoding="utf-8")
    argv = ["--kb", kb_file, "delta", "--add", str(add), "--batch-id", "b1"]
    first = run(argv, capsys)
    assert (first["version"], first["batch_id"], first["duplicate"]) == (1, "b1", False)
    assert run(argv, capsys) == {"version": 1, "batch_id": "b1", "duplicate": True}
    assert run(["--kb", kb_file, "stats"], capsys)["version"] == 1


def test_delta_exits_4_when_the_commit_is_not_published(kb_file, tmp_path, capsys, monkeypatch):
    from lince.kb import versions

    def disk_full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(versions, "publish", disk_full)
    add = tmp_path / "add.nt"
    add.write_text(NEW_NT, encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["--kb", kb_file, "delta", "--add", str(add)])
    assert exc.value.code == 4
    out, err = capsys.readouterr()
    assert json.loads(out)["published"] is False and json.loads(out)["version"] == 1
    assert "not published" in err and "No space left" in err


def test_kb_command_errors(kb_file, tmp_path):
    with pytest.raises(SystemExit, match="--wikidata applies to --kb files"):
        main(["--project", str(tmp_path), "--wikidata", "stats"])
    with pytest.raises(SystemExit, match="give --kb FILE or --project DIR"):
        main(["stats"])
    with pytest.raises(SystemExit, match="--refresh needs --project DIR"):
        main(["--kb", kb_file, "delta", "--refresh"])
    with pytest.raises(SystemExit, match="annotate needs --project DIR"):
        main(["annotate", "in.jsonl", str(tmp_path / "out")])


def test_serve_kb_single_worker(kb_file, served):
    main(["--kb", kb_file, "serve", "--port", "9", "--serialize", "--writable"])
    [(app, kw)] = served
    assert kw == {"host": "127.0.0.1", "port": 9}
    client = TestClient(app)
    r = client.post("/disambiguate", json=marks.body("<entity>Berlin</entity>"))
    assert r.json()["entities"][0]["entity"] == R + "Berlin"
    assert client.post("/kb/compact").status_code == 200


def test_serve_kb_mmap_prewarms(kb_file, served, monkeypatch):
    warmed = []
    monkeypatch.setattr(
        "lince.serving.api.prewarm_mapped", lambda kb, s: warmed.append(s.algorithm)
    )
    main(["--kb", kb_file, "serve", "--mmap", "--algorithm", "prior"])
    assert served[0] == ("set_mmap", True) and warmed == ["prior"]
    assert TestClient(served[1][0]).get("/kb/stats").json()["version"] == 0


def test_serve_kb_workers_hand_over_through_the_environment(kb_file, served):
    argv = ["--kb", kb_file, "serve", "--workers", "3", "--dense", "d", "--dense-k", "4"]
    main([*argv, "--kge", "g", "--writable", "--threads-per-worker", "2"])
    assert served[0] == ("set_mmap", True)
    app, kw = served[1]
    assert app == "lince.serving.api:app_from_env"
    assert kw == {"factory": True, "workers": 3, "host": "127.0.0.1", "port": 8080}
    env = os.environ
    assert env["LINCE_KB"] == kb_file and env["LINCE_WIKIDATA"] == "0"
    assert (env["LINCE_MMAP"], env["LINCE_WRITABLE"]) == ("1", "1")
    assert env["OMP_NUM_THREADS"] == env["RAYON_NUM_THREADS"] == "2"
    s = json.loads(env["LINCE_SETTINGS"])
    assert (s["dense_path"], s["dense_k"], s["dense_pool"], s["kge_path"]) == ("d", 4, 5000, "g")
    with pytest.raises(SystemExit, match="needs the in-memory index"):
        main(["--kb", kb_file, "serve", "--workers", "2", "--no-mmap", "--no-index"])


def test_project_build_refuses_unknown_artefacts_and_bad_config(tmp_path):
    with pytest.raises(SystemExit, match=r"unknown artefact \['nope'\]"):
        main(["build", str(TOY / "config.yaml"), "--only", "dense,nope"])
    bad = tmp_path / "bad.yaml"
    bad.write_text("bogus_key: 1\n")
    with pytest.raises(SystemExit, match="^error: "):
        main(["build", str(bad), "--out", str(tmp_path / "p")])


def test_build_without_the_config_file_is_one_line(tmp_path):
    r = subprocess.run(
        [sys.executable, "-m", "lince.cli.main", "build", str(tmp_path / "nonexist.yaml")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 1
    assert r.stderr == f"error: {tmp_path / 'nonexist.yaml'}: no such file\n"
    with pytest.raises(SystemExit, match="nonexist.yaml: no such file"):
        main(["build", str(tmp_path / "nonexist.yaml")])


@pytest.mark.parametrize("command", ["prior", "train"])
def test_missing_corpus_is_one_line(built, tmp_path, command):
    with pytest.raises(SystemExit) as exc:
        main([command, str(built), str(tmp_path / "nofile.jsonl")])
    assert exc.value.code == f"error: {tmp_path / 'nofile.jsonl'}: no such file or directory"


def test_delta_without_its_input_is_one_line(built, tmp_path):
    root = tmp_path / "p"
    shutil.copytree(built, root)
    with pytest.raises(SystemExit) as exc:
        main(["--project", str(root), "delta", "--add", str(tmp_path / "nofile.nt")])
    assert exc.value.code == (
        f"error: {tmp_path / 'nofile.nt'}: no such file or directory "
        "(check the paths given to --add / --remove)"
    )
    with pytest.raises(SystemExit, match="is a directory; give its files or a glob"):
        main(["--project", str(root), "delta", "--add", str(tmp_path)])


@pytest.mark.parametrize("name", ["kg/a/b/new.nt.gz", "we[ird].nt"])
def test_delta_accepts_recursive_globs_and_literal_brackets(built, tmp_path, capsys, name):
    root = tmp_path / "p"
    shutil.copytree(built, root)
    f = tmp_path / name
    f.parent.mkdir(parents=True, exist_ok=True)
    data = (TOY / "kg" / "delta.nt").read_bytes()
    f.write_bytes(gzip.compress(data) if name.endswith(".gz") else data)
    given = str(tmp_path / "kg" / "**" / "*.nt.gz") if name.endswith(".gz") else str(f)
    assert run(["--project", str(root), "delta", "--add", given], capsys)["version"] == 1


def test_internal_errors_keep_their_traceback(built, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("bug")

    monkeypatch.setattr("lince.project.training.build_prior", boom)
    with pytest.raises(RuntimeError, match="bug"):
        main(["prior", str(built), str(TOY / "corpus" / "train.jsonl")])


def test_project_build_info_and_rebuild(built, capsys):
    assert run(["info", str(built)], capsys)["profiles"]["classic"] == "ready"
    out = run(["build", str(TOY / "config.yaml"), "--out", str(built), "--json"], capsys)
    assert out["project"] == str(built)
    assert {s["status"] for s in out["steps"] if s["name"] != "team"} == {"skipped"}
    assert next(s["status"] for s in out["steps"] if s["name"] == "team") == "disabled"


def test_build_and_prior_print_a_summary_and_the_report_behind_json(built, tmp_path, capsys):
    root = tmp_path / "p"
    shutil.copytree(built, root)
    main(["build", str(TOY / "config.yaml"), "--out", str(root)])
    [line] = capsys.readouterr().out.splitlines()
    assert line == (
        f"project in {root}: 7 skipped, 1 disabled; ready profiles: classic (--json: full report)"
    )
    corpus = str(TOY / "corpus" / "train.jsonl")
    main(["prior", str(root), corpus])
    [line] = capsys.readouterr().out.splitlines()
    assert line.startswith(f"prior in {root / 'prior'}: ") and " pairs / " in line
    report = run(["prior", str(root), corpus, "--json"], capsys)
    assert report["summary"] in line and report["sources"][0]["path"] == corpus


def test_project_train_evaluate_and_features_card(trained, tmp_path, capsys):
    out = run(["evaluate", str(trained), str(TOY / "corpus" / "test.jsonl")], capsys)
    assert set(out) == {"classic", "fast"}
    assert out["fast"]["accuracy"] > out["classic"]["accuracy"]
    card = json.loads((trained / "manifest.json").read_text())["models"]["ranker"]["path"]
    dest = tmp_path / "f.json"
    main(["features", "--out", str(dest), "--card", str(trained / card)])
    assert capsys.readouterr().out.strip() == str(dest)
    assert json.loads(dest.read_text())["columns"]


def test_train_prints_a_summary_and_the_report_behind_json(trained, tmp_path, capsys):
    root = tmp_path / "p"
    shutil.copytree(trained, root)
    corpus = str(TOY / "corpus" / "train.jsonl")
    argv = ["train", str(root), corpus, "--iterations", "5", "--threads", "2"]
    main(argv)
    [line] = capsys.readouterr().out.splitlines()
    assert line.startswith(f"models in {root / 'models'}: dev accuracy ")
    assert "ranker 0." in line and line.endswith("(--json: full report)")
    report = run([*argv, "--json"], capsys)
    assert report["ranker"]["top_features"] and report["dev_docs"] > 0


def test_project_delta_refresh_and_serve(built, tmp_path, capsys, served):
    root = tmp_path / "p"
    shutil.copytree(built, root)
    delta = str(TOY / "kg" / "delta.nt")
    out = run(["--project", str(root), "delta", "--add", delta, "--refresh"], capsys)
    assert out["version"] == 1
    # the delta refreshed the artefacts in the same version, so nothing is left to refresh
    assert run(["refresh", str(root)], capsys) == {"mode": "current"}

    os.environ["LINCE_BATCH_ENGINE"] = "rust"
    with pytest.raises(SystemExit, match="LINCE_BATCH_ENGINE=rust is not possible: algorithm"):
        main(["--project", str(root), "--profile", "classic", "serve", "--model-dir", "m"])
    del os.environ["LINCE_BATCH_ENGINE"]
    main(["--project", str(root), "--profile", "classic", "serve"])
    [(app, _kw)] = served
    r = TestClient(app).post("/disambiguate", json=marks.body("<entity>Santos</entity> venceu."))
    assert r.status_code == 200 and r.json()["kb_version"] == 1
    docs = [
        marks.body("<entity>Santos</entity> venceu."),
        {"text": "x", "mentions": [{"start": 0, "end": 2}]},
    ]
    r = TestClient(app).post("/disambiguate/batch", json={"documents": docs})
    assert [("error" in x) for x in r.json()["results"]] == [False, True]


def test_delta_exits_3_when_the_refresh_is_refused(built, tmp_path, capsys):
    root = tmp_path / "p"
    shutil.copytree(built, root)
    manifest = json.loads((root / "manifest.json").read_text())
    manifest.setdefault("refresh", {})["version"] = 5  # artefacts newer than the KB
    (root / "manifest.json").write_text(json.dumps(manifest))
    delta = str(TOY / "kg" / "delta.nt")
    with pytest.raises(SystemExit) as exc:
        main(["--project", str(root), "delta", "--add", delta, "--refresh"])
    assert exc.value.code == 3
    out = json.loads(capsys.readouterr().out)
    assert out["version"] == 1 and out["refresh"]["needs_full"] is True


def test_project_serve_workers(built, served):
    argv = ["--project", str(built), "--profile", "classic", "serve", "--workers", "2"]
    os.environ["LINCE_BATCH_THREADS"] = "3"
    main([*argv, "--dense", "d", "--dense-k", "4", "--kge", "g", "--max-depth", "1"])
    app, kw = served[-1]
    assert app == "lince.serving.api:app_from_env" and kw["workers"] == 2
    assert os.environ["LINCE_BATCH_THREADS"] == "3"  # the user's value, not the per-worker cap
    assert os.environ["LINCE_MODEL_DIR"] == ""
    assert os.environ["LINCE_PROJECT"] == str(built) and os.environ["LINCE_PROFILE"] == "classic"
    assert json.loads(os.environ["LINCE_SETTINGS"]) == {
        "max_depth": 1,
        "dense_path": "d",
        "dense_k": 4,
        "dense_pool": 5000,
        "kge_path": "g",
    }
    main([*argv, "--model-dir", "m2v"])
    assert os.environ["LINCE_MODEL_DIR"] == "m2v"
    with pytest.raises(SystemExit, match="needs the in-memory index"):
        main(["--project", str(built), "serve", "--workers", "2", "--serialize"])
    with pytest.raises(SystemExit, match="ranker"):
        main(["--project", str(built), "--profile", "fast", "serve", "--workers", "2"])


def test_worker_app_reads_the_handover(kb_file, built, tmp_path, served):
    from lince.serving.api import app_from_env

    main(["--kb", kb_file, "serve", "--workers", "2", "--max-depth", "1"])
    r = TestClient(app_from_env()).post("/disambiguate", json=marks.body("<entity>Berlin</entity>"))
    assert r.json()["entities"][0]["entity"] == R + "Berlin"
    root = tmp_path / "p"  # a copy: the served KB stays open
    shutil.copytree(built, root)
    main(["--project", str(root), "--profile", "classic", "serve", "--workers", "2"])
    r = TestClient(app_from_env()).post("/disambiguate", json=marks.body("<entity>Santos</entity>"))
    assert r.status_code == 200 and r.json()["entities"]
    assert os.environ["LINCE_BATCH_THREADS"] == "1"
    docs = {"documents": [marks.body("<entity>Santos</entity>")]}
    r = TestClient(app_from_env()).post("/disambiguate/batch", json=docs)
    assert r.json()["results"][0]["entities"]
    del os.environ["LINCE_PROJECT"], os.environ["LINCE_KB"]
    with pytest.raises(RuntimeError, match="LINCE_KB or LINCE_PROJECT"):
        app_from_env()


def test_project_serve_mmap_prewarms(built, tmp_path, served, monkeypatch):
    root = tmp_path / "p"  # a copy: the served KB stays open
    shutil.copytree(built, root)
    warmed = []
    monkeypatch.setattr(
        "lince.serving.api.prewarm_mapped", lambda kb, s: warmed.append(s.algorithm)
    )
    main(["--project", str(root), "--profile", "classic", "serve", "--mmap"])
    assert served[0] == ("set_mmap", True) and len(warmed) == 1
    assert TestClient(served[1][0]).get("/kb/stats").status_code == 200


def test_experiment_dry_run_and_run(tmp_path, capsys, monkeypatch):
    exp = tmp_path / "t.yaml"
    exp.write_text(
        yaml.safe_dump(
            {"name": "t", "base": {"settings": {}}, "variants": ["-graph", "-graph -coref"]}
        )
    )
    main(["experiment", str(exp), "--dry-run"])
    lines = capsys.readouterr().out.splitlines()
    assert [x.split(":")[0] for x in lines] == ["base", "-graph", "-graph -coref"]
    assert all("features, extraction group" in x for x in lines)

    calls = []
    monkeypatch.setattr(
        "lince.experiments.runner.run_experiment", lambda e, **kw: calls.append((e, kw))
    )
    main(["experiment", str(exp), "--seeds", "3,4", "--no-cache", "--select-only", "--out", "o"])
    [(e, kw)] = calls
    assert e.name == "t"
    assert kw == {"select_only": True, "use_cache": False, "seeds": [3, 4], "out_dir": "o"}


@pytest.mark.parametrize(
    "request_",
    [
        '{"text": "<entity>Berlin</entity> is big."}',  # no mentions: marks are not parsed
        '{"text": "Berlin", "mentions": [{"start": 0, "end": 7}]}',
        '{"text": "Berlin", "mentions": [{"start": 0, "end": 6, "type": "LOC"}]}',
        "{not json",
    ],
)
def test_disambiguate_refuses_a_bad_request(kb_file, request_):
    with pytest.raises(SystemExit, match="^error: "):
        main(["--kb", kb_file, "disambiguate", request_])


@pytest.mark.parametrize("kind", ["missing", "directory", "array", "number"])
def test_disambiguate_refuses_an_unreadable_or_non_object_request_file(kb_file, tmp_path, kind):
    path = tmp_path / "request.json"
    if kind == "directory":
        path.mkdir()
    elif kind != "missing":
        path.write_text("[1]" if kind == "array" else "1", encoding="utf-8")
    with pytest.raises(SystemExit, match="^error: "):
        main(["--kb", kb_file, "disambiguate", str(path)])
    with pytest.raises(SystemExit, match="^error: "):
        main(["--kb", kb_file, "disambiguate", "[1]"])


def test_disambiguate_answers_in_the_order_of_the_request(kb_file, capsys):
    request = {
        "text": "Angela Merkel in Berlin",
        "mentions": [{"start": 17, "end": 23}, {"start": 0, "end": 13}],
    }
    out = run(["--kb", kb_file, "disambiguate", json.dumps(request)], capsys)
    assert [e["surface"] for e in out["entities"]] == ["Berlin", "Angela Merkel"]
