"""``lince annotate`` end to end on the toy KG: both input formats, partitioning, resume, Rust vs Python."""

from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from lince.cli.main import main
from lince.core.document import Document, Mention
from lince.corpus.format import read_corpus, write_corpus, write_parquet
from lince.engines.annotate import annotate_corpus, open_engine, output_schema
from lince.index import dense
from lince.project.builder import build_project
from lince.project.project import Project, ProjectError
from lince.project.training import build_prior, train_project

TOY = Path(__file__).parent.parent / "examples" / "toy_kg"
TEST = TOY / "corpus" / "test.jsonl"


def quiet(_m) -> None:
    pass


def toy_project(root: Path, no_dense: bool) -> Project:
    cfg = TOY / "config.yaml"
    root.mkdir(parents=True, exist_ok=True)
    if no_dense:  # the Rust engine needs a local model2vec encoder for the dense stage; the toy has the hash encoder
        text = (
            cfg.read_text()
            .replace("[kg/toy.ttl]", f"[{TOY / 'kg' / 'toy.ttl'}]")
            .replace("\ntrain:", "\ntrain:\n  use: [kge]")
        )
        cfg = root / "config.yaml"
        cfg.write_text(text)
    proj, _ = build_project(cfg, root / "project", log=quiet)
    build_prior(proj, [TOY / "corpus" / "train.jsonl"])
    train_project(
        proj,
        TOY / "corpus" / "train.jsonl",
        TOY / "corpus" / "dev.jsonl",
        log=quiet,
        iterations=60,
        prior_folds=2,
        threads=2,
    )
    return Project.open(proj.root)


@pytest.fixture(scope="module")
def project(tmp_path_factory) -> Project:
    return toy_project(tmp_path_factory.mktemp("annot"), no_dense=False)


def predictions(out) -> list[dict]:
    return ds.dataset(out, format="parquet").to_table().to_pylist()


def flat(rows: list[dict]) -> list[tuple]:
    return [
        (r["id"], m["start"], m["end"], m["uri"], round(m["score"], 6))
        for r in rows
        for m in r["mentions"]
    ]


def test_annotate_jsonl_and_parquet_inputs_agree(project, tmp_path):
    docs = read_corpus(TEST)
    write_corpus(docs, tmp_path / "in.parquet")
    write_parquet(docs[:25], tmp_path / "indir" / "a.parquet")
    write_parquet(docs[25:], tmp_path / "indir" / "b.parquet")
    runs = {}
    for name, src in (
        ("jsonl", TEST),
        ("parquet", tmp_path / "in.parquet"),
        ("dir", tmp_path / "indir"),
    ):
        res = annotate_corpus(
            project, src, tmp_path / name, "fast", batch_size=7, threads=2, log=quiet
        )
        assert res["docs"] == 50 and res["engine"] == "python" and res["docs_per_s"] > 0
        runs[name] = predictions(tmp_path / name)
    assert flat(runs["jsonl"]) == flat(runs["parquet"]) == flat(runs["dir"])
    rows = runs["jsonl"]
    assert [r["id"] for r in rows] == [d.id for d in docs]  # order kept
    for r, d in zip(rows, docs, strict=True):
        assert r["text"] == d.text
        assert [
            (m["start"], m["end"], m["surface"], m["tag"], m["entity"]) for m in r["mentions"]
        ] == [(m.start, m.end, m.surface, m.tag, m.gold) for m in d.mentions]
    ments = [m for r in rows for m in r["mentions"]]
    assert all(m["n_candidates"] is not None for m in ments)
    linked = [m for m in ments if m["entity"]]
    assert (
        sum(m["uri"] == m["entity"] for m in linked) / len(linked) > 0.6
    )  # the trained ranker works
    assert (
        pq.read_schema(tmp_path / "jsonl" / "part-00000.parquet")
        .remove_metadata()
        .equals(output_schema())
    )


def test_partitioning_resume_and_options(project, tmp_path):
    out = tmp_path / "parts"
    res = annotate_corpus(project, TEST, out, partition_rows=20, batch_size=6, threads=1, log=quiet)
    assert res["parts_written"] == 3
    names = sorted(p.name for p in out.glob("part-*.parquet"))
    assert names == ["part-00000.parquet", "part-00001.parquet", "part-00002.parquet"]
    assert [pq.ParquetFile(out / n).metadata.num_rows for n in names] == [20, 20, 10]
    assert not list(out.glob("*.tmp"))
    full = predictions(out)
    with pytest.raises(ProjectError, match="--resume"):
        annotate_corpus(project, TEST, out, partition_rows=20, log=quiet)
    # interrupted run: the last part is missing; resume writes only that one
    (out / "part-00002.parquet").unlink()
    first = (out / "part-00000.parquet").stat().st_mtime_ns
    res = annotate_corpus(project, TEST, out, partition_rows=20, resume=True, log=quiet)
    assert (res["parts_skipped"], res["parts_written"], res["docs"]) == (2, 1, 10)
    assert (out / "part-00000.parquet").stat().st_mtime_ns == first
    assert predictions(out) == full
    with pytest.raises(ProjectError, match="other inputs or settings"):
        annotate_corpus(project, TEST, out, partition_rows=25, resume=True, log=quiet)
    # no text column
    res = annotate_corpus(project, TEST, tmp_path / "notext", include_text=False, log=quiet)
    assert "text" not in ds.dataset(tmp_path / "notext").schema.names and res["docs"] == 50
    # classic profile and bad arguments
    annotate_corpus(project, TEST, tmp_path / "classic", "classic", log=quiet)
    assert len(predictions(tmp_path / "classic")) == 50
    with pytest.raises(ProjectError, match="rust"):
        annotate_corpus(project, TEST, tmp_path / "r", "classic", engine="rust", log=quiet)
    with pytest.raises(ProjectError, match="positive"):
        annotate_corpus(project, TEST, tmp_path / "z", batch_size=0, log=quiet)


def test_unlabelled_input_and_cli(project, tmp_path, capsys):
    """Gold is optional: mentions without entity / tag still get predictions; the CLI prints throughput."""
    docs = read_corpus(TEST)[:10]
    bare = [
        Document(d.id, d.text, [Mention(m.start, m.end, m.surface) for m in d.mentions])
        for d in docs
    ]
    write_corpus(bare, tmp_path / "bare.parquet")
    main(
        [
            "--project",
            str(project.root),
            "annotate",
            str(tmp_path / "bare.parquet"),
            str(tmp_path / "o"),
            "--batch-size",
            "4",
            "--threads",
            "2",
            "--partition-rows",
            "6",
        ]
    )
    cap = capsys.readouterr()
    assert "docs/s (python engine)" in cap.out and "part-00001.parquet" in cap.err
    rows = predictions(tmp_path / "o")
    assert len(rows) == 10 and all(
        m["entity"] is None and m["tag"] is None for r in rows for m in r["mentions"]
    )
    assert any(m["uri"] for r in rows for m in r["mentions"])


def mapped_kbs(monkeypatch) -> list[bool]:
    """Turn the process-wide mmap default off (restored after the test); record each KB's mode."""
    monkeypatch.setattr(dense, "_MMAP_DEFAULT", None)
    modes: list[bool] = []
    real_kb = Project.kb

    def kb(self, *a, **kw):
        k = real_kb(self, *a, **kw)
        modes.append(k.mmap and isinstance(getattr(k.index, "key_hash", None), np.memmap))
        return k

    monkeypatch.setattr(Project, "kb", kb)
    return modes


def test_mmap_cli_maps_the_kb_and_predicts_the_same(project, tmp_path, monkeypatch, capsys):
    modes = mapped_kbs(monkeypatch)
    args = ["--project", str(project.root), "annotate", str(TEST)]
    main([*args, str(tmp_path / "heap"), "--threads", "2"])
    main([*args, str(tmp_path / "mmap"), "--threads", "2", "--mmap"])
    assert modes == [False, True] and dense.mmap_default()
    assert "docs/s (python engine)" in capsys.readouterr().out
    heap, mapped = predictions(tmp_path / "heap"), predictions(tmp_path / "mmap")
    assert len(heap) == 50 and flat(heap) == flat(mapped)


def test_rust_engine_matches_python(tmp_path_factory, monkeypatch):
    pytest.importorskip("lince_core")
    proj = toy_project(tmp_path_factory.mktemp("annot_nd"), no_dense=True)
    modes = mapped_kbs(monkeypatch)
    out = {}
    for engine, mapped in (("rust", False), ("python", False), ("rust_mmap", True)):
        dense.set_mmap(mapped)
        res = annotate_corpus(
            proj,
            TEST,
            tmp_path_factory.mktemp(engine),
            engine=engine.removesuffix("_mmap"),
            batch_size=16,
            threads=2,
            log=quiet,
        )
        assert res["engine"] == engine.removesuffix("_mmap")
        out[engine] = res["output"]
    dense.set_mmap(False)
    assert modes == [False, False, True]
    rust, py = predictions(out["rust"]), predictions(out["python"])
    assert flat(rust) == flat(py) == flat(predictions(out["rust_mmap"]))
    assert all(m["n_candidates"] is None for r in rust for m in r["mentions"])
    # the engine serves a KB with a delta: auto stays on Rust and matches Python on the new version
    kb = proj.kb(read_only=False)
    kb.apply_delta([str(TOY / "kg" / "delta.nt")], [], "test")
    proj.refresh(
        kb, log=quiet
    )  # static artefacts cover the new entities (else the Python path refuses too)
    logs = []
    eng = open_engine(proj, kb, "fast", 2, "auto", log=logs.append)
    assert eng.name == "rust" and not logs
    assert open_engine(proj, kb, "fast", 2, "rust").name == "rust"
    kb.close()
    new = [
        Document(
            "n1",
            "Igor Limeira defendeu o Inter de Limeira.",
            [Mention(0, 12, "Igor Limeira"), Mention(24, 40, "Inter de Limeira")],
        ),
        Document(
            "n2",
            "Igor Limeira jogou pelo Corinthians.",
            [Mention(0, 12, "Igor Limeira"), Mention(24, 35, "Corinthians")],
        ),
    ]
    src = tmp_path_factory.mktemp("src") / "t.jsonl"
    write_corpus([*read_corpus(TEST), *new], src)
    after = {}
    for engine in ("rust", "python"):
        res = annotate_corpus(
            proj,
            src,
            tmp_path_factory.mktemp(engine + "_delta"),
            engine=engine,
            batch_size=16,
            threads=2,
            log=quiet,
        )
        assert res["engine"] == engine
        after[engine] = predictions(res["output"])
    assert flat(after["rust"]) == flat(after["python"])
    uris = {m["uri"] for r in after["rust"] if r["id"] in ("n1", "n2") for m in r["mentions"]}
    assert any(u and u.endswith(("atleta_igor_limeira", "clube_inter_de_limeira")) for u in uris)


def test_batches_stream_in_order_without_reading_ahead(project, tmp_path, monkeypatch):
    import lince.engines.annotate as annotate

    docs = read_corpus(TEST)
    pulled: list[str] = []

    def source(_path):
        for d in docs:
            pulled.append(d.id)
            yield d

    seen: list[tuple[type, list[str], int]] = []
    real_open = annotate.open_engine

    class Spy:
        def __init__(self, eng) -> None:
            self.eng, self.name = eng, eng.name

        def predict(self, batch):
            seen.append((type(batch), [d.id for d in batch], len(pulled)))
            return self.eng.predict(batch)

        def close(self) -> None:
            self.eng.close()

    def spy_open(*args, **kwargs):
        return Spy(real_open(*args, **kwargs))

    monkeypatch.setattr(annotate, "iter_corpus", source)
    monkeypatch.setattr(annotate, "open_engine", spy_open)
    annotate_corpus(project, TEST, tmp_path / "o", partition_rows=20, batch_size=6, log=quiet)
    assert all(t is list for t, _, _ in seen)  # the engines take lists
    assert [len(ids) for _, ids, _ in seen] == [6, 6, 6, 2, 6, 6, 6, 2, 6, 4]
    assert [i for _, ids, _ in seen for i in ids] == [d.id for d in docs]
    done = 0
    for _, ids, n_pulled in seen:
        done += len(ids)
        assert n_pulled == done  # nothing read past the batch being predicted
    assert [r["id"] for r in predictions(tmp_path / "o")] == [d.id for d in docs]
