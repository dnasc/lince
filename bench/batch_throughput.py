"""Throughput of POST /disambiguate/batch against N sequential POST /disambiguate (issue #70).

    uv run python bench/batch_throughput.py toy [--json out.json]
    uv run python bench/batch_throughput.py testb [--model data/kb/ranker_combo_D_s0.cbm] [--json out.json]

One process, one KB load: the app runs on uvicorn in a thread on 127.0.0.1 and is called over
HTTP with httpx. For each corpus it reports docs/s (best of ``--repeats``) of

* ``single``: one request per document, one at a time (the single route is always Python);
* ``batch_python``: batches of ``--batch-size`` documents, the Python thread pool;
* ``batch_rust``: the same batches, one ``annotate_batch`` call per batch.

and whether each batch mode returned the single requests' answers (URIs, scores to 6 decimals).
``toy`` builds the toy project (no dense stage) in a temporary directory and links its 220
train+dev+test documents; ``testb`` opens data/kb/wd5m.duckdb with the settings of the model's card
(config D by default) and links AIDA testb (231 documents).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import uvicorn

from lince.core.env import AnnotationEnv
from lince.serving.api import create_app

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.kb_lock import hold, lock_path  # noqa: E402

TOY = Path(__file__).parent.parent / "examples" / "toy_kg"


def annotate(doc) -> str:
    """``<entity>`` markup of a corpus document (as bench/load_test.py; overlaps dropped)."""
    out, pos = [], 0
    for m in doc.mentions:
        if m.start < pos:
            continue
        out += [doc.text[pos : m.start], "<entity>", doc.text[m.start : m.end], "</entity>"]
        pos = m.end
    out.append(doc.text[pos:])
    return "".join(out)


def toy_apps(tmp: Path, threads: int):
    from lince.corpus.format import read_corpus
    from lince.engines.annotate import RustEngine, make_rust_engine
    from lince.engines.rust import VersionedEngine
    from lince.project.builder import build_project
    from lince.project.project import Project
    from lince.project.training import build_prior, train_project

    cfg = (
        (TOY / "config.yaml")
        .read_text()
        .replace("[kg/toy.ttl]", f"[{TOY / 'kg' / 'toy.ttl'}]")
        .replace("\ntrain:", "\ntrain:\n  use: [kge]")
    )
    (tmp / "config.yaml").write_text(cfg)
    quiet = lambda *_: None
    proj, _ = build_project(tmp / "config.yaml", tmp / "project", log=quiet)
    corpus = TOY / "corpus"
    build_prior(proj, [corpus / "train.jsonl"])
    train_project(proj, corpus / "train.jsonl", corpus / "dev.jsonl", log=quiet, iterations=60)
    proj = Project.open(proj.root)
    kb = proj.kb(read_only=True)
    dis = proj.disambiguator(kb, "fast")
    eng = RustEngine(
        VersionedEngine(kb, lambda pinned: make_rust_engine(proj, pinned, dis.s, None)), threads
    )
    docs = [d for f in ("train", "dev", "test") for d in read_corpus(corpus / f"{f}.jsonl")]
    return kb, dis, eng, [annotate(d) for d in docs]


def testb_apps(model: str, threads: int):
    from lince.artefacts.patches import attach
    from lince.corpus.aida import read_aida
    from lince.engines.annotate import RustEngine
    from lince.engines.rust import VersionedEngine, make_engine
    from lince.kb.adapters import WIKIDATA
    from lince.kb.store import KnowledgeBase
    from lince.ranking.disambiguate import Disambiguator, Settings

    card = json.loads(Path(model + ".json").read_text())["settings"]
    fields = {f.name for f in dataclasses.fields(Settings)}
    kw = {k: tuple(v) if isinstance(v, list) else v for k, v in card.items() if k in fields}
    s = dataclasses.replace(Settings(**kw), algorithm="ranker", model_path=model, graph_mode="fast")
    kb = attach(KnowledgeBase("data/kb/wd5m.duckdb", WIKIDATA, read_only=True))
    kb.load_index()
    dis = Disambiguator(kb, s)

    def build(pinned):
        return make_engine(
            pinned,
            dense_path=s.dense_path,
            model_dir="data/raw/models/potion-base-8M",
            kge_path=s.kge_path,
            model_path=model,
            prune_model_path=s.prune_model_path,
            prior_k=s.prior_k,
            dense_k=s.dense_k,
            dense_pool=s.dense_pool,
            dense_pop=s.dense_pop,
            dense_gate=s.dense_gate,
            context_chars=s.context_chars,
            prune_k=s.prune_k,
            max_out_degree=s.max_out_degree,
        )

    eng = RustEngine(VersionedEngine(kb, build), threads)
    return kb, dis, eng, [annotate(d) for d in read_aida("testb")]


class Server:
    def __init__(self, app):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        cfg = uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning")
        self.server = uvicorn.Server(cfg)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> str:
        self.thread.start()
        while not self.server.started:
            time.sleep(0.05)
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *exc) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=30)


def key(entities: list[dict]) -> list[tuple]:
    return [(e["start"], e["disambiguatedURL"], round(e["score"], 6)) for e in entities]


def single(c: httpx.Client, url: str, texts: list[str]) -> list:
    out = []
    for t in texts:
        r = c.post(f"{url}/disambiguate", json={"text": t})
        r.raise_for_status()
        out.append(key(r.json()["entities"]))
    return out


def batched(c: httpx.Client, url: str, texts: list[str], size: int) -> list:
    out = []
    for k in range(0, len(texts), size):
        docs = [{"text": t} for t in texts[k : k + size]]
        r = c.post(f"{url}/disambiguate/batch", json={"documents": docs})
        r.raise_for_status()
        out += [key(x["entities"]) for x in r.json()["results"]]
    return out


def timed(fn, repeats: int):
    best, ans = float("inf"), None
    for _ in range(repeats):
        t = time.perf_counter()
        ans = fn()
        best = min(best, time.perf_counter() - t)
    return best, ans


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", type=Path, default=lock_path(), help="KB lock, held for the run")
    ap.add_argument("corpus", choices=["toy", "testb"])
    ap.add_argument("--model", default="data/kb/ranker_combo_D_s0.cbm")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--json", default=None)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    with hold(args.lock):
        measure(args)


def measure(args) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        if args.corpus == "toy":
            kb, dis, eng, texts = toy_apps(Path(tmp), args.threads)
        else:
            kb, dis, eng, texts = testb_apps(args.model, args.threads)
        limits = AnnotationEnv(batch_max_docs=max(args.batch_size, 1), batch_threads=args.threads)
        py_app = create_app(kb, writable=False, disambiguator=dis, limits=limits)
        rust_app = create_app(
            kb, writable=False, disambiguator=dis, batch_engine=eng, limits=limits
        )
        rows = {}
        with httpx.Client(timeout=600) as c, Server(py_app) as py_url, Server(rust_app) as rs_url:
            single(c, py_url, texts[:10])  # warm-up
            batched(c, rs_url, texts[:10], args.batch_size)
            t, ref = timed(lambda: single(c, py_url, texts), args.repeats)
            rows["single"] = {"seconds": round(t, 3), "docs_per_s": round(len(texts) / t, 1)}
            for name, url in (("batch_python", py_url), ("batch_rust", rs_url)):
                t, got = timed(lambda u=url: batched(c, u, texts, args.batch_size), args.repeats)
                rows[name] = {
                    "seconds": round(t, 3),
                    "docs_per_s": round(len(texts) / t, 1),
                    "speedup_vs_single": round(rows["single"]["seconds"] / t, 2),
                    "same_answers_as_single": got == ref,
                    "docs_differing": sum(a != b for a, b in zip(got, ref, strict=True)),
                }
        kb.close()
    out = {
        "corpus": args.corpus,
        "docs": len(texts),
        "batch_size": args.batch_size,
        "threads": args.threads,
        "repeats": args.repeats,
        **rows,
    }
    print(json.dumps(out, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
