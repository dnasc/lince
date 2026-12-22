"""Batch annotation: pre-marked mentions in, partitioned Parquet with predictions out (streaming).

``annotate_corpus`` reads documents (``corpus.format.iter_corpus``: JSONL or Parquet, gold optional), links their
mentions in batches of ``batch_size`` documents and writes ``part-00000.parquet``, ``part-00001.parquet`` ...
of ``partition_rows`` documents each. Neither the input nor the output is ever held in memory beyond one
batch. The Rust engine (``lince_core``, ``annotate_batch``) is used when the profile allows it, otherwise
the Python ``Disambiguator`` runs on a thread pool.

Output schema (one row per document)::

    id: string, text: string (omitted with ``include_text=False``),
    mentions: list<struct<start: int32, end: int32, surface: string, tag: string, entity: string,
                          uri: string, score: float64, n_candidates: int32>>

``entity`` is the input's gold (null when absent), ``uri`` the predicted entity (null = NIL), ``n_candidates``
the number of candidates ranked for the mention (null with the Rust engine, which returns only the winner).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import batched, chain, islice
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from lince.core.document import Document
from lince.corpus.format import (
    MENTION_TYPE,
    CorpusError,
    corpus_fingerprint,
    iter_corpus,
)
from lince.index.dense import mmap_default
from lince.project.project import Project, ProjectError

PRED_MENTION = pa.struct(
    [*MENTION_TYPE, ("uri", pa.string()), ("score", pa.float64()), ("n_candidates", pa.int32())]
)


def output_schema(include_text: bool = True) -> pa.Schema:
    fields = [("id", pa.string())] + ([("text", pa.string())] if include_text else [])
    return pa.schema([*fields, ("mentions", pa.list_(PRED_MENTION))])


def part_name(k: int) -> str:
    return f"part-{k:05d}.parquet"


# ----- engines -----------------------------------------------------------------------------------
class _PythonEngine:
    name = "python"

    def __init__(self, dis, threads: int):
        self.dis, self.threads = dis, max(1, threads)
        self.pool = ThreadPoolExecutor(self.threads) if self.threads > 1 else None

    def predict(self, docs: list[Document]) -> list[list[tuple[str | None, float, int | None]]]:
        def one(d: Document):
            res, _ = self.dis.run(d) if d.mentions else ([], None)
            return [(r.uri, float(r.score), len(r.candidates)) for r in res]

        return list(self.pool.map(one, docs)) if self.pool else [one(d) for d in docs]

    def close(self) -> None:
        if self.pool:
            self.pool.shutdown()


class RustEngine:
    name = "rust"

    def __init__(self, versioned, threads: int):
        self.versioned, self.threads = versioned, threads

    def predict(self, docs: list[Document]) -> list[list[tuple[str | None, float, int | None]]]:
        return self.annotate(self.snapshot()[1], docs)

    def snapshot(self):
        """``(kb version, engine)``: pass the engine to ``annotate`` to stay on that version."""
        return self.versioned.snapshot()

    def annotate(
        self, eng, docs: list[Document]
    ) -> list[list[tuple[str | None, float, int | None]]]:
        from lince.engines.rust import annotate_args

        out = eng.annotate_batch([annotate_args(d) for d in docs], self.threads)
        return [[(eng.uri(e) if e >= 0 else None, float(s), None) for e, s in r] for r in out]

    def close(self) -> None:
        pass


def rust_blockers(settings) -> list[str]:
    """Why the Rust engine cannot serve ``settings`` (empty list: it can)."""
    s, why = settings, []
    if s.algorithm != "ranker":
        why.append(f"algorithm {s.algorithm!r} (the engine runs the trained ranker only)")
    if s.graph_mode != "fast":
        why.append(f"graph_mode {s.graph_mode!r}")
    for f in ("second_pass", "drop_features", "acronym", "stem_fallback"):
        if getattr(s, f):
            why.append(f"{f} is set")
    why += [
        f"{f} is off (the ablation runs in Python only)"
        for f in ("affix_clean", "label_preprocess")
        if not getattr(s, f)
    ]
    if s.prune_max is not None:
        why.append("adaptive pruning (prune_max) runs in Python only")
    if s.partial_names_k:
        why.append(
            f"partial_names_k {s.partial_names_k} (partial-name candidates run in Python only)"
        )
    if s.cbd_path:
        why.append("cbd_path (the cbd context group runs in Python only)")
    other = sorted(set(s.graph_extra) - {"pr", "ppr"})
    if other:
        why.append(f"graph_extra {other} (the engine computes pr and ppr only)")
    return why


def rust_refusal(proj: Project | None, settings, model_dir: str | None) -> str | None:
    """Why the Rust engine cannot be built for ``settings``, from cheap checks (None: try it)."""
    try:
        import lince_core  # noqa: F401
    except ImportError:
        return "lince_core (Rust extension) is not installed"
    why = rust_blockers(settings)
    if why:
        return "; ".join(why)
    if settings.dense_path and (not model_dir or not Path(model_dir).is_dir()):
        detail = "the dense stage needs a local model2vec directory (--model-dir)"
        return (
            detail
            if proj is None
            else f"{detail}; encoder {proj.config.encoder.model!r} runs in Python only"
        )
    return None


def make_rust_engine(proj: Project | None, kb, settings, model_dir: str | None):
    """A ``lince_core.Engine`` for ``settings`` or ``ValueError`` saying why not (callers fall back)."""
    why = rust_refusal(proj, settings, model_dir)
    if why:
        raise ValueError(why)
    from lince.engines.rust import make_engine

    s = settings
    over = {
        k: getattr(s, k)
        for k in (
            "prior_k",
            "common_entities",
            "heuristic_expansion",
            "threshold_trigram",
            "search_limit",
            "fuzzy_kind",
            "prune_k",
            "max_out_degree",
            "coref",
            "coref_k",
            "coref_links",
            "coref_threshold",
            "coref_model_path",
        )
    }
    if s.dense_path:
        over.update(
            dense_k=s.dense_k,
            dense_pool=s.dense_pool,
            dense_pop=s.dense_pop,
            dense_gate=s.dense_gate,
            context_chars=s.context_chars,
        )
    try:
        return make_engine(
            kb,
            dense_path=s.dense_path,
            model_dir=model_dir,
            kge_path=s.kge_path,
            model_path=s.model_path,
            prune_model_path=s.prune_model_path,
            team_path=s.team_path,
            doc_context=s.doc_context,
            gnn_path=s.gnn_path,
            type_path=s.type_path,
            graph_extra=s.graph_extra,
            graph_dir=s.graph_dir,
            mention_encoder=proj.config.encoder.model if proj else None,
            ppr_iters=s.ppr_iters,
            ppr_alpha=s.ppr_alpha,
            **over,
        )
    except Exception as exc:  # e.g. CatBoostError: ranker file gone after startup (#203)
        raise ValueError(f"engine refused the project: {type(exc).__name__}: {exc}") from exc


def open_engine(
    proj: Project,
    kb,
    profile: str,
    threads: int,
    engine: str = "auto",
    model_dir: str | None = None,
    log: Callable[[str], None] = print,
):
    settings = proj.settings(profile)  # ProjectError with what to build when artefacts are missing
    if engine != "python" and profile != "quality":
        try:
            from lince.engines.rust import VersionedEngine

            build = lambda pinned: make_rust_engine(proj, pinned, settings, model_dir)  # noqa: E731
            return RustEngine(VersionedEngine(kb, build), threads)
        except ValueError as exc:
            if engine == "rust":
                raise ProjectError(f"--engine rust is not possible: {exc}") from exc
            log(f"annotate: Python engine ({exc})")
    elif engine == "rust":
        raise ProjectError("--engine rust is not possible with profile 'quality' (cross-encoder)")
    dis = proj.disambiguator(kb, profile)
    dis.warm()
    return _PythonEngine(dis, threads)


# ----- the streaming loop ------------------------------------------------------------------------
def predictions_table(docs: list[Document], preds, schema: pa.Schema) -> pa.Table:
    include_text = "text" in schema.names
    rows = []
    for d, ps in zip(docs, preds, strict=True):
        ms = [
            {
                "start": m.start,
                "end": m.end,
                "surface": m.surface,
                "tag": m.tag,
                "entity": m.gold,
                "uri": uri,
                "score": score,
                "n_candidates": nc,
            }
            for m, (uri, score, nc) in zip(d.mentions, ps, strict=True)
        ]
        rows.append({"id": d.id, **({"text": d.text} if include_text else {}), "mentions": ms})
    return pa.Table.from_pylist(rows, schema=schema)


def annotate_corpus(  # noqa: PLR0915
    project: str | Path | Project,
    source: str | Path,
    out_dir: str | Path,
    profile: str = "fast",
    batch_size: int = 256,
    threads: int | None = None,
    partition_rows: int = 100_000,
    resume: bool = False,
    engine: str = "auto",
    model_dir: str | None = None,
    include_text: bool = True,
    log: Callable[[str], None] = print,
) -> dict:
    """Annotate ``source`` into ``out_dir``; returns a summary (docs, mentions, parts, docs_per_s, engine)."""
    if batch_size < 1 or partition_rows < 1:
        raise ProjectError("--batch-size and --partition-rows must be positive")
    if engine not in ("auto", "rust", "python"):
        raise ProjectError(f"unknown engine {engine!r}")
    proj = project if isinstance(project, Project) else Project.open(project)
    if not Path(source).exists():
        raise CorpusError(f"{source}: no such file or directory")
    out = Path(out_dir)
    threads = threads or os.cpu_count() or 1
    meta = {
        "input": str(Path(source).resolve()),
        "input_sha256": corpus_fingerprint(source),
        "profile": profile,
        "partition_rows": partition_rows,
        "include_text": include_text,
    }
    done = sorted(out.glob("part-*.parquet")) if out.exists() else []
    if done and not resume:
        raise ProjectError(
            f"{out} already holds {len(done)} part file(s): use --resume or another directory"
        )
    skip_parts = 0
    if resume and done:
        meta_file = out / "_annotate.json"
        prev = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        if {k: prev.get(k) for k in meta} != meta:
            raise ProjectError(
                f"--resume: {out} was written with other inputs or settings (see _annotate.json)"
            )
        skip_parts = len(done)
        if [p.name for p in done] != [part_name(k) for k in range(skip_parts)]:
            raise ProjectError(f"--resume: {out} has gaps in its part files")
        log(f"annotate: resuming after {skip_parts} part(s) of {partition_rows} documents")
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.tmp"):
        stale.unlink()
    (out / "_annotate.json").write_text(json.dumps(meta, indent=1))

    schema = output_schema(include_text)
    kb = proj.kb(read_only=True, mmap=mmap_default())
    try:
        eng = open_engine(proj, kb, profile, threads, engine, model_dir, log)
    except BaseException:
        kb.close()
        raise
    log(f"annotate: engine={eng.name} profile={profile} threads={threads} batch={batch_size}")
    docs_iter = islice(iter_corpus(source), skip_parts * partition_rows, None)
    n_docs = n_mentions = parts = 0
    part_k = skip_parts
    t0 = time.perf_counter()
    try:
        while True:
            chunk = islice(docs_iter, partition_rows)
            first = next(chunk, None)
            if first is None:
                break
            tmp = out / (part_name(part_k) + ".tmp")
            with pq.ParquetWriter(tmp, schema, compression="zstd") as w:
                for batch in map(list, batched(chain([first], chunk), batch_size)):
                    w.write_table(predictions_table(batch, eng.predict(batch), schema))
                    n_docs += len(batch)
                    n_mentions += sum(len(d.mentions) for d in batch)
            tmp.replace(out / part_name(part_k))
            part_k += 1
            parts += 1
            log(
                f"annotate: {part_name(part_k - 1)} done ({n_docs} docs, "
                f"{n_docs / max(time.perf_counter() - t0, 1e-9):.1f} docs/s)"
            )
    finally:
        eng.close()
        kb.close()
    dt = max(time.perf_counter() - t0, 1e-9)
    return {
        "output": str(out),
        "engine": eng.name,
        "docs": n_docs,
        "mentions": n_mentions,
        "parts_written": parts,
        "parts_skipped": skip_parts,
        "seconds": round(dt, 3),
        "docs_per_s": round(n_docs / dt, 1),
        "mentions_per_s": round(n_mentions / dt, 1),
    }
