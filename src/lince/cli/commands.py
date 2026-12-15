"""One handler per `lince` subcommand; `parser` binds each to its parser."""

from __future__ import annotations

import dataclasses
import functools
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

from lince.artefacts.patches import attach
from lince.core.document import Document
from lince.corpus.format import CorpusError
from lince.kb.adapters import DBPEDIA, WIKIDATA, dbpedia_files, wikidata5m
from lince.kb.store import ALT, LABEL, Config, KnowledgeBase
from lince.project.config import ARTEFACTS, ConfigError
from lince.project.project import Project, ProjectError
from lince.ranking.disambiguate import Disambiguator, Settings

# defaults of the ranking flags; the flags themselves default to "not given" so that a project
# profile can tell an explicit flag from a default
_RANK_DEFAULTS = {
    "algorithm": "hits",
    "max_depth": 2,
    "max_out_degree": None,
    "partial_names_k": 0,
    "prior_k": 0,
    "model": None,
}
_RANK_TO_SETTING = {"model": "model_path"}

Handler = Callable[..., None]


def _kb(args, read_only=False) -> KnowledgeBase:
    if getattr(args, "project", None):
        return Project.open(args.project).kb(read_only=read_only, load_index=False)
    if not args.kb:
        raise SystemExit("error: give --kb FILE or --project DIR")
    return attach(
        KnowledgeBase(args.kb, WIKIDATA if args.wikidata else Config(), read_only=read_only)
    )


def _settings(args) -> Settings:
    given = {_RANK_TO_SETTING.get(k, k): getattr(args, k, v) for k, v in _RANK_DEFAULTS.items()}
    return Settings(
        **given, fuzzy_kind=LABEL if args.wikidata else ALT, common_entities=args.wikidata
    )


def _overrides(args) -> dict:
    """Explicitly given ranking flags as Settings fields (for a project profile)."""
    return {
        _RANK_TO_SETTING.get(k, k): getattr(args, k) for k in _RANK_DEFAULTS if hasattr(args, k)
    }


def _json(obj) -> None:
    print(json.dumps(obj, indent=1, ensure_ascii=False, default=str))


def _log(*args, **kwargs) -> None:
    print(*args, file=sys.stderr, flush=True, **kwargs)


def kb_command(func: Handler) -> Handler:
    """A command on a KB: `--wikidata` only applies to `--kb` files."""

    @functools.wraps(func)
    def run(args) -> None:
        if args.project and args.wikidata:
            raise SystemExit(
                "error: --wikidata applies to --kb files; a project carries its own namespaces"
            )
        func(args)

    return run


def project_command(func: Handler) -> Handler:
    """A command on a project directory: configuration errors exit with a message."""

    @functools.wraps(func)
    def run(args) -> None:
        try:
            func(args)
        except (ConfigError, ProjectError, CorpusError) as exc:
            raise SystemExit(f"error: {exc}") from exc

    return run


@project_command
def build(args) -> None:
    from lince.project.builder import build_project

    only = [x for x in args.only.split(",") if x] if args.only else None
    bad = [x for x in only or [] if x not in ARTEFACTS]
    if bad:
        raise SystemExit(f"error: unknown artefact {bad}; choose from {', '.join(ARTEFACTS)}")
    proj, steps = build_project(args.config, args.out, args.force, only, log=_log)
    _json(
        {
            "project": str(proj.root),
            "steps": [dataclasses.asdict(x) for x in steps],
            "profiles": proj.describe()["profiles"],
        }
    )


@project_command
def convert(args) -> None:
    from lince.corpus.format import aida_to_jsonl, corpus_to_corpus, nif_to_jsonl

    n = (
        aida_to_jsonl(args.input, args.output, args.root)
        if args.source == "aida"
        else nif_to_jsonl(args.input, args.output)
        if args.source == "nif"
        else corpus_to_corpus(args.input, args.output)
    )
    print(f"{n} documents -> {args.output}")


@project_command
def prior(args) -> None:
    from lince.project.training import build_prior

    _json(build_prior(Project.open(args.project_dir), args.corpora, args.alias_weight))


@project_command
def train(args) -> None:
    from lince.project.training import train_project

    _json(
        train_project(
            Project.open(args.project_dir),
            args.train,
            args.dev,
            log=_log,
            iterations=args.iterations,
            loss=args.loss,
            prior_folds=args.prior_folds,
            threads=args.threads,
        )
    )


@project_command
def evaluate(args) -> None:
    from lince.project.training import evaluate_project

    proj = Project.open(args.project_dir)
    _json({p: evaluate_project(proj, args.corpus, p) for p in args.profiles.split(",") if p})


@project_command
def annotate(args) -> None:
    from lince.engines.annotate import annotate_corpus

    if not args.project:
        raise SystemExit("error: annotate needs --project DIR")
    res = annotate_corpus(
        args.project,
        args.input,
        args.output_dir,
        args.profile,
        args.batch_size,
        args.threads,
        args.partition_rows,
        args.resume,
        args.engine,
        args.model_dir,
        not args.no_text,
        log=_log,
    )
    _json(res)
    print(
        f"{res['docs']} docs, {res['mentions']} mentions in {res['seconds']} s: "
        f"{res['docs_per_s']} docs/s ({res['engine']} engine)"
    )


@project_command
def refresh(args) -> None:
    _json(
        Project.open(args.project_dir).refresh(
            compact=args.compact, full=args.full, threshold=args.full_threshold, log=_log
        )
    )


@project_command
def info(args) -> None:
    _json(Project.open(args.project_dir).describe())


def features(args) -> None:
    from lince.features import registry

    s = None
    if args.card:
        from lince.experiments.config import BaseSpec
        from lince.experiments.spec import base_settings

        s = base_settings(BaseSpec(card=args.card))
    print(registry.write_json(args.out, s))


def experiment(args) -> None:
    from lince.experiments.runner import run_experiment
    from lince.experiments.spec import load_experiment

    exp = load_experiment(args.file)
    if args.dry_run:
        for v in exp.variants:
            note = f" (no-op: same as {v.noop_of})" if v.noop_of else ""
            print(f"{v.name}: {len(v.columns)} features, extraction group {v.extraction}{note}")
        return
    seeds = [int(x) for x in args.seeds.split(",") if x] if args.seeds else None
    run_experiment(
        exp,
        select_only=args.select_only,
        use_cache=not args.no_cache,
        seeds=seeds,
        out_dir=args.out,
    )


@kb_command
def ingest(args) -> None:
    if args.dbpedia and (args.files or args.wd5m or args.project or args.wikidata):
        raise SystemExit(
            "error: --dbpedia takes a folder; give no files, --wd5m, --project or --wikidata"
        )
    try:
        dump = dbpedia_files(args.dbpedia) if args.dbpedia else None
    except FileNotFoundError as exc:
        raise SystemExit(f"error: {exc}") from exc
    kb = _kb(args)
    if args.memory_limit:
        kb.con.execute("SET memory_limit = ?", [args.memory_limit])
    if args.threads:
        kb.con.execute("SET threads = ?", [args.threads])
    if dump is not None:
        kb.config = DBPEDIA
        out = kb.ingest(dump, parser=args.nt_parser)
    elif args.wd5m:
        root = Path(args.wd5m)
        out = kb.ingest_query(
            wikidata5m(
                root / "alias/wikidata5m_entity.txt", sorted((root / "triples").glob("*.txt"))
            )
        )
    else:
        out = kb.ingest(args.files, parser=args.nt_parser)
    print(json.dumps(out, indent=1))


@kb_command
def disambiguate(args) -> None:
    text = sys.stdin.read() if args.text == "-" else args.text
    kb = _kb(args, read_only=True)
    if args.project:
        kb.load_index()
        dis = Project.open(args.project).disambiguator(kb, args.profile, **_overrides(args))
    else:
        dis = Disambiguator(kb, _settings(args))
    results, trace = dis.run(Document.from_annotated(text))
    print(
        json.dumps(
            {
                "kb_version": trace.kb_version,
                "entities": [
                    {
                        "surface": r.mention.surface,
                        "start": r.mention.start,
                        "uri": r.uri,
                        "score": round(r.score, 6),
                        "candidates": len(r.candidates),
                    }
                    for r in results
                ],
                "ms": round(trace.ms_candidates + trace.ms_graph + trace.ms_rank, 2),
            },
            indent=1,
            ensure_ascii=False,
        )
    )


def _unreadable_delta_input(files: list[str]) -> str | None:
    """Why the first delta input DuckDB would not read, checked before the KB is opened."""
    import duckdb

    with duckdb.connect() as con:
        for f in files:
            if "://" in f or Path(f).is_file():
                continue
            if Path(f).is_dir():
                return f"{f}: is a directory; give its files or a glob such as {f}/*.nt"
            if con.execute("SELECT 1 FROM glob(?) LIMIT 1", [f]).fetchone() is None:
                return f"{f}: no such file or directory (check the paths given to --add / --remove)"
    return None


@kb_command
def delta(args) -> None:
    refresher = None
    if args.refresh:
        if not args.project:
            raise SystemExit("error: --refresh needs --project DIR")
        refresher = Project.open(args.project).refresher()
    bad = _unreadable_delta_input([*args.add, *args.remove])
    if bad:
        raise SystemExit(f"error: {bad}")
    kb = _kb(args)
    out = kb.apply_delta(args.add, args.remove, args.note, refresher=refresher)
    print(json.dumps(out, indent=1))
    if "error" in out.get("refresh", {}):
        # distinct from 1 (the delta failed): the delta is committed, only the refresh is not
        sys.stderr.write(f"error: refresh failed: {out['refresh']['error']}\n")
        raise SystemExit(3)


@kb_command
def pem(args) -> None:
    print(json.dumps(_kb(args).load_pem(args.parquet), indent=1))


@kb_command
def compact(args) -> None:
    print(json.dumps(_kb(args).compact(), indent=1))


@kb_command
def stats(args) -> None:
    print(json.dumps(_kb(args, read_only=True).stats(), indent=1))


def _thread_env(args) -> dict[str, str]:
    """Thread caps that worker processes inherit before importing numpy/catboost/model2vec."""
    t = str(args.threads_per_worker or 1)
    return {
        "OMP_NUM_THREADS": t,
        "OPENBLAS_NUM_THREADS": t,
        "VECLIB_MAXIMUM_THREADS": t,
        "MKL_NUM_THREADS": t,
        "RAYON_NUM_THREADS": t,
        "LINCE_PREDICT_THREADS": t,
        # a LINCE_BATCH_THREADS the user set wins: it is the batch route's own knob
        "LINCE_BATCH_THREADS": os.environ.get("LINCE_BATCH_THREADS") or t,
    }


def _run_workers(args) -> None:
    import uvicorn

    uvicorn.run(
        "lince.serving.api:app_from_env",
        factory=True,
        workers=args.workers,
        host=args.host,
        port=args.port,
    )


@kb_command
@project_command
def serve(args) -> None:
    mmap = args.mmap if args.mmap is not None else args.workers > 1
    if args.project:
        if args.model_card or args.allow_kb_mismatch or args.card_root:
            raise SystemExit(
                "error: --model-card, --card-root and --allow-kb-mismatch apply to --kb files"
            )
        _serve_project(args, mmap)
    else:
        _serve_kb(args, mmap)


def _serve_kb_settings(args) -> Settings:
    if args.model_card:
        from lince.ranking.modelcard import check_card_kb, serving_card

        if args.writable or _overrides(args) or args.dense or args.dense_k or args.kge:
            raise SystemExit(
                "error: --model-card requires read-only serving without ranking overrides"
            )
        try:
            settings, root = serving_card(args.model_card, args.card_root)
            print(f"model card: artefact paths resolve against {root}", file=sys.stderr)
            kb = _kb(args, read_only=True)
            try:
                check_card_kb(args.model_card, kb.fingerprint(), args.allow_kb_mismatch)
            finally:
                kb.close()
        except ValueError as exc:
            raise SystemExit(f"error: {exc}") from exc
        return settings
    if args.model_dir:
        raise SystemExit("error: --model-dir with --kb needs --model-card")
    if args.allow_kb_mismatch or args.card_root:
        raise SystemExit("error: --allow-kb-mismatch and --card-root apply to --model-card")
    settings = _settings(args)
    if args.dense:
        settings = dataclasses.replace(
            settings, dense_path=args.dense, dense_k=args.dense_k, dense_pool=5000
        )
    if args.kge:
        settings = dataclasses.replace(settings, kge_path=args.kge)
    return settings


def _serve_kb(args, mmap: bool) -> None:
    import uvicorn

    from lince.serving.api import create_app, prewarm_mapped, project_batch_engine

    settings = _serve_kb_settings(args)
    if mmap:
        from lince.index.dense import set_mmap

        set_mmap(True)
    if args.workers > 1:
        if args.serialize or args.no_index:
            raise SystemExit("--workers > 1 needs the in-memory index")
        os.environ.update(
            _thread_env(args),
            LINCE_KB=args.kb,
            LINCE_PROJECT="",
            LINCE_MODEL_CARD=str(Path(args.model_card).resolve()) if args.model_card else "",
            LINCE_MODEL_DIR=args.model_dir or "",
            LINCE_ALLOW_KB_MISMATCH="1" if args.allow_kb_mismatch else "0",
            LINCE_CARD_ROOT=str(Path(args.card_root).absolute()) if args.card_root else "",
            LINCE_WIKIDATA="1" if args.wikidata else "0",
            LINCE_MMAP="1" if mmap else "0",
            LINCE_WRITABLE="1" if args.writable else "0",
            LINCE_SETTINGS=json.dumps(dataclasses.asdict(settings)),
        )
        _run_workers(args)
        return
    kb = _kb(args, read_only=not args.writable)
    if not args.no_index:
        kb.load_index(mmap=mmap)
    if mmap:
        prewarm_mapped(kb, settings)
    engine = (
        project_batch_engine(None, kb, None, settings, model_dir=args.model_dir)
        if args.model_card
        else None
    )
    uvicorn.run(
        create_app(
            kb, settings, writable=args.writable, serialize=args.serialize, batch_engine=engine
        ),
        host=args.host,
        port=args.port,
    )


def _serve_project(args, mmap: bool) -> None:
    import uvicorn

    from lince.serving.api import create_app, prewarm_mapped, project_batch_engine

    over = _overrides(args)
    if args.dense:
        over.update(dense_path=args.dense, dense_k=args.dense_k, dense_pool=5000)
    if args.kge:
        over["kge_path"] = args.kge
    proj = Project.open(args.project)
    if args.workers > 1:
        if args.serialize or args.no_index:
            raise SystemExit("--workers > 1 needs the in-memory index")
        proj.settings(args.profile, **over)  # fail early with a readable message
        os.environ.update(
            _thread_env(args),
            LINCE_PROJECT=str(proj.root),
            LINCE_MODEL_DIR=args.model_dir or "",
            LINCE_PROFILE=args.profile,
            LINCE_MMAP="1" if mmap else "0",
            LINCE_WRITABLE="1" if args.writable else "0",
            LINCE_SETTINGS=json.dumps(over),
        )
        _run_workers(args)
        return
    if mmap:
        from lince.index.dense import set_mmap

        set_mmap(True)
    kb = proj.kb(read_only=not args.writable, load_index=not args.no_index, mmap=mmap)
    dis = proj.disambiguator(kb, args.profile, **over)
    if mmap:
        prewarm_mapped(kb, dis.s)
    uvicorn.run(
        create_app(
            kb,
            writable=args.writable,
            serialize=args.serialize,
            disambiguator=dis,
            batch_engine=project_batch_engine(
                proj, kb, args.profile, dis.s, model_dir=args.model_dir
            ),
        ),
        host=args.host,
        port=args.port,
    )
