"""Declarative ablations: one YAML, one command, one results table.

    lince experiment experiments/ablation_d.yaml            # run (resumes finished runs)
    lince experiment experiments/ablation_d.yaml --dry-run  # resolve variants and columns, no KB

Schema (see docs/experiments.md)::

    name: ablation_d                      # results go to experiments/<name>/
    kb: data/kb/wd5m.duckdb               # or ``project: <dir>`` (a project made by `lince build`)
    wikidata: true
    base:
      card: data/kb/ranker_combo_D_s0.cbm  # inherit Settings from a model card
      settings: {}                          # field overrides (lists become tuples)
      artefacts: {gnn_path: data/kb/gnn/sign1}   # where "+gnn" finds its artefact (defaults in features/registry.py)
    variants:                              # "base" (all of ``base``) is always run first
      - -graph                             # drop a feature group
      - +gnn                               # switch a group on (needs its artefact)
      - name: no_prior_logloss
        change: -prior -team               # space separated +/- ops
        settings: {prior_k: 50}            # changes candidates: extracted separately
        loss: Logloss
        catboost: {depth: 8}
    seeds: [0, 1]
    splits: {train: train, select: testa, report: [testb, kore50, reuters128]}
    catboost: {iterations: 1500, depth: 6, learning_rate: 0.05, loss: YetiRank, od_wait: 100, threads: 8}
    tag_dropout: 0.3

Mechanics: every variant that keeps the same candidate-shaping settings reads ONE cached superset
feature table per split (``features.cache.FeatureStore``) and selects its columns, so an ablation costs a
CatBoost fit per seed, not a feature extraction. ``train`` fits, ``select`` early-stops and picks, the
``report`` splits are scored once at the end (``--select-only`` skips them while you iterate). Accuracy
is the in-KB accuracy of the ranker's top candidate per mention (GERBIL D2KB view, as bench/evaluate.py),
computed from the cached feature tables.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import statistics
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lince.features import cache as featcache
from lince.features.cache import SLICE_FIELDS, FeatureStore, Table
from lince.features.registry import SECOND_COLUMNS, feature_columns, switch_off, switch_on
from lince.ranking.disambiguate import Settings, model_card_path

DEFAULT_CATBOOST = {
    "iterations": 1500,
    "depth": 6,
    "learning_rate": 0.05,
    "loss": "YetiRank",
    "od_wait": 100,
    "threads": 8,
}
DEFAULT_SPLITS = {"train": "train", "select": "testa", "report": ["testb", "kore50", "reuters128"]}
OOD = ("kore50", "reuters128")


class ExperimentError(ValueError):
    pass


@dataclass
class Variant:
    name: str
    settings: Settings  # drop_features expresses the column selection
    ops: tuple[str, ...] = ()
    loss: str | None = None
    catboost: dict = field(default_factory=dict)
    columns: tuple[str, ...] = ()
    noop_of: str | None = (
        None  # name of the variant it duplicates (e.g. "-coref" when coref is off)
    )
    extraction: str = ""  # id of the extraction group (candidate-shaping settings)
    second: tuple[
        str, ...
    ] = ()  # SECOND_COLUMNS the second-stage model adds (empty: no second stage)


@dataclass
class Experiment:
    name: str
    path: Path
    config_hash: str
    kb: str | None
    project: str | None
    wikidata: bool
    base: object
    variants: list[Variant]
    seeds: list[int]
    splits: dict
    catboost: dict
    tag_dropout: float
    raw: dict
    second_folds: int = 5


def _tuple(v: Any) -> Any:
    return tuple(_tuple(x) for x in v) if isinstance(v, list) else v


def _settings_from(d: dict):
    known = Settings.__dataclass_fields__
    bad = sorted(set(d) - set(known))
    if bad:
        raise ExperimentError(f"unknown Settings fields: {bad}")
    return Settings(**{k: _tuple(v) for k, v in d.items()})


def base_settings(base: dict, project: str | None = None):
    """``Settings`` of the experiment's base: model card, project profile, or plain field values."""
    import dataclasses as dc

    d: dict = {}
    if "card" in base:
        card = json.loads(Path(model_card_path(base["card"])).read_text())["settings"]
        d.update({k: v for k, v in card.items() if k in Settings.__dataclass_fields__})
    d.update(base.get("settings") or {})
    if project and "card" not in base:
        from lince.project.project import Project

        s = Project.open(project).settings(base.get("profile", "fast"))
        s = dc.replace(s, **{k: _tuple(v) for k, v in d.items()})
    else:
        s = _settings_from(d)
    # features are extracted with the plain "hits" pipeline; the model is what the experiment trains
    return dc.replace(s, algorithm="hits", model_path=None, model2_path=None, second_pass=False)


def apply_ops(s, ops, artefacts: dict | None = None):
    for op in ops:
        if op[:1] == "-":
            s = switch_off(s, op[1:])
        elif op[:1] == "+":
            s = switch_on(s, op[1:], artefacts)
        else:
            raise ExperimentError(f"change {op!r} must start with + or -")
    return s


def extraction_id(s) -> str:
    """Identity of everything in ``Settings`` except the sliceable groups and non-feature fields."""
    d = dataclasses.asdict(s)
    for k in (*SLICE_FIELDS, *featcache.IGNORED_FIELDS):
        d.pop(k, None)
    return featcache.sha1_hex(json.dumps(d, sort_keys=True, default=str))[:10]


def _parse_variant(item: str | dict[str, Any], base, artefacts) -> Variant:
    if isinstance(item, str):
        item = {"change": item}
    if not isinstance(item, dict):
        raise ExperimentError(f"variant {item!r}: expected a string or a mapping")
    change = item.get("change", item.get("ops", ""))
    ops = tuple(change.replace(",", " ").split() if isinstance(change, str) else change)
    name = item.get("name") or " ".join(ops)
    if not name:
        raise ExperimentError(f"variant {item!r} has no name and no change")
    s = base
    if item.get("settings"):
        s = dataclasses.replace(
            s, **{k: _tuple(v) for k, v in _settings_from_partial(item["settings"]).items()}
        )
    s = apply_ops(s, ops, artefacts)
    second = _parse_second(item.get("second_pass"), name)
    return Variant(
        name,
        s,
        ops,
        item.get("loss"),
        dict(item.get("catboost") or {}),
        feature_columns(s),
        extraction=extraction_id(s),
        second=second,
    )


def _parse_second(spec, name: str) -> tuple[str, ...]:
    """``second_pass: true`` (all SECOND_COLUMNS) or a list of them; empty when absent or false."""
    if not spec:
        return ()
    cols = SECOND_COLUMNS if spec is True else tuple(spec)
    bad = sorted(set(cols) - set(SECOND_COLUMNS))
    if bad:
        raise ExperimentError(f"variant {name!r}: unknown second-pass columns {bad}")
    return tuple(c for c in SECOND_COLUMNS if c in cols)


def _settings_from_partial(d: dict) -> dict:
    bad = sorted(set(d) - set(Settings.__dataclass_fields__))
    if bad:
        raise ExperimentError(f"unknown Settings fields: {bad}")
    return {k: _tuple(v) for k, v in d.items()}


def parse_experiment(raw: dict, path: str | Path = "<memory>") -> Experiment:
    if "name" not in raw:
        raise ExperimentError("experiment needs a name")
    unknown = sorted(
        set(raw)
        - {
            "name",
            "kb",
            "project",
            "wikidata",
            "base",
            "variants",
            "seeds",
            "splits",
            "catboost",
            "tag_dropout",
            "description",
            "second_folds",
        }
    )
    if unknown:
        raise ExperimentError(f"unknown keys {unknown}")
    base_cfg = raw.get("base") or {}
    base = base_settings(base_cfg, raw.get("project"))
    artefacts = base_cfg.get("artefacts") or {}
    variants = [
        Variant("base", base, (), None, {}, feature_columns(base), extraction=extraction_id(base))
    ]
    for item in raw.get("variants") or []:
        v = _parse_variant(item, base, artefacts)
        if any(v.name == o.name for o in variants):
            raise ExperimentError(f"duplicate variant name {v.name!r}")
        variants.append(v)
    for v in variants[
        1:
    ]:  # a variant identical to base (switching off a group that is off) is not run
        if (
            v.columns == variants[0].columns
            and v.extraction == variants[0].extraction
            and not v.loss
            and not v.catboost
            and not v.second
        ):
            v.noop_of = "base"
    splits = {**DEFAULT_SPLITS, **(raw.get("splits") or {})}
    if isinstance(splits["report"], str):
        splits["report"] = [splits["report"]]
    cb = {**DEFAULT_CATBOOST, **(raw.get("catboost") or {})}
    canonical = json.dumps(raw, sort_keys=True, default=str)
    return Experiment(
        raw["name"],
        Path(path),
        hashlib.sha256(canonical.encode()).hexdigest()[:16],
        raw.get("kb"),
        raw.get("project"),
        bool(raw.get("wikidata", False)),
        base,
        variants,
        [int(x) for x in raw.get("seeds", [0])],
        splits,
        cb,
        float(raw.get("tag_dropout", 0.3)),
        raw,
        int(raw.get("second_folds", 5)),
    )


def load_experiment(path: str | Path) -> Experiment:
    import yaml

    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ExperimentError(f"{path}: expected a YAML mapping")
    return parse_experiment(raw, path)


# ----- scoring ---------------------------------------------------------------------------------------
def _mention_bounds(tab: Table):
    g = np.asarray(tab.groups)
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    return starts, np.r_[starts[1:], len(g)]


def score_accuracy(tab: Table, score) -> dict:
    """In-KB accuracy of the top-scored candidate per mention; mentions without candidates count wrong."""
    if not len(tab.y):
        return {"n": tab.n_inkb, "correct": 0, "acc": 0.0}
    starts, ends = _mention_bounds(tab)
    correct = sum(
        int(tab.y[lo + int(np.argmax(score[lo:hi]))]) for lo, hi in zip(starts, ends, strict=True)
    )
    return {"n": tab.n_inkb, "correct": correct, "acc": correct / max(1, tab.n_inkb)}


def table_accuracy(model, tab: Table, columns) -> dict:
    if not len(tab.y):
        return score_accuracy(tab, [])
    return score_accuracy(tab, model.predict(tab.select(columns), prediction_type="RawFormulaVal"))


def score_accuracy_given_gold(tab: Table, score) -> float:
    """Accuracy over mentions whose gold is among the candidates (the early-stopping view of train_ranker)."""
    starts, ends = _mention_bounds(tab)
    has = ok = 0
    for lo, hi in zip(starts, ends, strict=True):
        if tab.y[lo:hi].any():
            has += 1
            ok += int(tab.y[lo + int(np.argmax(score[lo:hi]))])
    return ok / max(1, has)


def mention_accuracy_given_gold(model, tab: Table, columns) -> float:
    return score_accuracy_given_gold(
        tab, model.predict(tab.select(columns), prediction_type="RawFormulaVal")
    )


def _git(*args) -> str:
    out = subprocess.run(["git", *args], capture_output=True, text=True, check=False)  # noqa: S603, S607 (fixed git argv from PATH, no shell)
    return out.stdout.strip()


def code_state(name: str) -> dict:
    dirty = _git(
        "status",
        "--porcelain",
        "--",
        "src",
        "bench",
        "experiments",
        f":(exclude)experiments/{name}",
    )
    return {"commit": _git("rev-parse", "--short", "HEAD") or None, "dirty": bool(dirty)}


# ----- second stage ----------------------------------------------------------------------------------
def doc_folds(tab: Table, k: int) -> np.ndarray:
    """Fold index per row: documents are dealt round-robin, so no document straddles two folds."""
    fold = np.zeros(len(tab.y), dtype=np.int64)
    for i, (lo, hi, _) in enumerate(tab.segs):
        fold[lo:hi] = i % k
    return fold


def second_matrix(dis, graph, tab: Table, s1, cols: tuple[str, ...]) -> np.ndarray:
    """The ``cols`` of SECOND_COLUMNS for every row of ``tab`` given first-pass scores ``s1``."""
    extra = np.zeros((len(tab.y), len(SECOND_COLUMNS)))
    for lo, hi, pairs in tab.segs:
        extra[lo:hi] = dis.second_columns(pairs, 1 + max(mi for mi, _ in pairs), s1[lo:hi], graph)
    return extra[:, [SECOND_COLUMNS.index(c) for c in cols]]


def oof_scores(tab: Table, cols, k: int, fit) -> np.ndarray:
    """First-stage scores on ``tab`` from models that never saw the row's document (k document folds)."""
    fold = doc_folds(tab, k)
    x = tab.select(cols)
    groups = np.asarray(tab.groups)
    out = np.zeros(len(tab.y))
    for f in range(k):
        keep = fold != f
        model = fit(x[keep], tab.y[keep], list(groups[keep]))
        out[~keep] = model.predict(x[~keep], prediction_type="RawFormulaVal")
    return out


def second_latency(model1, model2, dis, graph, tab: Table, cols, second) -> dict:
    """p50 / p90 milliseconds per document of the first-stage scoring and of what the second pass adds
    (second columns + second model), from the cached feature rows of ``tab``; the rows are what the
    engine already computed for the first pass, so the second pass does not extract features again."""
    import time as _t

    from lince.ranking.disambiguate import _PREDICT_THREADS

    first, extra = [], []
    xs = tab.select(cols)
    idx = [SECOND_COLUMNS.index(c) for c in second]
    for lo, hi, pairs in tab.segs:
        x = xs[lo:hi]
        t0 = _t.perf_counter()
        s1 = model1.predict(x, prediction_type="RawFormulaVal", thread_count=_PREDICT_THREADS)
        t1 = _t.perf_counter()
        sec = dis.second_columns(pairs, 1 + max(mi for mi, _ in pairs), s1, graph)
        model2.predict(
            np.column_stack([x, sec[:, idx]]),
            prediction_type="RawFormulaVal",
            thread_count=_PREDICT_THREADS,
        )
        t2 = _t.perf_counter()
        first.append((t1 - t0) * 1e3)
        extra.append((t2 - t1) * 1e3)
    q = lambda xs, p: float(np.percentile(xs, p))  # noqa: E731
    return {
        "docs": len(first),
        "first_p50_ms": q(first, 50),
        "second_p50_ms": q(extra, 50),
        "second_p90_ms": q(extra, 90),
    }


def fit_second_stage(
    v: Variant, model1, cols, cb: dict, seed: int, tr, es, evals, exp, kb, sp
) -> dict:
    """Train the second-stage model of variant ``v`` on out-of-fold first-stage scores of ``tr``.

    Train rows use scores from fold models (``exp.second_folds`` document folds, same CatBoost settings and
    early stopping on ``es`` as the first stage), so the second model does not learn from first-pass scores
    that are overfit to its own training documents. Early-stopping and evaluation rows use ``model1``, the
    model trained on all of train, as serving does. Returns the run fields that replace the first stage's."""
    from lince.project.training import fit_catboost
    from lince.ranking.disambiguate import Disambiguator

    def fit(x, y, g, xe=None, ye=None, ge=None, feats=None):
        return fit_catboost(
            x,
            y,
            g,
            es.select(cols) if xe is None else xe,
            es.y if ye is None else ye,
            es.groups if ge is None else ge,
            list(cols) if feats is None else feats,
            iterations=cb["iterations"],
            loss=cb["loss"],
            depth=cb["depth"],
            learning_rate=cb["learning_rate"],
            seed=seed,
            threads=cb["threads"],
            od_wait=cb["od_wait"],
        )

    dis = Disambiguator(kb, v.settings)  # pyright: ignore[reportArgumentType]
    graph = kb.graph
    s1_oof = oof_scores(tr, cols, exp.second_folds, fit)
    feats2 = [*cols, *v.second]

    def stack(tab, s1):
        return np.column_stack([tab.select(cols), second_matrix(dis, graph, tab, s1, v.second)])

    def first_scores(tab):
        return model1.predict(tab.select(cols), prediction_type="RawFormulaVal")

    x_tr, x_es = stack(tr, s1_oof), stack(es, first_scores(es))
    model2 = fit(x_tr, tr.y, tr.groups, x_es, es.y, es.groups, feats2)
    acc = {}
    for k, t in evals.items():
        x = stack(t, first_scores(t))
        acc[k] = score_accuracy(t, model2.predict(x, prediction_type="RawFormulaVal"))
    out = {
        "n_features": len(feats2),
        "best_iteration": int(model2.get_best_iteration()),
        "early_stop_acc_given_gold": round(
            score_accuracy_given_gold(es, model2.predict(x_es, prediction_type="RawFormulaVal")),
            4,
        ),
        "acc": acc,
        "oof_first_acc_train": round(score_accuracy(tr, s1_oof)["acc"], 4),
        "first_train_acc": round(table_accuracy(model1, tr, cols)["acc"], 4),
    }
    lat = sp["select"] if "testb" not in evals else "testb"
    out["latency"] = {
        "split": lat,
        **second_latency(model1, model2, dis, graph, evals[lat], cols, v.second),
    }
    return out


# ----- running ---------------------------------------------------------------------------------------
def run_experiment(
    exp: Experiment,
    *,
    select_only: bool = False,
    use_cache: bool = True,
    seeds=None,
    out_dir: str | Path | None = None,
    work_dir: str | Path = ".tmp/experiments",
    cache_root: str | Path = featcache.DEFAULT_ROOT,
    log=print,
    kb=None,
    store: FeatureStore | None = None,
) -> dict:
    from lince.project.training import fit_catboost

    seeds = list(seeds) if seeds else exp.seeds
    out = Path(out_dir) if out_dir else exp.path.parent / exp.name
    runs_dir = Path(work_dir) / exp.name / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    if kb is None:
        kb = _open_kb(exp)
    store = store or FeatureStore(kb, root=cache_root, log=log)
    sp = exp.splits
    report = [] if select_only else list(sp["report"])
    to_run = [v for v in exp.variants if not v.noop_of]
    results: dict[str, list[dict]] = {v.name: [] for v in exp.variants}
    t_all = time.time()
    for ext in dict.fromkeys(v.extraction for v in to_run):
        members = [v for v in to_run if v.extraction == ext]
        union = members[0].settings
        for v in members[1:]:
            union = featcache.merge_slice(union, v.settings)
        union = dataclasses.replace(union, drop_features=())
        log(f"extraction group {ext}: variants {[v.name for v in members]}")
        tr = store.table(union, sp["train"], exp.tag_dropout, cache=use_cache)
        es = store.table(union, sp["select"], exp.tag_dropout, cache=use_cache)
        evals = {sp["select"]: store.table(union, sp["select"], 0.0, cache=use_cache)}
        for r in report:
            evals[r] = store.table(union, r, 0.0, cache=use_cache)
        for v in members:
            cols = list(v.columns)
            cb = {**exp.catboost, **v.catboost}
            if v.loss:
                cb["loss"] = v.loss
            for seed in seeds:
                ident = featcache.sha1_hex(
                    json.dumps(
                        [
                            cols,
                            cb,
                            seed,
                            report,
                            v.second,
                            exp.second_folds if v.second else 0,
                            _tab_id(tr),
                            _tab_id(es),
                            {k: _tab_id(t) for k, t in evals.items()},
                        ],
                        sort_keys=True,
                    )
                )[:16]
                f = runs_dir / f"{ident}.json"
                if use_cache and f.exists():
                    run = json.loads(f.read_text())
                    log(f"[{v.name} seed {seed}] cached")
                else:
                    t0 = time.time()
                    model = fit_catboost(
                        tr.select(cols),
                        tr.y,
                        tr.groups,
                        es.select(cols),
                        es.y,
                        es.groups,
                        cols,
                        iterations=cb["iterations"],
                        loss=cb["loss"],
                        depth=cb["depth"],
                        learning_rate=cb["learning_rate"],
                        seed=seed,
                        threads=cb["threads"],
                        od_wait=cb["od_wait"],
                    )
                    run = {
                        "variant": v.name,
                        "seed": seed,
                        "n_features": len(cols),
                        "best_iteration": int(model.get_best_iteration()),
                        "early_stop_acc_given_gold": round(
                            mention_accuracy_given_gold(model, es, cols), 4
                        ),
                        "acc": {k: table_accuracy(model, t, cols) for k, t in evals.items()},
                        "seconds": round(time.time() - t0, 1),
                    }
                    if v.second:
                        run["acc_first"] = run["acc"]
                        run["best_iteration_first"] = run["best_iteration"]
                        run.update(
                            fit_second_stage(v, model, cols, cb, seed, tr, es, evals, exp, kb, sp)
                        )
                        run["seconds"] = round(time.time() - t0, 1)
                    f.write_text(json.dumps(run))
                    log(
                        f"[{v.name} seed {seed}] {run['best_iteration']} it, {run['seconds']}s, "
                        + ", ".join(
                            f"{k} {100 * a['acc']:.2f}"
                            for k, a in run["acc"].items()
                            if k == sp["select"]
                        )
                    )
                results[v.name].append(run)
    summary = summarise(exp, results, report, seeds)
    summary["meta"] = {
        **code_state(exp.name),
        "config_hash": exp.config_hash,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seconds": round(time.time() - t_all, 1),
        "seeds": seeds,
        "kb": kb.fingerprint(),
        "cache": store.stats,
        "select_only": select_only,
        "splits": {"train": sp["train"], "select": sp["select"], "report": report},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(summary, indent=1))
    (out / "results.md").write_text(render_markdown(exp, summary))
    log(f"wrote {out / 'results.md'}")
    return summary


def _tab_id(t: Table) -> str:
    parts = [t.meta["key"], t.meta["group_fps"]]
    return featcache.sha1_hex(json.dumps(parts, sort_keys=True, default=str))[:12]


def _open_kb(exp: Experiment):
    if exp.project:
        from lince.project.project import Project

        return Project.open(exp.project).kb(read_only=True, load_index=False)
    from lince.kb.adapters import WIKIDATA
    from lince.kb.store import Config, KnowledgeBase

    if not exp.kb:
        raise ExperimentError("experiment needs kb: or project:")
    return KnowledgeBase(exp.kb, WIKIDATA if exp.wikidata else Config(), read_only=True)


def _ms(xs: list[float]) -> tuple[float, float]:
    return 100 * statistics.fmean(xs), (100 * statistics.stdev(xs) if len(xs) > 1 else 0.0)


def summarise(exp: Experiment, results: dict, report: list[str], seeds) -> dict:
    sp = exp.splits
    corpora = [sp["select"], *report]
    base_cols = set(exp.variants[0].columns)
    out_vars = []
    base_mean: dict[str, float] = {}
    for v in exp.variants:
        runs = results[v.name]
        row: dict = {
            "name": v.name,
            "ops": list(v.ops),
            "n_features": len(v.columns) + len(v.second),
            "removed": sorted(base_cols - set(v.columns)),
            "added": sorted(set(v.columns) - base_cols) + list(v.second),
            "noop": v.noop_of,
            "runs": runs,
            "acc": {},
        }
        if runs:
            for c in corpora:
                row["acc"][c] = dict(
                    zip(("mean", "sd"), _ms([r["acc"][c]["acc"] for r in runs]), strict=True)
                )
            if all(o in report for o in OOD):
                pooled = [
                    sum(r["acc"][o]["correct"] for o in OOD) / sum(r["acc"][o]["n"] for o in OOD)
                    for r in runs
                ]
                row["acc"]["ood_pooled"] = dict(zip(("mean", "sd"), _ms(pooled), strict=True))
            row["best_iteration_mean"] = round(
                statistics.fmean(r["best_iteration"] for r in runs), 1
            )
            if v.second:
                row["second"] = list(v.second)
                row["first_stage_acc"] = {
                    c: dict(
                        zip(
                            ("mean", "sd"),
                            _ms([r["acc_first"][c]["acc"] for r in runs]),
                            strict=True,
                        )
                    )
                    for c in corpora
                }
                lat = [r["latency"] for r in runs]
                row["latency"] = {
                    "split": lat[0]["split"],
                    "docs": lat[0]["docs"],
                    **{
                        k: round(statistics.fmean(x[k] for x in lat), 3)
                        for k in ("first_p50_ms", "second_p50_ms", "second_p90_ms")
                    },
                }
        if v.name == "base":
            base_mean = {c: a["mean"] for c, a in row["acc"].items()}
        for c, a in row["acc"].items():
            a["delta"] = a["mean"] - base_mean.get(c, a["mean"])
        out_vars.append(row)
    return {
        "experiment": exp.name,
        "description": exp.raw.get("description"),
        "corpora": corpora,
        "ood": [*OOD] if all(o in report for o in OOD) else None,
        "catboost": exp.catboost,
        "tag_dropout": exp.tag_dropout,
        "base_settings_changed_by_variant": {
            v.name: _diff(exp.base, v.settings) for v in exp.variants[1:]
        },
        "variants": out_vars,
    }


def _diff(a, b) -> dict:
    return {
        k: getattr(b, k)
        for k in a.__dataclass_fields__
        if getattr(a, k) != getattr(b, k) and k != "drop_features"
    }


def render_markdown(exp: Experiment, res: dict) -> str:
    m = res["meta"]
    sp = m["splits"]
    cols = list(res["corpora"]) + (["ood_pooled"] if res["ood"] else [])

    def head(c):
        tag = "select" if c == sp["select"] else "report"
        return f"{c} ({tag})" if c != "ood_pooled" else "OOD pooled (report)"

    lines = [f"# Experiment {exp.name}", ""]
    if res.get("description"):
        lines += [str(res["description"]).strip(), ""]
    lines += [
        (
            f"commit `{m['commit']}`{' (dirty)' if m['dirty'] else ''} | config `{exp.config_hash}` | "
            f"{m['created']} | seeds {m['seeds']} | {m['seconds']:.0f}s | feature cache {m['cache']}"
        ),
        "",
        f"Train: `{sp['train']}` (tag dropout {res['tag_dropout']}). **Select**: `{sp['select']}` (early stopping and "
        "model choice; scored here with the tags as given). **Report**: "
        + (", ".join(f"`{r}`" for r in sp["report"]) if sp["report"] else "skipped (--select-only)")
        + " (scored once after the configuration is fixed, never used to choose).",
        (
            f"CatBoost {json.dumps(res['catboost'])}. Cells: in-KB accuracy in points, mean ± sample sd over "
            f"{len(m['seeds'])} seeds, (Δ vs base)."
        ),
        "",
        "| variant | #feat | " + " | ".join(head(c) for c in cols) + " |",
        "|---|---|" + "---|" * len(cols),
    ]
    for v in res["variants"]:
        if v["noop"]:
            lines.append(
                f"| {v['name']} | {v['n_features']} | "
                + " | ".join(["= base (no-op)"] * len(cols))
                + " |"
            )
            continue
        cells = []
        for c in cols:
            a = v["acc"].get(c)
            cells.append(
                "-"
                if a is None
                else f"{a['mean']:.2f} ± {a['sd']:.2f}"
                + ("" if v["name"] == "base" else f" ({a['delta']:+.2f})")
            )
        lines.append(f"| {v['name']} | {v['n_features']} | " + " | ".join(cells) + " |")
    second = [v for v in res["variants"] if v.get("second")]
    if second:
        lines += ["", "Second-stage variants (trained on out-of-fold first-stage scores):", ""]
        lines += [
            "| variant | second columns | "
            + " | ".join(f"first stage {c}" for c in res["corpora"])
            + " | p50 ms/doc first | p50 ms/doc added | p90 ms/doc added |",
            "|---|---|" + "---|" * (len(res["corpora"]) + 3),
        ]
        for v in second:
            lat = v["latency"]
            lines.append(
                f"| {v['name']} | {', '.join(v['second'])} | "
                + " | ".join(
                    f"{v['first_stage_acc'][c]['mean']:.2f} ± {v['first_stage_acc'][c]['sd']:.2f}"
                    for c in res["corpora"]
                )
                + f" | {lat['first_p50_ms']:.2f} | {lat['second_p50_ms']:.2f} | {lat['second_p90_ms']:.2f} |"
            )
        lat0 = second[0]["latency"]
        lines += [
            "",
            f"Latency: milliseconds per document on `{lat0['split']}` ({lat0['docs']} documents with candidates), "
            "mean over seeds of the per-seed p50/p90: first stage = scoring the cached feature rows; added = "
            "second columns + second model. Feature extraction is not repeated (the rows are reused).",
        ]
    noop = [v["name"] for v in res["variants"] if v["noop"]]
    if noop:
        lines += ["", f"No-op variants (identical to base, not run): {', '.join(noop)}."]
    lines += ["", "Columns removed relative to base:"]
    for v in res["variants"][1:]:
        if not v["noop"]:
            lines.append(
                f"- {v['name']}: -{len(v['removed'])}"
                + (f" ({', '.join(v['removed'])})" if v["removed"] else "")
                + (f", +{len(v['added'])} ({', '.join(v['added'])})" if v["added"] else "")
            )
    return "\n".join(lines) + "\n"
