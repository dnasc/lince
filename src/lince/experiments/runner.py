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
      - name: s1_oof
        change: +stage1
        prune_oof: data/kb/prune_potion_oof  # train rows from fold prune models (cut and stage1 columns)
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
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lince.experiments.config import CatBoostParams
from lince.experiments.prune_oof import oof_table
from lince.experiments.report import code_state, render_markdown, summarise
from lince.experiments.scoring import GroupTables, mention_accuracy_given_gold, table_accuracy
from lince.experiments.second_stage import fit_second_stage
from lince.experiments.spec import Experiment, ExperimentError, Variant
from lince.features import cache as featcache
from lince.features.cache import FeatureStore
from lince.ranking.prune import check_stage1_training


@dataclass
class _Session:
    """What every run of one ``run_experiment`` call shares."""

    exp: Experiment
    kb: Any
    store: FeatureStore
    runs_dir: Path
    report: list[str]
    use_cache: bool
    log: Callable[[str], object]

    def tables(self, members: list[Variant]) -> GroupTables:
        """The tables of an extraction group: one superset of every member's columns per split."""
        sp, store, cache = self.exp.splits, self.store, self.use_cache
        union = members[0].settings
        for v in members[1:]:
            union = featcache.merge_slice(union, v.settings)
        union = dataclasses.replace(union, drop_features=())
        self.log(f"extraction group {members[0].extraction}: variants {[v.name for v in members]}")
        oof = members[0].prune_oof
        if oof:
            train = oof_table(store, union, sp.train, self.exp.tag_dropout, oof, cache)
        else:
            train = store.table(union, sp.train, self.exp.tag_dropout, cache=cache)
        select = store.table(union, sp.select, self.exp.tag_dropout, cache=cache)
        evals = {sp.select: store.table(union, sp.select, 0.0, cache=cache)}
        for r in self.report:
            evals[r] = store.table(union, r, 0.0, cache=cache)
        extra = {
            s: store.table(union, s, self.exp.tag_dropout, cache=cache)
            for s in dict.fromkeys(s for v in members for s in v.extra_train)
        }
        return GroupTables(train, select, evals, extra)

    def run(self, v: Variant, seed: int, tabs: GroupTables) -> dict:
        """One fit of ``v`` with ``seed``, from the run cache when the same fit already ran."""
        cb = run_catboost(self.exp, v)
        ids = tabs.ids() + ([tabs.extra_ids(v.extra_train)] if v.extra_train else [])
        f = self.runs_dir / f"{run_ident(self.exp, v, cb, seed, self.report, ids)}.json"
        if self.use_cache and f.exists():
            self.log(f"[{v.name} seed {seed}] cached")
            return json.loads(f.read_text())
        run = self.fit(v, cb, seed, tabs)
        f.write_text(json.dumps(run))
        sel = self.exp.splits.select
        self.log(
            f"[{v.name} seed {seed}] {run['best_iteration']} it, {run['seconds']}s, "
            + ", ".join(f"{k} {100 * a['acc']:.2f}" for k, a in run["acc"].items() if k == sel)
        )
        return run

    def fit(self, v: Variant, cb: CatBoostParams, seed: int, tabs: GroupTables) -> dict:
        from lince.project.training import fit_catboost

        t0 = time.time()
        cols, tr, es = list(v.columns), tabs.train_with(v.extra_train), tabs.select
        model = fit_catboost(
            tr.select(cols),
            tr.y,
            tr.groups,
            es.select(cols),
            es.y,
            es.groups,
            cols,
            seed=seed,
            **cb.model_dump(),
        )
        run = {
            "variant": v.name,
            "seed": seed,
            "n_features": len(cols),
            "train_rows": len(tr.y),
            "best_iteration": int(model.get_best_iteration()),
            "early_stop_acc_given_gold": round(mention_accuracy_given_gold(model, es, cols), 4),
            "acc": {k: table_accuracy(model, t, cols) for k, t in tabs.evals.items()},
            "seconds": round(time.time() - t0, 1),
        }
        if v.second:
            run["acc_first"] = run["acc"]
            run["best_iteration_first"] = run["best_iteration"]
            sel = self.exp.splits.select
            run.update(
                fit_second_stage(v, model, cb, seed, tabs, self.exp.second_folds, self.kb, sel)
            )
            run["seconds"] = round(time.time() - t0, 1)
        return run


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
    allow_in_sample_stage1: bool = False,
) -> dict:
    """``allow_in_sample_stage1`` lifts the stage1 guard (``check_stage1_training``); only
    ``bench/prune_s1.py run`` sets it, to reproduce the #85 experiment."""
    for v in exp.variants:
        check_stage1_training(v.settings, exp.splits.train, allow_in_sample_stage1, v.prune_oof)
    seeds = list(seeds) if seeds else exp.seeds
    runs_dir = Path(work_dir) / exp.name / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    if kb is None:
        kb = _open_kb(exp)
    store = store or FeatureStore(kb, root=cache_root, log=log)
    report = [] if select_only else list(exp.splits.report)
    session = _Session(exp, kb, store, runs_dir, report, use_cache, log)
    to_run = [v for v in exp.variants if not v.noop_of]
    results: dict[str, list[dict]] = {v.name: [] for v in exp.variants}
    t_all = time.time()
    for ext in dict.fromkeys(v.extraction for v in to_run):
        members = [v for v in to_run if v.extraction == ext]
        tabs = session.tables(members)
        for v in members:
            results[v.name] += [session.run(v, seed, tabs) for seed in seeds]
    summary = summarise(exp, results, report, seeds)
    sp = exp.splits
    summary["meta"] = {
        **code_state(exp.name),
        "config_hash": exp.config_hash,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seconds": round(time.time() - t_all, 1),
        "seeds": seeds,
        "kb": kb.fingerprint(),
        "cache": store.stats,
        "select_only": select_only,
        "splits": {"train": sp.train, "select": sp.select, "report": report},
    }
    out = Path(out_dir) if out_dir else exp.path.parent / exp.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(summary, indent=1))
    (out / "results.md").write_text(render_markdown(exp, summary))
    log(f"wrote {out / 'results.md'}")
    return summary


def run_catboost(exp: Experiment, v: Variant) -> CatBoostParams:
    """The experiment's CatBoost parameters with the variant's overrides (and ``loss``) on top."""
    return exp.catboost.model_copy(update={**v.catboost, **({"loss": v.loss} if v.loss else {})})


def run_ident(exp: Experiment, v: Variant, cb: CatBoostParams, seed: int, report, tabs) -> str:
    """Name of the cached run: everything the fit depends on, ``tabs`` being the tables' ids."""
    second_folds = exp.second_folds if v.second else 0
    parts = [list(v.columns), cb.model_dump(), seed, report, v.second, second_folds, *tabs]
    return featcache.sha1_hex(json.dumps(parts, sort_keys=True))[:16]


def _open_kb(exp: Experiment):
    if exp.project:
        from lince.project.project import Project

        return Project.open(exp.project).kb(read_only=True, load_index=False)
    from lince.kb.adapters import WIKIDATA
    from lince.kb.store import Config, KnowledgeBase

    if not exp.kb:
        raise ExperimentError("experiment needs kb: or project:")
    return KnowledgeBase(exp.kb, WIKIDATA if exp.wikidata else Config(), read_only=True)
