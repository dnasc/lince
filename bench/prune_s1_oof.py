"""Summarise experiments/prune_s1_oof.yaml (issue #87) against the in-sample prune_s1 run (#85).

    uv run python bench/prune_s1_oof.py check   # no KB: results.json files only
    uv run python bench/prune_s1_oof.py diag    # opens the KB for its fingerprint; tables from the cache

``check`` exits non-zero unless the control (``base``) has config D's published correct counts
(``bench/results/combo/eval.json``, D@0/1/2) on every split. It applies the YAML's choice rule
(``ORDER``) to mean testa and writes ``comparison.json``: mean and sample sd per split of every
variant, next to the prune_s1 variant with the same columns and ``prune_k`` whose training rows were
cut and scored by the shipped (in-sample) prune model.

``diag`` rebuilds the runner's tables (cache hits), refits the stage1 variants, exits non-zero
unless each refit reproduces the runner's correct counts, and writes ``diag.json``: top-1 accuracy of
the stage-1 score alone over the mentions with the gold among the candidates (train out-of-fold,
testa and testb from the shipped model, ``prune_k`` 10) and the importance of the stage1 columns.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
from pathlib import Path

from prune_width import SPLITS, check_control

RESULTS = Path("experiments/prune_s1_oof/results.json")
IN_SAMPLE = Path("experiments/prune_s1/results.json")
# the YAML's order, simplest first
ORDER = (
    "base",
    "prune_k=10 oof",
    "prune_k=10 oof +stage1",
    "prune_k=30 oof",
    "prune_k=30 oof +stage1",
)
# same columns and prune_k, training rows cut and scored by the shipped prune model (prune_s1)
IN_SAMPLE_OF = {
    "base": "base",
    "prune_k=10 oof": "base",
    "prune_k=10 oof +stage1": "prune_k=10 +stage1",
    "prune_k=30 oof": "prune_k=30",
    "prune_k=30 oof +stage1": "prune_k=30 +stage1",
}


def cells(runs: list[dict]) -> dict:
    out = {}
    for s in SPLITS:
        acc = [100 * r["acc"][s]["correct"] / r["acc"][s]["n"] for r in runs]
        out[s] = {
            "mean": round(statistics.mean(acc), 2),
            "sd": round(statistics.stdev(acc), 2),
            "correct": [r["acc"][s]["correct"] for r in runs],
        }
    return out


def choose(table: dict) -> tuple[str, list[str]]:
    """Best mean testa; among the variants within one sample sd of the best, the simplest."""
    best = max(ORDER, key=lambda n: table[n]["testa"]["mean"])
    lim = table[best]["testa"]["mean"] - table[best]["testa"]["sd"]
    near = [n for n in ORDER if table[n]["testa"]["mean"] >= lim]
    return near[0], near


def check(args) -> None:
    res = json.loads(Path(args.results).read_text())
    ins = json.loads(Path(args.in_sample).read_text())
    runs = {v["name"]: v["runs"] for v in res["variants"]}
    in_runs = {v["name"]: v["runs"] for v in ins["variants"]}
    if set(runs) != set(ORDER):
        sys.exit(f"variants {sorted(runs)} are not the YAML's {sorted(ORDER)}")
    ok = check_control(runs)
    table = {n: cells(runs[n]) for n in ORDER}
    chosen, near = choose(table)
    out = {
        "results": str(args.results),
        "in_sample": str(args.in_sample),
        "commit": res["meta"].get("commit"),
        "chosen": chosen,
        "within_one_sd_of_best": near,
        "variants": {
            n: {
                "oof": table[n],
                "in_sample": IN_SAMPLE_OF[n],
                **{"in_sample_cells": cells(in_runs[IN_SAMPLE_OF[n]])},
            }
            for n in ORDER
        },
        "best_iteration": {n: [r["best_iteration"] for r in runs[n]] for n in ORDER},
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({n: {s: table[n][s]["mean"] for s in SPLITS} for n in ORDER}, indent=1))
    print("chosen:", chosen, "| within one sd of the best:", near)
    if not ok:
        sys.exit(1)


def diag(args) -> None:
    from lince.experiments.prune_oof import oof_table
    from lince.experiments.runner import _open_kb, run_catboost
    from lince.experiments.scoring import score_accuracy_given_gold, table_accuracy
    from lince.experiments.spec import load_experiment
    from lince.features.cache import FeatureStore
    from lince.features.registry import STAGE1_COLUMNS
    from lince.project.training import fit_catboost

    exp = load_experiment(args.file)
    res = json.loads(Path(args.results).read_text())
    runs = {v["name"]: v["runs"] for v in res["variants"]}
    kb = _open_kb(exp)
    store = FeatureStore(kb)
    td, ok = exp.tag_dropout, True
    out: dict = {"stage1_alone_top1_given_gold": {}, "stage1_importance": {}}
    for v in exp.variants:
        if not v.settings.stage1_score:
            continue
        union = dataclasses.replace(v.settings, drop_features=())
        tr = oof_table(store, union, exp.splits.train, td, v.prune_oof or "", True)
        es = store.table(union, exp.splits.select, td)
        pk = v.settings.prune_k
        alone = out["stage1_alone_top1_given_gold"][f"prune_k {pk}"] = {
            "train (oof, tag dropout 0.3)": round(
                score_accuracy_given_gold(tr, tr.select(["stage1_score"]).ravel()), 4
            )
        }
        evals = {s: store.table(union, s, 0.0) for s in SPLITS}
        for s in ("testa", "testb"):
            alone[s] = round(
                score_accuracy_given_gold(evals[s], evals[s].select(["stage1_score"]).ravel()), 4
            )
        cols, cb = list(v.columns), run_catboost(exp, v)
        for run in runs[v.name]:
            model = fit_catboost(
                tr.select(cols), tr.y, tr.groups, es.select(cols), es.y, es.groups, cols,
                seed=run["seed"], **cb.model_dump(),
            )  # fmt: skip
            for s, t in evals.items():
                got = table_accuracy(model, t, cols)["correct"]
                if got != run["acc"][s]["correct"]:
                    ok = False
                    print(
                        f"MISMATCH {v.name} seed {run['seed']} {s}: {got} vs {run['acc'][s]['correct']}"
                    )
            imp = dict(
                zip(cols, model.get_feature_importance(type="PredictionValuesChange"), strict=True)
            )
            out["stage1_importance"][f"{v.name} seed {run['seed']}"] = {
                c: round(float(imp[c]), 2) for c in STAGE1_COLUMNS
            }
            print(v.name, run["seed"], "refit done", flush=True)
    kb.close()
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("refits reproduce the runner" if ok else "refits differ from the runner")
    if not ok:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--results", default=str(RESULTS))
    c.add_argument("--in-sample", default=str(IN_SAMPLE))
    c.add_argument("--out", default="experiments/prune_s1_oof/comparison.json")
    d = sub.add_parser("diag")
    d.add_argument("--file", default="experiments/prune_s1_oof.yaml")
    d.add_argument("--results", default=str(RESULTS))
    d.add_argument("--out", default="experiments/prune_s1_oof/diag.json")
    args = ap.parse_args()
    {"check": check, "diag": diag}[args.cmd](args)


if __name__ == "__main__":
    main()
