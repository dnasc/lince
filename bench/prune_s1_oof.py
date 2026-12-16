"""Summarise experiments/prune_s1_oof.yaml (issue #87) against the in-sample prune_s1 run (#85).

    uv run python bench/prune_s1_oof.py check   # no KB: results.json files only
    uv run python bench/prune_s1_oof.py diag    # opens the KB for its fingerprint; tables from the cache
    uv run python bench/prune_s1_oof.py scales  # loads the KB (cheap tables, cached after the first run)

``check`` exits non-zero unless the control (``base``) has config D's published correct counts
(``bench/results/combo/eval.json``, D@0/1/2) on every split. It applies the YAML's choice rule
(``ORDER``) to mean testa and writes ``comparison.json``: mean and sample sd per split of every
variant, next to the prune_s1 variant with the same columns and ``prune_k`` whose training rows were
cut and scored by the shipped (in-sample) prune model.

``diag`` rebuilds the runner's tables (cache hits), refits the stage1 variants, exits non-zero
unless each refit reproduces the runner's correct counts, and writes ``diag.json``: top-1 accuracy of
the stage-1 score alone over the mentions with the gold among the candidates (train out-of-fold,
testa and testb from the shipped model, ``prune_k`` 10) and the importance of the stage1 columns.

``scales`` (loads the KB: cheap tables of train, testa, testb) scores every candidate of the full
pool with the shipped prune model and with each fold model, and writes ``scales.json``: per model and
split, mean and sd of ``stage1_score`` (raw logit) and ``stage1_gap`` (mention best minus the row),
over all rows and over the model's own top 10 per mention (the rows a ``prune_k`` 10 table keeps),
top-1 agreement with the shipped model, and top-1 accuracy over the mentions with the gold in the
pool. ``train oof`` is each document scored by the fold model that held it out, as the ranker's
training rows are; train is read with tag dropout 0.3 (as the models and rankers were fitted) and 0.0.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import sys
from pathlib import Path

from prune_width import SPLITS, check_control

from kb_lock import hold, lock_path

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


def _bounds(groups):
    import numpy as np

    g = np.asarray(groups)
    lo = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    return lo, np.r_[lo[1:], len(g)]


def score_stats(tab, score, ref) -> dict:
    """Scale of ``score`` and its gap on ``tab``; top-1 agreement with ``ref`` and top-1 accuracy."""
    import numpy as np

    from lince.experiments.scoring import score_accuracy_given_gold

    gap = np.empty_like(score)
    top10 = np.zeros(len(score), dtype=bool)
    agree = []
    for lo, hi in zip(*_bounds(tab.groups), strict=True):
        gap[lo:hi] = score[lo:hi].max() - score[lo:hi]
        top10[lo + np.argsort(-score[lo:hi], kind="stable")[:10]] = True
        agree.append(np.argmax(score[lo:hi]) == np.argmax(ref[lo:hi]))

    def ms(x):
        return [round(float(np.mean(x)), 3), round(float(np.std(x)), 3)]

    return {
        "score_mean_sd": ms(score),
        "gap_mean_sd": ms(gap),
        "top10_score_mean_sd": ms(score[top10]),
        "top10_gap_mean_sd": ms(gap[top10]),
        "top1_agreement_with_shipped": round(float(np.mean(agree)), 4),
        "top1_given_gold": round(score_accuracy_given_gold(tab, score), 4),
    }


def scales(args) -> None:
    import numpy as np

    from lince.core.settings import Settings
    from lince.features.cache import FeatureStore
    from lince.kb.adapters import WIKIDATA
    from lince.kb.store import KnowledgeBase
    from lince.ranking.modelcard import load_catboost, model_card_path
    from lince.ranking.prune import oof_bundle_card

    card = oof_bundle_card(args.bundle)
    pcard = json.loads(Path(model_card_path(card["parent"])).read_text())
    fields = Settings.__dataclass_fields__
    s = Settings(
        **{
            k: tuple(v) if isinstance(v, list) else v
            for k, v in pcard["settings"].items()
            if k in fields
        }
    )
    s = dataclasses.replace(s, prune_model_path=None)
    kb = KnowledgeBase(args.kb, WIKIDATA, read_only=True)
    store = FeatureStore(kb)
    reads = {
        "train@0.3": ("train", 0.3),
        "train@0.0": ("train", 0.0),
        "testa": ("testa", 0.0),
        "testb": ("testb", 0.0),
    }
    tabs = {k: store.table(s, sp, td, stage="cheap") for k, (sp, td) in reads.items()}
    kb.close()
    cols = list(pcard["features"])
    shipped = load_catboost(card["parent"])
    folds = [load_catboost(str(Path(args.bundle) / m)) for m in card["models"]]
    fold_of = {d: f for f, docs in enumerate(card["held_out"]) for d in docs}
    out: dict = {"bundle": args.bundle, "parent": card["parent"]}
    for name, tab in tabs.items():
        x = tab.select(cols)
        ref = shipped.predict(x, prediction_type="RawFormulaVal")
        preds = {
            f"fold{f}": m.predict(x, prediction_type="RawFormulaVal") for f, m in enumerate(folds)
        }
        res = {"shipped": score_stats(tab, ref, ref)}
        res |= {k: score_stats(tab, p, ref) for k, p in preds.items()}
        if name.startswith("train"):
            row_fold = np.empty(len(tab.y), dtype=np.int64)
            for lo, hi, _ in tab.segs:
                row_fold[lo:hi] = fold_of[tab.keys[lo][0]]
            oof = np.choose(row_fold, [preds[f"fold{f}"] for f in range(len(folds))])
            res["train oof"] = score_stats(tab, oof, ref)
        out[name] = res
        print(
            name,
            json.dumps(
                {
                    k: [v["score_mean_sd"], v["gap_mean_sd"], v["top1_given_gold"]]
                    for k, v in res.items()
                }
            ),
            flush=True,
        )
    Path(args.out).write_text(json.dumps(out, indent=1))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", type=Path, default=lock_path(), help="KB lock, held for the run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--results", default=str(RESULTS))
    c.add_argument("--in-sample", default=str(IN_SAMPLE))
    c.add_argument("--out", default="experiments/prune_s1_oof/comparison.json")
    d = sub.add_parser("diag")
    d.add_argument("--file", default="experiments/prune_s1_oof.yaml")
    d.add_argument("--results", default=str(RESULTS))
    d.add_argument("--out", default="experiments/prune_s1_oof/diag.json")
    sc = sub.add_parser("scales")
    sc.add_argument("--bundle", default="data/kb/prune_potion_oof")
    sc.add_argument("--kb", default="data/kb/wd5m.duckdb")
    sc.add_argument("--out", default="experiments/prune_s1_oof/scales.json")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    with hold(args.lock):
        {"check": check, "diag": diag, "scales": scales}[args.cmd](args)


if __name__ == "__main__":
    main()
