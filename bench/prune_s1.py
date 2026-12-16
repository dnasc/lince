"""Refit the prune_s1 experiment's rankers from the feature cache, keep them for the latency runs, and
split the testa change between prune_k 10 and 30 into its parts (issue #85).

    uv run python bench/prune_s1.py run       # the experiment; lince experiment refuses it (#87)
    uv run python bench/prune_s1.py refit
    uv run python bench/prune_s1.py gaps
    uv run python bench/prune_s1.py perf      # 12 bench/rust_perf.py runs, each loads the KB
    uv run python bench/prune_s1.py latency --source "<how the rust_perf runs were made>"

No KB: the tables come from ``.tmp/featcache`` (written by ``lince experiment experiments/prune_s1.yaml``;
the entries hold D's columns and the stage1 group), matched as ``bench/prune_width.py`` does.

``refit`` exits non-zero unless the runner's control (``base``) has config D's published correct counts
(``bench/results/combo/eval.json``, D@0/1/2) on every split, and unless each refit reproduces the
runner's correct counts. It then writes ``decomposition.json``: testa correct counts of each model on

* ``T10``, ``T30``: the testa tables at ``prune_k`` 10 and 30;
* ``T30|top10``: the rows of ``T30`` whose stage-1 rank in their mention is below 10. These are the
  candidates of ``T10`` (asserted), with the columns computed over the 30-candidate lists;
* the mentions with fewer than 10 candidates, which no ``prune_k`` cuts (same candidates in both tables).

A model trained at 10 scored on ``T30|top10`` sees only the shift of the list-relative columns; a model
trained at 30 scored there sees no extra candidates.

``latency`` summarises ``bench/rust_perf.py --profile --json`` runs named ``perf_<label><round>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from prune_width import SPLITS, STAGE2, argmax_rows, check_control, find_tables, load_card
from prune_width import mention_bounds as bounds

from kb_lock import hold, lock_path
from lince.features.cache import Table
from lince.features.registry import STAGE1_COLUMNS

RESULTS = "experiments/prune_s1/results.json"


def table(tabs: dict, pk: int, split: str, td: float) -> Table:
    if (pk, split, td) not in tabs:
        sys.exit(f"no cached table for prune_k {pk}, {split}, tag dropout {td}: run the experiment")
    t = tabs[(pk, split, td)]
    if not set(STAGE1_COLUMNS) <= set(t.columns):
        sys.exit(f"the cached prune_k {pk} {split} table lacks the stage1 columns")
    return t


def variants(res: dict, card: dict) -> dict:
    """{name: (prune_k, columns, runs)}."""
    out = {}
    for v in res["variants"]:
        name = v["name"]
        pk = int(name.split("=")[1].split()[0]) if "=" in name else card["settings"]["prune_k"]
        cols = list(card["features"]) + (list(STAGE1_COLUMNS) if "+stage1" in name else [])
        out[name] = (pk, cols, v["runs"])
    return out


def entities(t: Table) -> np.ndarray:
    ent = np.empty(len(t.y), dtype=np.int64)
    for a, _, pairs in t.segs:
        ent[a : a + len(pairs)] = [e for _, e in pairs]
    return ent


def top10_mask(t30: Table, t10: Table) -> np.ndarray:
    """Rows of ``t30`` ranked 0-9 by stage-1 score in their mention (ties by row, as ``keep_best``);
    asserts they are the candidates of ``t10``."""
    s1 = t30.select(["stage1_score"]).ravel()
    mask = np.zeros(len(s1), dtype=bool)
    for lo, hi in zip(*bounds(t30), strict=True):
        mask[lo + np.lexsort((np.arange(hi - lo), -s1[lo:hi]))[:10]] = True
    e30, e10 = entities(t30), entities(t10)
    sets30 = {(t30.keys[i][0], t30.keys[i][1], int(e30[i])) for i in np.flatnonzero(mask)}
    sets10 = {(k[0], k[1], int(e)) for k, e in zip(t10.keys, e10, strict=True)}
    if sets30 != sets10:
        sys.exit(f"T30|top10 is not T10: {len(sets30 ^ sets10)} candidates differ")
    return mask


def correct_by_mention(t: Table, score: np.ndarray, mask=None) -> dict:
    """{(doc, mention): the top candidate (among ``mask`` rows) is the gold}."""
    out = {}
    for lo, hi in zip(*bounds(t), strict=True):
        rows = np.arange(lo, hi) if mask is None else lo + np.flatnonzero(mask[lo:hi])
        out[t.keys[lo][:2]] = bool(t.y[rows[int(np.argmax(score[rows]))]])
    return out


def top1_given_gold(t: Table, score: np.ndarray) -> dict:
    has = ok = 0
    for lo, hi in zip(*bounds(t), strict=True):
        if t.y[lo:hi].any():
            has += 1
            ok += int(t.y[lo + int(np.argmax(score[lo:hi]))])
    return {"gold_in_candidates": has, "top1": ok, "acc": round(ok / has, 4)}


def gaps(args) -> None:
    """Top-1 accuracy over the mentions with the gold among the candidates, on the train table (tag
    dropout 0.3, as both models were fitted), testa and testb at prune_k 10: the stage-1 score alone
    and the saved rankers (``refit``). The ranker's train-to-testb gap is the reference for the stage-1
    model's: both mix in-sample fit with the difference between the splits."""
    from lince.ranking.modelcard import load_catboost

    tabs = find_tables(Path(args.cache), {10})
    splits = (("train", 0.3), ("testa", 0.0), ("testb", 0.0))
    out: dict = {"stage1 alone": {}, "rankers": {}}
    for split, td in splits:
        t = table(tabs, 10, split, td)
        out["stage1 alone"][split] = top1_given_gold(t, t.select(["stage1_score"]).ravel())
    for name in ("D", "Ds1"):
        for seed in (0, 1, 2):
            path = Path(args.models) / f"{name}_pk10_s{seed}.cbm"
            cols = json.loads(path.with_suffix(".cbm.json").read_text())["features"]
            model = load_catboost(str(path))
            out["rankers"][f"{name} seed {seed}"] = {
                split: top1_given_gold(
                    table(tabs, 10, split, td),
                    model.predict(
                        table(tabs, 10, split, td).select(cols), prediction_type="RawFormulaVal"
                    ),
                )
                for split, td in splits
            }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def run(args) -> None:
    """``lince experiment experiments/prune_s1.yaml`` with the in-sample stage-1 guard (#87) lifted.
    The override exists only here, to reproduce the #85 run; ``lince experiment`` keeps refusing."""
    from lince.experiments.runner import run_experiment
    from lince.experiments.spec import load_experiment

    run_experiment(load_experiment(args.file), allow_in_sample_stage1=True)


def stage1_alone(tabs: dict) -> dict:
    """Top-1 accuracy of the stage-1 score alone over the mentions whose gold is among the candidates,
    per table. The prune model was fitted on AIDA train and early-stopped on testa (its card): a gap
    between train and testb is how far its score on the ranker's training rows is in-sample."""
    out = {}
    for pk in (10, 30):
        for split, td in (("train", 0.3), ("testa", 0.0), ("testb", 0.0), ("kore50", 0.0)):
            t = table(tabs, pk, split, td)
            out[f"prune_k {pk} {split}"] = top1_given_gold(t, t.select(["stage1_score"]).ravel())
    return out


def refit(args) -> None:
    from lince.project.training import fit_catboost

    res = json.loads(Path(args.results).read_text())
    card = load_card(full=True)
    vs = variants(res, card)
    ok = check_control({n: r for n, (_, _, r) in vs.items()})
    tabs = find_tables(Path(args.cache), {pk for pk, _, _ in vs.values()})
    t10, t30 = table(tabs, 10, "testa", 0.0), table(tabs, 30, "testa", 0.0)
    mask = top10_mask(t30, t10)
    uncut = {t10.keys[lo][:2] for lo, hi in zip(*bounds(t10), strict=True) if hi - lo < 10}
    models = Path(args.models)
    models.mkdir(parents=True, exist_ok=True)
    hits: dict = {}
    importance: dict = {}
    for name, (pk, cols, runs) in vs.items():
        tr, es = table(tabs, pk, "train", 0.3), table(tabs, pk, "testa", 0.3)
        for run in runs:
            seed = run["seed"]
            model = fit_catboost(
                tr.select(cols), tr.y, tr.groups, es.select(cols), es.y, es.groups, cols,
                seed=seed, **res["catboost"],
            )  # fmt: skip
            for s in SPLITS:
                t = table(tabs, pk, s, 0.0)
                pred = model.predict(t.select(cols), prediction_type="RawFormulaVal")
                got = sum(c for _, c in argmax_rows(t, pred).values())
                if got != run["acc"][s]["correct"]:
                    ok = False
                    print(f"MISMATCH {name} seed {seed} {s}: {got} vs {run['acc'][s]['correct']}")
            p10 = model.predict(t10.select(cols), prediction_type="RawFormulaVal")
            p30 = model.predict(t30.select(cols), prediction_type="RawFormulaVal")
            hits[(name, seed)] = {
                "T10": correct_by_mention(t10, p10),
                "T30": correct_by_mention(t30, p30),
                "T30|top10": correct_by_mention(t30, p30, mask),
            }
            tag = "s1" if "+stage1" in name else ""
            if tag:
                imp = dict(
                    zip(
                        cols,
                        model.get_feature_importance(type="PredictionValuesChange"),
                        strict=True,
                    )
                )
                importance[(name, seed)] = {c: round(float(imp[c]), 2) for c in STAGE1_COLUMNS}
            path = models / f"D{tag}_pk{pk}_s{seed}.cbm"
            model.save_model(str(path))
            settings = {**card["settings"], "prune_k": pk, "stage1_score": bool(tag)}
            path.with_suffix(".cbm.json").write_text(
                json.dumps({**card, "features": cols, "settings": settings}, indent=1)
            )
            print(name, seed, "refit ok", flush=True)
    out = {
        "testa_mentions_with_candidates": len(hits[next(iter(hits))]["T10"]),
        "testa_mentions_below_10_candidates": len(uncut),
        "t30_top10_rows": int(mask.sum()),
        "t10_rows": len(t10.y),
        "stage1_alone": stage1_alone(tabs),
        "stage1_importance": {f"{n} seed {sd}": v for (n, sd), v in importance.items()},
        "cells": {},
    }
    for name, (_, _, runs) in vs.items():
        for table_name in ("T10", "T30|top10", "T30"):
            per_seed = [hits[(name, r["seed"])][table_name] for r in runs]
            out["cells"][f"{name} on {table_name}"] = {
                "correct": [sum(h.values()) for h in per_seed],
                "correct_below_10": [sum(h[m] for m in uncut) for h in per_seed],
            }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if not ok:
        sys.exit(1)


# label -> (model file, prune_k); one KB load per run, three rounds in different orders
PERF_RUNS = {
    "pk10": ("D_pk10_s0.cbm", 10),
    "pk10s1": ("Ds1_pk10_s0.cbm", 10),
    "pk30": ("D_pk30_s0.cbm", 30),
    "pk30s1": ("Ds1_pk30_s0.cbm", 30),
}
PERF_ORDERS = {
    "": ("pk10", "pk10s1", "pk30", "pk30s1"),
    "_r2": ("pk30s1", "pk30", "pk10s1", "pk10"),
    "_r3": ("pk10", "pk30s1", "pk10s1", "pk30"),
}


def perf(args) -> None:
    """Run ``bench/rust_perf.py`` (1 thread, cold-cache profile) for each label and round, one after
    the other (each loads the KB: run it alone on the machine)."""
    import subprocess

    for rnd, order in PERF_ORDERS.items():
        for lab in order:
            model, pk = PERF_RUNS[lab]
            cmd = [sys.executable, str(Path(__file__).with_name("rust_perf.py")), "--model",
                   str(Path(args.models) / model), "--prune-k", str(pk), "--threads", "1",
                   "--profile", "--no-parity", "--json", str(Path(args.dir) / f"perf_{lab}{rnd}.json")]  # fmt: skip
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)  # noqa: S603 (fixed argv, local script)


def latency(args) -> None:
    labels, rounds = args.labels.split(","), args.rounds.split(",")
    out: dict = {"source": args.source, "stage2_stages": list(STAGE2), "rounds": {}, "median": {}}
    for lab in labels:
        rows = []
        for r in rounds:
            d = json.loads((Path(args.dir) / f"perf_{lab}{r}.json").read_text())
            p = d["profile_cold_1thread"]["stages_ms_per_doc"]
            rows.append(
                {
                    "stage2_ms_doc": round(sum(p[s] for s in STAGE2), 2),
                    "s1_ms_doc": round(p["s1_features"] + p["s1_prune_gbdt"], 2),
                    "total_ms_doc": p["total_annotate"],
                    "docs_s_1thread_cold": d["levels"][0]["pool_cold_docs_s"],
                    "loadavg": d["levels"][0]["load"],
                }
            )
        out["rounds"][lab] = rows
        out["median"][lab] = {
            f: round(float(np.median([x[f] for x in rows])), 2)
            for f in ("stage2_ms_doc", "s1_ms_doc", "total_ms_doc", "docs_s_1thread_cold")
        }
    base = out["rounds"][labels[0]]
    out[f"paired_total_vs_{labels[0]}_pct"] = {
        lab: [
            round(100 * (x["total_ms_doc"] / b["total_ms_doc"] - 1))
            for x, b in zip(out["rounds"][lab], base, strict=True)
        ]
        for lab in labels[1:]
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", type=Path, default=lock_path(), help="KB lock, held for the run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refit")
    r.add_argument("--results", default=RESULTS)
    r.add_argument("--cache", default=".tmp/featcache")
    r.add_argument("--models", default=".tmp/prune_s1/models")
    r.add_argument("--out", default="experiments/prune_s1/decomposition.json")
    rn = sub.add_parser("run", help="the experiment, with the in-sample stage-1 guard lifted")
    rn.add_argument("--file", default="experiments/prune_s1.yaml")
    gp = sub.add_parser("gaps")
    gp.add_argument("--cache", default=".tmp/featcache")
    gp.add_argument("--models", default=".tmp/prune_s1/models")
    gp.add_argument("--out", default="experiments/prune_s1/train_gaps.json")
    pf = sub.add_parser("perf")
    pf.add_argument("--models", default=".tmp/prune_s1/models")
    pf.add_argument("--dir", default=".tmp/prune_s1")
    lt = sub.add_parser("latency")
    lt.add_argument("--dir", default=".tmp/prune_s1")
    lt.add_argument("--labels", default="pk10,pk10s1,pk30,pk30s1")
    lt.add_argument("--rounds", default=",_r2,_r3", help="file suffix of each round")
    lt.add_argument("--source", default="", help="how the runs were made, copied into the output")
    lt.add_argument("--out", default="experiments/prune_s1/latency.json")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    with hold(args.lock):
        {"refit": refit, "run": run, "gaps": gaps, "perf": perf, "latency": latency}[args.cmd](args)


if __name__ == "__main__":
    main()
