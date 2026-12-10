"""Refit the prune_width experiment's rankers from the feature cache, keep them, and follow the
KORE50 golds that config D's stage-1 prune cut (issue #81).

    uv run python bench/prune_width.py --results experiments/prune_width/results.json \
        --error-split .tmp/error_split/kore50.jsonl.gz --out experiments/prune_width/pruned_golds.json

No KB: the tables come from ``.tmp/featcache`` (written by ``lince experiment
experiments/prune_width.yaml``), matched by split, tag dropout, ``prune_k`` and the current
FEATURE_VERSION. Each fit repeats the runner's (same columns, CatBoost parameters and seed) and
must reproduce its correct counts on every split, else the script exits non-zero. Models and cards
go to ``--models`` (default ``.tmp/prune_width/models``) for ``bench/rust_perf.py --model``.
The pruned golds are the KORE50 mentions ``bench/error_split.py collect`` recorded as in the
candidate pool but outside D's top 10 (``gold_in_pool`` and not ``gold_in_kept``).
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from lince.features.cache import FEATURE_DIGESTS, FEATURE_VERSION, Table
from lince.project.training import fit_catboost

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "data/kb/ranker_combo_D_s0.cbm.json"


def find_tables(cache: Path, prune_ks) -> dict:
    """{(prune_k, split, tag_dropout): Table}, the newest entry of each under the current version."""
    found: dict = {}
    for f in sorted(cache.glob("*.pkl")):
        d = pickle.loads(f.read_bytes())  # noqa: S301 (the cache this repo wrote)
        key = d["meta"]["key"]
        if (
            key.get("feature_version") != FEATURE_VERSION
            or key.get("feature_digest") != FEATURE_DIGESTS[FEATURE_VERSION]
        ):
            continue
        k = (key["settings"]["prune_k"], key["split"], key["tag_dropout"])
        if k[0] in prune_ks and (k not in found or d["meta"]["created"] > found[k].meta["created"]):
            found[k] = Table(**d)
    return found


def argmax_rows(tab: Table, score) -> dict:
    """{(doc id, mention index): (gold among the candidates, top candidate is the gold)}."""
    out = {}
    g = np.asarray(tab.groups)
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    for lo, hi in zip(starts, np.r_[starts[1:], len(g)], strict=True):
        doc, mi, _ = tab.keys[lo]
        out[(doc, mi)] = (bool(tab.y[lo:hi].any()), bool(tab.y[lo + int(np.argmax(score[lo:hi]))]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="experiments/prune_width/results.json")
    ap.add_argument("--error-split", required=True, help="kore50.jsonl.gz of error_split collect")
    ap.add_argument("--cache", default=".tmp/featcache")
    ap.add_argument("--models", default=".tmp/prune_width/models")
    ap.add_argument("--out", default="experiments/prune_width/pruned_golds.json")
    args = ap.parse_args()

    res = json.loads(Path(args.results).read_text())
    card = json.loads(CARD.read_text())
    cols = card["features"]
    cb = res["catboost"]
    runs = {v["name"]: v["runs"] for v in res["variants"]}
    variants = {n: int(n.split("=")[1]) if "=" in n else card["settings"]["prune_k"] for n in runs}
    tabs = find_tables(Path(args.cache), set(variants.values()))
    with gzip.open(args.error_split, "rt", encoding="utf-8") as fh:
        recs = [json.loads(line) for line in fh]
    pruned = [r for r in recs if r["in_kb"] and r["gold_in_pool"] and not r["gold_in_kept"]]
    models = Path(args.models)
    models.mkdir(parents=True, exist_ok=True)
    out: dict = {"pruned_by_d": [f"{r['surface']} ({r['gold']})" for r in pruned], "variants": {}}
    ok = True
    for name, pk in variants.items():
        tr, es = tabs[(pk, "train", 0.3)], tabs[(pk, "testa", 0.3)]
        evals = {s: tabs[(pk, s, 0.0)] for s in ("testa", "testb", "kore50", "reuters128")}
        rows = []
        for run in runs[name]:
            seed = run["seed"]
            model = fit_catboost(
                tr.select(cols),
                tr.y,
                tr.groups,
                es.select(cols),
                es.y,
                es.groups,
                cols,
                seed=seed,
                **cb,
            )
            correct = {}
            for s, t in evals.items():
                hits = argmax_rows(
                    t, model.predict(t.select(cols), prediction_type="RawFormulaVal")
                )
                correct[s] = sum(c for _, c in hits.values())
                if correct[s] != run["acc"][s]["correct"]:
                    ok = False
                    print(
                        f"MISMATCH {name} seed {seed} {s}: {correct[s]} vs {run['acc'][s]['correct']}"
                    )
                if s == "kore50":
                    k50 = hits
            path = models / f"D_pk{pk}_s{seed}.cbm"
            model.save_model(str(path))
            path.with_suffix(".cbm.json").write_text(
                json.dumps({**card, "settings": {**card["settings"], "prune_k": pk}}, indent=1)
            )
            reach = [k50.get((r["doc"], r["mi"]), (False, False)) for r in pruned]
            rows.append(
                {
                    "seed": seed,
                    "correct": correct,
                    "pruned_golds_reach_ranker": sum(a for a, _ in reach),
                    "pruned_golds_linked": sum(b for _, b in reach),
                    "linked": [r["surface"] for r, (_, b) in zip(pruned, reach, strict=True) if b],
                }
            )
            print(name, json.dumps(rows[-1]), flush=True)
        out["variants"][name] = {"prune_k": pk, "seeds": rows}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
