"""Refit the prune_width experiment's rankers from the feature cache, keep them, and follow the
KORE50 golds that config D's stage-1 prune cut (issue #81).

    uv run python bench/prune_width.py refit --error-split .tmp/error_split/kore50.jsonl.gz
    uv run python bench/prune_width.py stats

No KB: the tables come from ``.tmp/featcache`` (written by ``lince experiment
experiments/prune_width.yaml``), matched by split, tag dropout, ``prune_k`` and the current
FEATURE_VERSION; entries of other versions are skipped and counted.

``refit`` repeats each of the runner's fits (same columns, CatBoost parameters and seed) and exits
non-zero unless it reproduces the runner's correct counts on every split, or unless the runner's
control (``base``) differs from config D's published counts (``bench/results/combo/eval.json``,
D@0/1/2). Models and cards go to ``--models`` for ``bench/rust_perf.py --model``.
``--error-split`` is the ``kore50.jsonl.gz`` that ``bench/error_split.py collect`` writes; the pruned
golds are its mentions with the gold in the candidate pool but outside D's top 10.

``stats`` writes the table sizes the write-up quotes: rows, positives and negatives per split, the
mentions with fewer candidates than ``prune_k`` (their stage-1 model is skipped), and how many
columns change value on the testb rows a wider table shares with the ``prune_k`` 10 table.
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

ROOT = Path(__file__).resolve().parents[1]
CARDS = (
    ROOT / "data/kb/ranker_combo_D_s0.cbm.json",
    ROOT / "tests/fixtures/ranker_combo_D_s0.cbm.json",
)
EVAL = ROOT / "bench/results/combo/eval.json"
SPLITS = ("testa", "testb", "kore50", "reuters128")


def load_card(full: bool) -> dict:
    """Config D's card. ``stats`` needs only its settings, which the test fixture also holds; ``refit``
    needs the full card (feature list, artefacts) in ``data/kb``."""
    for p in CARDS[:1] if full else CARDS:
        if p.exists():
            return json.loads(p.read_text())
    sys.exit(
        f"config D's card not found: {' or '.join(str(p) for p in (CARDS[:1] if full else CARDS))}"
    )


def find_tables(cache: Path, prune_ks) -> dict:
    """{(prune_k, split, tag_dropout): Table}, the newest entry of each under the current version."""
    found: dict = {}
    other = 0
    for f in sorted(cache.glob("*.pkl")):
        d = pickle.loads(f.read_bytes())  # noqa: S301 (the cache this repo wrote)
        key = d["meta"]["key"]
        if (
            key.get("feature_version") != FEATURE_VERSION
            or key.get("feature_digest") != FEATURE_DIGESTS[FEATURE_VERSION]
        ):
            other += 1
            continue
        k = (key["settings"]["prune_k"], key["split"], key["tag_dropout"])
        if k[0] in prune_ks and (k not in found or d["meta"]["created"] > found[k].meta["created"]):
            found[k] = Table(**d)
    if other:
        print(f"skipped {other} cache entries of another feature version than {FEATURE_VERSION}")
    return found


def table(tabs: dict, pk: int, split: str, td: float) -> Table:
    if (pk, split, td) not in tabs:
        sys.exit(
            f"no cached table for prune_k {pk}, {split}, tag dropout {td} (feature version "
            f"{FEATURE_VERSION}): run `lince experiment experiments/prune_width.yaml` first"
        )
    return tabs[(pk, split, td)]


def mention_bounds(tab: Table):
    g = np.asarray(tab.groups)
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    return starts, np.r_[starts[1:], len(g)]


def argmax_rows(tab: Table, score) -> dict:
    """{(doc id, mention index): (gold among the candidates, top candidate is the gold)}."""
    out = {}
    for lo, hi in zip(*mention_bounds(tab), strict=True):
        doc, mi, _ = tab.keys[lo]
        out[(doc, mi)] = (bool(tab.y[lo:hi].any()), bool(tab.y[lo + int(np.argmax(score[lo:hi]))]))
    return out


def variants_of(res: dict, card: dict) -> tuple[dict, dict]:
    runs = {v["name"]: v["runs"] for v in res["variants"]}
    pks = {n: int(n.split("=")[1]) if "=" in n else card["settings"]["prune_k"] for n in runs}
    return runs, pks


def check_control(runs: dict) -> bool:
    published = json.loads(EVAL.read_text())
    ok = True
    for run in runs["base"]:
        ref = published[f"D@{run['seed']}"]
        for s in SPLITS:
            if run["acc"][s]["correct"] != ref[s]["correct"]:
                ok = False
                print(
                    f"CONTROL seed {run['seed']} {s}: {run['acc'][s]['correct']} vs {ref[s]['correct']}"
                )
    print("control equals eval.json D@0/1/2" if ok else "control differs from eval.json")
    return ok


def refit(args) -> None:
    from lince.project.training import fit_catboost

    res = json.loads(Path(args.results).read_text())
    card = load_card(full=True)
    cols = card["features"]
    runs, pks = variants_of(res, card)
    ok = check_control(runs)
    tabs = find_tables(Path(args.cache), set(pks.values()))
    with gzip.open(args.error_split, "rt", encoding="utf-8") as fh:
        recs = [json.loads(line) for line in fh]
    pruned = [r for r in recs if r["in_kb"] and r["gold_in_pool"] and not r["gold_in_kept"]]
    pruned_keys = {(r["doc"], r["mi"]) for r in pruned}
    models = Path(args.models)
    models.mkdir(parents=True, exist_ok=True)
    out: dict = {"pruned_by_d": [f"{r['surface']} ({r['gold']})" for r in pruned], "variants": {}}
    k50_by: dict = {}
    for name, pk in pks.items():
        tr, es = table(tabs, pk, "train", 0.3), table(tabs, pk, "testa", 0.3)
        evals = {s: table(tabs, pk, s, 0.0) for s in SPLITS}
        rows = []
        for run in runs[name]:
            seed = run["seed"]
            model = fit_catboost(
                tr.select(cols), tr.y, tr.groups, es.select(cols), es.y, es.groups, cols,
                seed=seed, **res["catboost"],
            )  # fmt: skip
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
                    k50_by[(name, seed)] = hits
            path = models / f"D_pk{pk}_s{seed}.cbm"
            model.save_model(str(path))
            path.with_suffix(".cbm.json").write_text(
                json.dumps({**card, "settings": {**card["settings"], "prune_k": pk}}, indent=1)
            )
            k50, base = k50_by[(name, seed)], k50_by[("base", seed)]
            reach = [k50.get((r["doc"], r["mi"]), (False, False)) for r in pruned]
            # the other mentions: KORE50 mentions D (same seed) already had candidates for
            rest = [m for m in base if m not in pruned_keys]
            rows.append(
                {
                    "seed": seed,
                    "correct": correct,
                    "pruned_golds_reach_ranker": sum(a for a, _ in reach),
                    "pruned_golds_linked": sum(b for _, b in reach),
                    "linked": [r["surface"] for r, (_, b) in zip(pruned, reach, strict=True) if b],
                    "other_kore50_gained": sum(k50[m][1] and not base[m][1] for m in rest),
                    "other_kore50_lost": sum(base[m][1] and not k50[m][1] for m in rest),
                }
            )
            print(name, json.dumps(rows[-1]), flush=True)
        out["variants"][name] = {"prune_k": pk, "seeds": rows}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")
    if not ok:
        sys.exit(1)


def split_stats(tab: Table, pk: int) -> dict:
    lo, hi = mention_bounds(tab)
    n = hi - lo
    pos = int(tab.y.sum())
    return {
        "rows": len(tab.y),
        "mentions_with_candidates": len(n),
        "positives": pos,
        "negatives": len(tab.y) - pos,
        "mentions_below_prune_k": int((n < pk).sum()),
    }


def shared_row_diff(narrow: Table, wide: Table) -> dict:
    def rows(t: Table) -> dict:
        return {
            (t.keys[a + j][0], mi, e): t.X[a + j]
            for a, _, pairs in t.segs
            for j, (mi, e) in enumerate(pairs)
        }

    rn, rw = rows(narrow), rows(wide)
    shared = [k for k in rn if k in rw]
    differ = np.zeros(len(narrow.columns), dtype=int)
    for k in shared:
        differ += ~np.isclose(rn[k], rw[k], equal_nan=True)
    return {
        "narrow_rows": len(rn),
        "narrow_rows_missing_in_wide": len(rn) - len(shared),
        "columns": len(narrow.columns),
        "columns_that_differ": int((differ > 0).sum()),
        "rows_differing_per_column": {
            c: int(x) for c, x in zip(narrow.columns, differ, strict=True) if x
        },
    }


def stats(args) -> None:
    res = json.loads(Path(args.results).read_text())
    _, pks = variants_of(res, load_card(full=False))
    tabs = find_tables(Path(args.cache), set(pks.values()))
    narrow = min(pks.values())
    out: dict = {"feature_version": FEATURE_VERSION, "prune_k": {}}
    for pk in sorted(set(pks.values())):
        entry = {
            "train (tag dropout 0.3)": split_stats(table(tabs, pk, "train", 0.3), pk),
            "testa (tag dropout 0.3)": split_stats(table(tabs, pk, "testa", 0.3), pk),
            **{s: split_stats(table(tabs, pk, s, 0.0), pk) for s in SPLITS},
        }
        if pk != narrow:
            entry[f"testb rows shared with prune_k {narrow}"] = shared_row_diff(
                table(tabs, narrow, "testb", 0.0), table(tabs, pk, "testb", 0.0)
            )
        out["prune_k"][pk] = entry
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


STAGE2 = ("s2_features", "s2_coherence", "s2_kge", "s2_other_cols", "s2_gbdt")


def latency(args) -> None:
    """Summarise ``bench/rust_perf.py --profile --json`` runs named ``perf_pk<k><round>.json``."""
    ks, rounds = [int(k) for k in args.prune_k.split(",")], args.rounds.split(",")
    out: dict = {"source": args.source, "stage2_stages": list(STAGE2), "rounds": {}, "median": {}}
    for k in ks:
        rows = []
        for r in rounds:
            d = json.loads((Path(args.dir) / f"perf_pk{k}{r}.json").read_text())
            p = d["profile_cold_1thread"]["stages_ms_per_doc"]
            rows.append(
                {
                    "stage2_ms_doc": round(sum(p[s] for s in STAGE2), 2),
                    "total_ms_doc": p["total_annotate"],
                    "s1_prune_ms_doc": p["s1_prune_gbdt"],
                    "docs_s_1thread_cold": d["levels"][0]["pool_cold_docs_s"],
                    "loadavg": d["levels"][0]["load"],
                }
            )
        out["rounds"][k] = rows
        out["median"][k] = {
            f: round(float(np.median([x[f] for x in rows])), 2)
            for f in ("stage2_ms_doc", "total_ms_doc", "docs_s_1thread_cold")
        }
    base = out["rounds"][ks[0]]
    out[f"paired_stage2_vs_prune_k_{ks[0]}_pct"] = {
        k: [
            round(100 * (x["stage2_ms_doc"] / b["stage2_ms_doc"] - 1))
            for x, b in zip(out["rounds"][k], base, strict=True)
        ]
        for k in ks[1:]
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refit")
    r.add_argument("--error-split", required=True, help="kore50.jsonl.gz from error_split collect")
    r.add_argument("--models", default=".tmp/prune_width/models")
    r.add_argument("--out", default="experiments/prune_width/pruned_golds.json")
    s = sub.add_parser("stats")
    s.add_argument("--out", default="experiments/prune_width/table_stats.json")
    for p in (r, s):
        p.add_argument("--results", default="experiments/prune_width/results.json")
        p.add_argument("--cache", default=".tmp/featcache")
    lt = sub.add_parser("latency")
    lt.add_argument("--dir", default=".tmp/prune_width")
    lt.add_argument("--prune-k", default="10,20,30")
    lt.add_argument("--rounds", default=",_r2,_r3", help="file suffix of each round")
    lt.add_argument("--source", default="", help="how the runs were made, copied into the output")
    lt.add_argument("--out", default="experiments/prune_width/latency.json")
    args = ap.parse_args()
    {"refit": refit, "stats": stats, "latency": latency}[args.cmd](args)


if __name__ == "__main__":
    main()
