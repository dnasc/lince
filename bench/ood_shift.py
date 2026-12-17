"""Which feature groups of a ranker carry signal that does not transfer from AIDA to other corpora.

    uv run python bench/ood_shift.py features --model data/kb/ranker_combo_D_s0.cbm \
        --corpora testa,kore50,reuters128,testa_notags --dump .tmp/w11-213/dump --out .tmp/ood_shift
    uv run python bench/ood_shift.py report .tmp/ood_shift \
        --models data/kb/ranker_combo_D_s0.cbm,data/kb/ranker_combo_D_s1.cbm \
        --dump .tmp/w11-213/dump --corpora testa,kore50,reuters128,testa_notags

``features`` reads the ranker's feature table of each corpus from the feature cache (extracting it
under the KB lock on a miss) and saves the model's columns. It fails unless each model's argmax
gives the correct counts of the ``bench/error_split.py collect`` dump. ``<corpus>_notags`` is that
corpus with every NER tag hidden, as KORE50 and Reuters-128 come. ``report`` needs no KB: it
joins the tables with the dump's error categories and prints, per corpus, the error split, the
confidence of the errors, each feature group's share of the mean |SHAP|, the groups that decide
ranking errors and correct links (pairwise SHAP), and the shift of the gold rows' feature values
against the first corpus. Paths are relative to ``LINCE_DATA_ROOT`` when set.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.kb_lock import hold, lock_path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RECALL = ("no_candidate", "pruned")
# legal-form words a lookup retry (#238) would strip; "International" and "Holdings" are names
SUFFIX = re.compile(r"\b(?:Inc|Incs|Corp|Corps|Co|Plc|PLC|PLCs|Ltd)\.?$")


def segments(groups) -> list[tuple[int, int]]:
    """Row ranges of each mention (rows are contiguous per mention)."""
    g = np.asarray(groups)
    if not len(g):
        return []
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ends = np.r_[starts[1:], len(g)]
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def argmax_correct(scores: np.ndarray, y: np.ndarray, segs) -> int:
    return sum(int(y[a + int(np.argmax(scores[a:b]))]) for a, b in segs)


def group_sums(shap: np.ndarray, cols, group_of) -> tuple[list[str], np.ndarray]:
    """Per-row SHAP summed per feature group (the bias column is dropped)."""
    names = sorted({group_of(c) for c in cols})
    out = np.zeros((shap.shape[0], len(names)))
    for j, c in enumerate(cols):
        out[:, names.index(group_of(c))] += shap[:, j]
    return names, out


def abs_share(gs: np.ndarray) -> np.ndarray:
    """Each group's share of the summed mean |SHAP|."""
    a = np.abs(gs).mean(axis=0)
    return a / a.sum() if a.sum() else a


def pairwise(scores, gs, y, segs) -> dict[str, list]:
    """For every mention whose gold has a row: the per-group SHAP of the top row minus the gold row
    (an error) or of the gold minus the best other row (a correct link). A group is decisive when its
    difference alone exceeds the score gap: without it the pair would swap."""
    out = {"err": [], "err_gap": [], "ok": [], "ok_gap": []}
    for a, b in segs:
        yy = y[a:b]
        if not yy.any():
            continue
        s = scores[a:b]
        g = int(np.argmax(yy))
        top = int(np.argmax(s))
        if top != g:
            out["err"].append(gs[a + top] - gs[a + g])
            out["err_gap"].append(s[top] - s[g])
        elif b - a > 1:
            rest = [k for k in range(b - a) if k != g]
            r = rest[int(np.argmax(s[rest]))]
            out["ok"].append(gs[a + g] - gs[a + r])
            out["ok_gap"].append(s[g] - s[r])
    return out


def decisive(diffs: list, gaps: list, n_groups: int) -> np.ndarray:
    """Per group, how many pairs it alone decides (its difference is larger than the gap)."""
    if not diffs:
        return np.zeros(n_groups, dtype=int)
    d, gap = np.asarray(diffs), np.asarray(gaps)[:, None]
    return (d > gap).sum(axis=0)


def smd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Standardised mean difference of b against a, per column (pooled sd; 0 where both are flat)."""
    sd = np.sqrt((a.var(axis=0) + b.var(axis=0)) / 2)
    diff = b.mean(axis=0) - a.mean(axis=0)
    return np.divide(diff, sd, out=np.zeros_like(diff), where=sd > 0)


def load_dump(path: Path, corpus: str) -> list[dict]:
    with gzip.open(path / f"{corpus}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def features(args) -> None:
    from bench.error_split import settings_of

    from lince.features.cache import FeatureStore
    from lince.kb.adapters import WIKIDATA
    from lince.kb.store import KnowledgeBase
    from lince.ranking.modelcard import load_catboost

    kb = KnowledgeBase(args.kb, WIKIDATA, read_only=True)
    s = settings_of(args.model)
    cols = json.loads(Path(args.model + ".json").read_text())["features"]
    store = FeatureStore(kb)
    meta = json.loads((Path(args.dump) / "meta.json").read_text())
    models = [load_catboost(m) for m in meta["models"]]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.corpora.split(","):
        # "<corpus>_notags" hides every NER tag, as KORE50 and Reuters-128 come (no dump to check)
        corpus, notags = name.removesuffix("_notags"), name.endswith("_notags")
        tab = store.table(s, corpus, tag_dropout=1.0 if notags else 0.0)
        x = tab.select(cols)
        segs = segments(tab.groups)
        got = [argmax_correct(m.predict(x), tab.y, segs) for m in models]
        if not notags:
            assert got == meta["correct"][name], (name, got, meta["correct"][name])
        print(
            f"{name}: {x.shape[0]} rows, {len(segs)} mentions, in-KB {tab.n_inkb}, correct {got}",
            flush=True,
        )
        np.savez_compressed(
            out / f"{name}.npz", X=x, y=tab.y, groups=np.asarray(tab.groups), n_inkb=tab.n_inkb
        )
    (out / "columns.json").write_text(json.dumps(cols))


def table(head: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def dump_rows(name: str, recs: list[dict], k: int, ref_conf: dict) -> tuple[list, list]:
    """Error split and confidence rows of model ``k``; ``ref_conf`` keeps the first corpus's top
    scores of correct links per model, whose median marks a confident error."""
    from bench.error_split import by_doc, category, margin, top_score

    docs = by_doc(recs)
    cats = collections.Counter(
        category(r, k, docs[r["doc"]]) or "correct" for r in recs if r["in_kb"]
    )
    n = sum(cats.values())
    rec = sum(cats[c] for c in RECALL)
    rank = n - cats["correct"] - rec
    split = [name, k, n, cats["correct"], rec, rank, f"{100 * rec / max(rec + rank, 1):.1f}%"]
    errs = [r for r in recs if r["in_kb"] and r["pred"][k] != r["gold"] and r["cands"]]
    oks = [r for r in recs if r["in_kb"] and r["pred"][k] == r["gold"] and r["cands"]]
    ts_e = np.asarray([top_score(r, k) for r in errs])
    ts_o = [top_score(r, k) for r in oks]
    cut = float(np.quantile(ref_conf.setdefault(k, ts_o), 0.5))
    mg = np.asarray([margin(r, k) for r in errs])
    conf = [
        name,
        k,
        len(errs),
        f"{np.median(ts_o):.2f}",
        f"{np.median(ts_e):.2f}",
        f"{100 * np.mean(ts_e >= cut):.1f}%",
        f"{100 * np.mean(mg >= 1):.1f}%",
    ]
    return split, conf


def recall_misses(recs: list[dict]) -> dict:
    """Golds that never reach the ranker (the same for every model): missing from the candidate
    pool, or cut by the stage-1 pruner (with the gold's stage-1 ranks)."""
    nocand = [r for r in recs if r["in_kb"] and not r["gold_in_pool"]]
    pruned = [r for r in recs if r["in_kb"] and r["gold_in_pool"] and not r["gold_in_kept"]]
    return {
        "no_candidate": len(nocand),
        "pruned": len(pruned),
        "pruned_ranks": sorted(r["gold_s1_rank"] for r in pruned if r["gold_s1_rank"]),
        "suffix": [r["surface"].strip() for r in nocand if SUFFIX.search(r["surface"].strip())],
    }


def recall_section(dump: Path, corpora: list[str]) -> str:
    rows, lists = [], []
    for name in corpora:
        m = recall_misses(load_dump(dump, name))
        ranks = m["pruned_ranks"]
        span = f"{ranks[0]}-{ranks[-1]}" if ranks else "-"
        rows.append([name, m["no_candidate"], m["pruned"], span, len(m["suffix"])])
        lists.append(f"- {name}: " + "; ".join(m["suffix"]))
    return (
        f"\n## Recall misses (no candidate, pruned; company suffix = `{SUFFIX.pattern}` on the "
        "no-candidate surfaces)\n\n"
        + table(["corpus", "no candidate", "pruned", "pruned s1 ranks", "suffix"], rows)
        + "\n\nNo-candidate surfaces ending in a company suffix:\n\n"
        + "\n".join(lists)
    )


def report(args) -> None:
    from catboost import Pool

    from lince.features.registry import group_of
    from lince.ranking.modelcard import load_catboost

    path, dump = Path(args.path), Path(args.dump)
    cols = json.loads((path / "columns.json").read_text())
    models = [load_catboost(m) for m in args.models.split(",")]
    corpora = args.corpora.split(",")
    names: list[str] = []
    share: dict = {}
    dec: dict = {}
    gold_x: dict = {}
    split_rows, conf_rows, acc_rows = [], [], []
    ref_conf: dict[int, list[float]] = {}
    for name in corpora:
        z = np.load(path / f"{name}.npz")
        x, y, groups = z["X"], z["y"], z["groups"]
        segs = segments(groups)
        gold_x[name] = x[y == 1]
        recs = load_dump(dump, name) if (dump / f"{name}.jsonl.gz").exists() else None
        for k, m in enumerate(models):
            if recs is not None:
                sr, cr = dump_rows(name, recs, k, ref_conf)
                split_rows.append(sr)
                conf_rows.append(cr)
            shap = m.get_feature_importance(Pool(x), type="ShapValues")[:, :-1]
            names, gs = group_sums(shap, cols, group_of)
            share[name, k] = abs_share(gs)
            scores = m.predict(x)
            ok = argmax_correct(scores, y, segs)
            n, scored = int(z["n_inkb"]), sum(bool(y[a:b].any()) for a, b in segs)
            acc_rows.append(
                [
                    name,
                    k,
                    n,
                    ok,
                    f"{100 * ok / n:.2f}",
                    scored,
                    f"{100 * (scored - ok) / scored:.1f}%",
                ]
            )
            pw = pairwise(scores, gs, y, segs)
            dec[name, k] = (
                decisive(pw["err"], pw["err_gap"], len(names)),
                decisive(pw["ok"], pw["ok_gap"], len(names)),
                len(pw["err"]),
                len(pw["ok"]),
                np.mean(pw["err"], axis=0) if pw["err"] else np.zeros(len(names)),
            )
    print("## In-KB accuracy of the feature tables\n")
    print(
        table(
            ["corpus", "seed", "in-KB", "correct", "accuracy", "gold scored", "wrong, gold scored"],
            acc_rows,
        )
    )
    print(recall_section(dump, [c for c in corpora if (dump / f"{c}.jsonl.gz").exists()]))
    print("\n## Error split (dump categories; recall = no_candidate + pruned)\n")
    print(
        table(
            ["corpus", "seed", "in-KB", "correct", "recall", "ranking", "recall share"], split_rows
        )
    )
    print(
        f"\n## Confidence (top score; 'confident' = at least the median top score of correct "
        f"{corpora[0]} links of the same seed)\n"
    )
    print(
        table(
            [
                "corpus",
                "seed",
                "errors scored",
                "median top, correct",
                "median top, errors",
                "confident errors",
                "errors with margin >= 1",
            ],
            conf_rows,
        )
    )
    nm = len(models)
    print("\n## Share of mean |SHAP| per group (mean of the seeds)\n")
    mean_share = {c: np.mean([share[c, k] for k in range(nm)], axis=0) for c in corpora}
    order = np.argsort(-mean_share[corpora[0]])
    print(
        table(
            ["group", *corpora, *(f"{c} - {corpora[0]}" for c in corpora[1:])],
            [
                [
                    names[j],
                    *(f"{100 * mean_share[c][j]:.1f}" for c in corpora),
                    *(
                        f"{100 * (mean_share[c][j] - mean_share[corpora[0]][j]):+.1f}"
                        for c in corpora[1:]
                    ),
                ]
                for j in order
            ],
        )
    )
    print(decisive_table(dec, names, corpora, nm, order))
    print(shift_table(gold_x, corpora, cols, group_of, args.top))


def decisive_table(dec: dict, names: list[str], corpora: list[str], nm: int, order) -> str:
    rows = []
    for j in order:
        row = [names[j]]
        for c in corpora:
            e = sum(int(dec[c, k][0][j]) for k in range(nm))
            o = sum(int(dec[c, k][1][j]) for k in range(nm))
            push = np.mean([dec[c, k][4][j] for k in range(nm)])
            row += [f"{e} / {o}", f"{push:+.2f}"]
        rows.append(row)
    head = ["group"]
    for c in corpora:
        ne = sum(dec[c, k][2] for k in range(nm))
        no = sum(dec[c, k][3] for k in range(nm))
        head += [f"{c} err/ok (of {ne}/{no})", f"{c} push"]
    return (
        "\n## Decisive groups (sum over seeds): errors the group alone puts the wrong row above "
        "the gold / correct links it alone keeps above the runner-up; mean SHAP push to the "
        "wrong row over ranking errors\n\n" + table(head, rows)
    )


def shift_table(gold_x: dict, corpora: list[str], cols, group_of, top: int) -> str:
    ref, rest = corpora[0], corpora[1:]
    shifts = {c: smd(gold_x[ref], gold_x[c]) for c in rest}
    order = sorted(range(len(cols)), key=lambda j: -max(abs(shifts[c][j]) for c in rest))[:top]
    rows = [[cols[j], group_of(cols[j]), *(f"{shifts[c][j]:+.2f}" for c in rest)] for j in order]
    head = f"\n## Gold-row feature shift against {ref} (standardised mean difference)\n\n"
    return head + table(["feature", "group", *(f"{c} SMD" for c in rest)], rows)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lock", type=Path, default=lock_path(), help="KB lock, held by features")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--model", required=True, help="model card whose settings and columns to use")
    f.add_argument("--corpora", default="testa,kore50,reuters128")
    f.add_argument("--dump", required=True, help="bench/error_split.py collect output")
    f.add_argument("--kb", default="data/kb/wd5m.duckdb")
    f.add_argument("--out", default=".tmp/ood_shift")
    r = sub.add_parser("report")
    r.add_argument("path")
    r.add_argument("--models", required=True)
    r.add_argument("--dump", required=True)
    r.add_argument(
        "--corpora", default="testa,kore50,reuters128", help="the first is the reference"
    )
    r.add_argument("--top", type=int, default=12)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    os.chdir(os.environ.get("LINCE_DATA_ROOT", ROOT))
    if args.cmd == "features":
        with hold(args.lock):
            features(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
