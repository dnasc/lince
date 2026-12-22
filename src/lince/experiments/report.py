"""The results of an experiment: the summary JSON and the Markdown table."""

from __future__ import annotations

import json
import statistics
import subprocess

from lince.corpus.aida import SPLIT_FILES
from lince.experiments.spec import Experiment, Variant

OOD = ("kore50", "reuters128")
AIDA_PRIOR_NOTE = (
    "AIDA numbers here use the KB's prior `pem`; on the shared Wikidata5M KB that is ReFinED's, "
    'whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of '
    "testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15]"
    "(../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown))."
    " Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an"
    " AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../docs/decisions.md#2026-12-17-refineds-prior-is-"
    "worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one))."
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


def _ms(xs: list[float]) -> tuple[float, float]:
    return 100 * statistics.fmean(xs), (100 * statistics.stdev(xs) if len(xs) > 1 else 0.0)


def _mean_sd(xs: list[float]) -> dict:
    return dict(zip(("mean", "sd"), _ms(xs), strict=True))


def _ood(report: list[str]) -> bool:
    return all(o in report for o in OOD)


def _accuracy(runs: list[dict], corpora: list[str], report: list[str]) -> dict:
    acc = {c: _mean_sd([r["acc"][c]["acc"] for r in runs]) for c in corpora}
    if _ood(report):
        pooled = [
            sum(r["acc"][o]["correct"] for o in OOD) / sum(r["acc"][o]["n"] for o in OOD)
            for r in runs
        ]
        acc["ood_pooled"] = _mean_sd(pooled)
    return acc


def _second_stage(v: Variant, runs: list[dict], corpora: list[str]) -> dict:
    lat = [r["latency"] for r in runs]
    return {
        "second": list(v.second),
        "first_stage_acc": {c: _mean_sd([r["acc_first"][c]["acc"] for r in runs]) for c in corpora},
        "latency": {
            "split": lat[0]["split"],
            "docs": lat[0]["docs"],
            **{
                k: round(statistics.fmean(x[k] for x in lat), 3)
                for k in ("first_p50_ms", "second_p50_ms", "second_p90_ms")
            },
        },
    }


def _variant_row(v: Variant, runs: list[dict], base_cols: set, corpora, report) -> dict:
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
        row["acc"] = _accuracy(runs, corpora, report)
        # the candidates the ranker scores (after any stage-1 cut); the same for every seed
        row["recall"] = {
            c: 100 * runs[0]["acc"][c]["recall"] for c in corpora if "recall" in runs[0]["acc"][c]
        }
        row["best_iteration_mean"] = round(statistics.fmean(r["best_iteration"] for r in runs), 1)
        if v.second:
            row.update(_second_stage(v, runs, corpora))
    return row


def summarise(exp: Experiment, results: dict, report: list[str], seeds) -> dict:
    corpora = [exp.splits.select, *report]
    base_cols = set(exp.variants[0].columns)
    out_vars = []
    base_mean: dict[str, float] = {}
    for v in exp.variants:
        row = _variant_row(v, results[v.name], base_cols, corpora, report)
        if v.name == "base":
            base_mean = {c: a["mean"] for c, a in row["acc"].items()}
        for c, a in row["acc"].items():
            a["delta"] = a["mean"] - base_mean.get(c, a["mean"])
        out_vars.append(row)
    return {
        "experiment": exp.name,
        "description": exp.description,
        "corpora": corpora,
        "ood": [*OOD] if _ood(report) else None,
        "catboost": exp.catboost.model_dump(),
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
    lines = [f"# Experiment {exp.name}", ""]
    if res.get("description"):
        lines += [str(res["description"]).strip(), ""]
    lines += _md_header(exp, res)
    lines += _md_table(res)
    lines += _md_recall(res)
    if _scores_aida_with_pem(res):
        lines += ["", AIDA_PRIOR_NOTE]
    second = [v for v in res["variants"] if v.get("second")]
    if second:
        lines += _md_second(second, res["corpora"])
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


def _scores_aida_with_pem(res: dict) -> bool:
    m = res["meta"]
    return bool(m.get("kb", {}).get("pem")) and any(
        c in SPLIT_FILES for c in [m["splits"]["select"], *res["corpora"]]
    )


def _md_header(exp: Experiment, res: dict) -> list[str]:
    m = res["meta"]
    sp = m["splits"]
    report = (
        ", ".join(f"`{r}`" for r in sp["report"]) if sp["report"] else "skipped (--select-only)"
    )
    return [
        (
            f"commit `{m['commit']}`{' (dirty)' if m['dirty'] else ''} | config `{exp.config_hash}` | "
            f"{m['created']} | seeds {m['seeds']} | {m['seconds']:.0f}s | feature cache {m['cache']}"
        ),
        "",
        f"Train: `{sp['train']}` (tag dropout {res['tag_dropout']}). **Select**: `{sp['select']}` (early stopping and "
        "model choice; scored here with the tags as given). **Report**: "
        + report
        + " (scored once after the configuration is fixed, never used to choose).",
        (
            f"CatBoost {json.dumps(res['catboost'])}. Cells: in-KB accuracy in points, mean ± sample sd over "
            f"{len(m['seeds'])} seeds, (Δ vs base)."
        ),
        "",
    ]


def _md_table(res: dict) -> list[str]:
    select = res["meta"]["splits"]["select"]
    cols = list(res["corpora"]) + (["ood_pooled"] if res["ood"] else [])

    def head(c):
        tag = "select" if c == select else "report"
        return f"{c} ({tag})" if c != "ood_pooled" else "OOD pooled (report)"

    def cell(v, c):
        a = v["acc"].get(c)
        if a is None:
            return "-"
        delta = "" if v["name"] == "base" else f" ({a['delta']:+.2f})"
        return f"{a['mean']:.2f} ± {a['sd']:.2f}{delta}"

    lines = [
        "| variant | #feat | " + " | ".join(head(c) for c in cols) + " |",
        "|---|---|" + "---|" * len(cols),
    ]
    for v in res["variants"]:
        cells = ["= base (no-op)"] * len(cols) if v["noop"] else [cell(v, c) for c in cols]
        lines.append(f"| {v['name']} | {v['n_features']} | " + " | ".join(cells) + " |")
    return lines


def _md_recall(res: dict) -> list[str]:
    rows = [v for v in res["variants"] if v.get("recall")]
    if not rows:
        return []
    cols = list(res["corpora"])
    lines = [
        "",
        "Candidate recall (in-KB mentions whose gold is among the candidates the ranker scores, "
        "after the stage-1 cut when there is one), in points:",
        "",
        "| variant | " + " | ".join(cols) + " |",
        "|---|" + "---|" * len(cols),
    ]
    for v in rows:
        lines.append(
            f"| {v['name']} | "
            + " | ".join(f"{v['recall'][c]:.2f}" if c in v["recall"] else "-" for c in cols)
            + " |"
        )
    return lines


def _md_second(second: list[dict], corpora: list[str]) -> list[str]:
    lines = ["", "Second-stage variants (trained on out-of-fold first-stage scores):", ""]
    lines += [
        "| variant | second columns | "
        + " | ".join(f"first stage {c}" for c in corpora)
        + " | p50 ms/doc first | p50 ms/doc added | p90 ms/doc added |",
        "|---|---|" + "---|" * (len(corpora) + 3),
    ]
    for v in second:
        lat = v["latency"]
        lines.append(
            f"| {v['name']} | {', '.join(v['second'])} | "
            + " | ".join(
                f"{v['first_stage_acc'][c]['mean']:.2f} ± {v['first_stage_acc'][c]['sd']:.2f}"
                for c in corpora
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
    return lines
