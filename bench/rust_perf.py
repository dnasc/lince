"""Rust engine performance + parity harness (one KB load per run).

    PYTHONPATH=src:.lince-cache/pylib python bench/rust_perf.py --tag step3 --ref .lince-cache/ref.pkl [--save-ref]
        [--threads 1,4,8] [--repeats 3] [--profile] [--batch] [--stream] [--no-parity]
        [--model data/kb/ranker_combo_D_s0.cbm --prune-k 10] [--skip-ab]

* parity: ``annotate_debug`` on AIDA testb vs a reference pickle written with --save-ref by the baseline build
  (identical pairs/kept/best, max |dx1|, |dx2|, |dscore|).
* speed: docs/s (min of repeats) per thread count with ThreadPoolExecutor over ``annotate``; with --batch also
  ``annotate_batch``; with --stream testa+testb+train docs twice in a row (cache hit rates).
* --profile: per-stage CPU time (summed over threads) from ``lince_core.profile_take``.
* --skip-ab: the groups the card does not list skipped vs computed (``set_opts(skip_groups=...)``) in one
  engine: identical traces, then interleaved cold and warm passes and the stage profile of each.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from kb_lock import hold, lock_path
from lince.corpus.aida import read_aida
from lince.engines.rust import annotate_args, make_engine
from lince.kb.adapters import WIKIDATA
from lince.kb.store import KnowledgeBase


def build(kb, model="data/kb/ranker_team_yeti.cbm", prune_k=10, **extra):
    return make_engine(
        kb,
        dense_path="data/kb/dense/potion-base-8M",
        model_dir="data/raw/models/potion-base-8M",
        kge_path="data/kb/kge/fastrp64",
        model_path=model,
        prune_model_path="data/kb/prune_potion.cbm",
        prior_k=30,
        dense_k=10,
        dense_pool=5000,
        dense_pop=0.05,
        dense_gate=0.9,
        context_chars=150,
        prune_k=prune_k,
        max_out_degree=200,
        **extra,
    )


def trace(eng, work):
    out = []
    for text, ments in work:
        d = eng.annotate_debug(text, ments)
        out.append({k: (np.asarray(v) if k in ("x1", "x2", "scores") else v) for k, v in d.items()})
    return out


def compare(a, b, cols=None):
    """Identical structure and best, max |diff| of x1 / x2 / scores, and per x2 column when named."""
    same = True
    mx = {"x1": 0.0, "x2": 0.0, "scores": 0.0}
    per = np.zeros(len(cols)) if cols else None
    for da, db in zip(a, b):
        for k in ("pairs1", "kept", "pairs2", "best"):
            if k == "best":
                same &= [e for e, _ in da[k]] == [e for e, _ in db[k]]
            else:
                same &= da[k] == db[k]
        for k in list(mx):
            if da[k].shape == db[k].shape and da[k].size:
                mx[k] = max(mx[k], float(np.abs(da[k] - db[k]).max()))
            elif da[k].shape != db[k].shape:
                same = False
        x2a, x2b = da["x2"], db["x2"]
        if per is not None and x2a.shape == x2b.shape and x2a.size and x2a.shape[1] == len(per):
            per = np.maximum(per, np.abs(x2a - x2b).max(0))
    if per is not None:
        mx["x2_cols"] = {c: float(f"{v:.3g}") for c, v in zip(cols, per, strict=True) if v > 0}
    return same, mx


def times(fn, repeats, before=None):
    out = []
    for _ in range(repeats):
        if before is not None:
            before()
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return out


def timeit(fn, repeats):
    return min(times(fn, repeats))


def spread(xs, scale=1.0):
    """min / median / max of ``xs`` times ``scale``."""
    a = np.asarray(xs) * scale
    return {
        "min": round(float(a.min()), 3),
        "median": round(float(np.median(a)), 3),
        "max": round(float(a.max()), 3),
    }


def prefix_check(core, eng, res):
    out = {}
    for sp in ("testb", "testa", "train"):
        docs = read_aida(sp)
        mx, n, nd = 0.0, 0, 0
        core.counters(True)
        for d in docs:
            ments = [(m.start, m.end) for m in d.mentions]
            if not ments:
                continue
            core.set_opts(prefix_encode=False)
            q0 = eng.candidates(d.text, ments)[4]
            core.set_opts(prefix_encode=True)
            q1 = eng.candidates(d.text, ments)[4]
            diff = np.abs(q0 - q1).max(1)
            mx = max(mx, float(diff.max()))
            n += len(ments)
            nd += int((diff > 1e-6).sum())
        c = core.counters(True)
        out[sp] = {
            "docs": len(docs),
            "windows": n,
            "max_abs_diff": mx,
            "windows_over_1e-6": nd,
            "prefix_windows": c["prefix_windows"],
            "fallback_windows": c["prefix_fallback"],
        }
        print("prefix check", sp, json.dumps(out[sp]), flush=True)
    res["prefix_check"] = out


def batch_check(core, eng, work, args, res):
    out = []
    ref = [eng.annotate(*w) for w in work]
    for nt in [int(x) for x in args.threads.split(",")]:

        def pool():
            with ThreadPoolExecutor(nt) as ex:
                return list(ex.map(lambda w: eng.annotate(*w), work))

        r = {"threads": nt}
        for cache in (False, True):
            core.set_opts(cache=cache)
            eng.clear_cache()
            if cache:
                pool()  # warm
            r[f"pool_{'warm' if cache else 'nocache'}_docs_s"] = round(
                len(work) / timeit(pool, args.repeats), 1
            )
            r[f"batch_{'warm' if cache else 'nocache'}_docs_s"] = round(
                len(work) / timeit(lambda: eng.annotate_batch(work, nt), args.repeats), 1
            )
        assert eng.annotate_batch(work, nt) == ref
        r["batch_equals_annotate"] = True
        out.append(r)
        print("batch", json.dumps(r), flush=True)
    core.set_opts(cache=True)
    res["batch"] = out


def parity(eng, work, args, res):
    tr = trace(eng, work)
    if args.save_ref:
        with open(args.ref, "wb") as f:
            pickle.dump(tr, f)
        print("reference saved", flush=True)
    else:
        with open(args.ref, "rb") as f:
            ref = pickle.load(f)
        card = json.loads(Path(args.model + ".json").read_text())
        same, mx = compare(tr, ref, card.get("features"))
        res["parity"] = {"identical_structure_and_best": same, **mx}
        print("parity:", res["parity"], flush=True)
    del tr


def groups(core, eng, work, args):
    """Wall seconds over testb and stage seconds (CPU time summed over threads), cold cache, as
    min / median / max over --repeats passes per thread count."""
    out = []
    for nt in [int(x) for x in args.threads.split(",")]:
        walls, stages = [], []
        for _ in range(args.repeats):
            eng.clear_cache()
            core.profile_enable(True)
            core.profile_take()
            t = time.perf_counter()
            with ThreadPoolExecutor(nt) as ex:
                list(ex.map(lambda w: eng.annotate(*w), work))
            walls.append(time.perf_counter() - t)
            core.profile_enable(False)
            stages.append(core.profile_take())
        row = {"threads": nt, "load": [round(x, 1) for x in os.getloadavg()]}
        row["wall_s"] = spread(walls)
        row["stage_s"] = {k: spread([s[k] for s in stages]) for k in stages[0]}
        out.append(row)
        print("groups", json.dumps(row), flush=True)
    return out


STEPS = [  # name, switches (cumulative)
    (
        "legacy",
        {
            "prefix_encode": False,
            "block_gbdt": False,
            "prune_skip": False,
            "prune_early_exit": False,
            "cache": False,
        },
    ),
    ("+block_gbdt", {"block_gbdt": True}),
    ("+prune_skip", {"prune_skip": True}),
    ("+prune_early_exit", {"prune_early_exit": True}),
    ("+prefix_encode", {"prefix_encode": True}),
    ("+cache", {"cache": True}),
]


def ab(core, eng, work, args, res):
    ref = None
    if args.ref and not args.save_ref:
        with open(args.ref, "rb") as f:
            ref = pickle.load(f)
    res["ab"] = []
    threads = [int(x) for x in args.threads.split(",")]
    for name, sw in STEPS:
        core.set_opts(**sw)
        row = {"step": name, "load": [round(x, 1) for x in os.getloadavg()]}
        if ref is not None:
            eng.clear_cache()
            core.counters(True)
            same, mx = compare(trace(eng, work), ref)
            row["parity"] = {"same": same, **{k: float(f"{v:.3g}") for k, v in mx.items()}}
            row["counters"] = core.counters(True)
        for nt in threads:

            def run_pool():
                with ThreadPoolExecutor(nt) as ex:
                    list(ex.map(lambda w: eng.annotate(*w), work))

            best_cold = float("inf")
            for _ in range(args.repeats):
                eng.clear_cache()
                t = time.perf_counter()
                run_pool()
                best_cold = min(best_cold, time.perf_counter() - t)
            row[f"cold_{nt}t_docs_s"] = round(len(work) / best_cold, 1)
            if name == "+cache":
                eng.clear_cache()
                run_pool()  # fill
                best = timeit(run_pool, args.repeats)
                row[f"warm_{nt}t_docs_s"] = round(len(work) / best, 1)
        if args.profile:
            for mode in ("cold", "warm"):
                if mode == "cold":
                    eng.clear_cache()
                else:
                    pass
                core.profile_enable(True)
                core.profile_take()
                for w in work:
                    eng.annotate(*w)
                core.profile_enable(False)
                p = core.profile_take()
                row[f"profile_{mode}_ms_doc"] = {
                    k: round(v * 1e3 / len(work), 3) for k, v in p.items()
                }
        res["ab"].append(row)
        print(json.dumps(row), flush=True)


def skip_ab(core, eng, work, args, res):
    def run(nt):
        with ThreadPoolExecutor(nt) as ex:
            list(ex.map(lambda w: eng.annotate(*w), work))

    core.set_opts(skip_groups=False)
    eng.clear_cache()
    ref = trace(eng, work)
    core.set_opts(skip_groups=True)
    eng.clear_cache()
    same, mx = compare(trace(eng, work), ref)
    res["skip_parity"] = {"same": same, **mx}
    print("skip parity", json.dumps(res["skip_parity"]), flush=True)
    if args.parity_only:
        return
    res["skip_ab"] = []
    for nt in [int(x) for x in args.threads.split(",")]:
        for cache in ("cold", "warm"):
            walls: dict[bool, list[float]] = {False: [], True: []}
            for r in range(args.repeats):
                for skip in (False, True) if r % 2 == 0 else (True, False):
                    core.set_opts(skip_groups=skip)
                    eng.clear_cache()
                    if cache == "warm":
                        run(nt)
                    t = time.perf_counter()
                    run(nt)
                    walls[skip].append(time.perf_counter() - t)
            med = {k: float(np.median(v)) for k, v in walls.items()}
            row = {"threads": nt, "cache": cache, "load": [round(x, 1) for x in os.getloadavg()]}
            row["computed_docs_s"] = spread([len(work) / w for w in walls[False]])
            row["skipped_docs_s"] = spread([len(work) / w for w in walls[True]])
            row["speedup_median"] = round(med[False] / med[True], 3)
            res["skip_ab"].append(row)
            print("skip ab", json.dumps(row), flush=True)
    res["skip_profile_cold_1thread_ms_doc"] = {}
    for skip in (False, True):
        core.set_opts(skip_groups=skip)
        eng.clear_cache()
        core.profile_enable(True)
        core.profile_take()
        run(1)
        core.profile_enable(False)
        p = core.profile_take()
        res["skip_profile_cold_1thread_ms_doc"]["skipped" if skip else "computed"] = {
            k: round(v * 1e3 / len(work), 3) for k, v in p.items() if v
        }
    print("skip profile", json.dumps(res["skip_profile_cold_1thread_ms_doc"]), flush=True)
    core.set_opts(skip_groups=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", type=Path, default=lock_path(), help="KB lock, held for the run")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--save-ref", action="store_true")
    ap.add_argument("--no-parity", action="store_true")
    ap.add_argument("--threads", default="1,4,8")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument(
        "--ab", action="store_true", help="cumulative A/B of the runtime switches in one process"
    )
    ap.add_argument(
        "--prefix-check",
        action="store_true",
        help="prefix-sum vs exact context vectors on all AIDA splits",
    )
    ap.add_argument(
        "--batch-check", action="store_true", help="annotate_batch vs ThreadPoolExecutor scaling"
    )
    ap.add_argument(
        "--model",
        default="data/kb/ranker_team_yeti.cbm",
        help="ranker; its card selects the optional groups (config D: ranker_combo_D_s0.cbm)",
    )
    ap.add_argument(
        "--groups",
        action="store_true",
        help="per thread count: --repeats cold-cache passes, wall and stage seconds (min/median/max)",
    )
    ap.add_argument(
        "--skip-ab",
        action="store_true",
        help="groups the card does not list: skipped vs computed, parity and speed",
    )
    ap.add_argument(
        "--parity-only", action="store_true", help="with --skip-ab: the trace comparison only"
    )
    ap.add_argument("--json", default=None)
    ap.add_argument("--prune-k", type=int, default=10)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    with hold(args.lock):
        measure(args)


def measure(args) -> None:
    import lince_core as core

    print("core:", core.__file__, "load:", [round(x, 1) for x in os.getloadavg()], flush=True)
    kb = KnowledgeBase("data/kb/wd5m.duckdb", WIKIDATA, read_only=True)
    kb.load_index()
    eng = build(kb, args.model, args.prune_k)
    if args.no_cache and hasattr(eng, "set_cache"):
        eng.set_cache(False)
    docs = read_aida("testb")
    work = [annotate_args(d) for d in docs]
    res: dict = {"tag": args.tag, "core": core.__file__, "model": args.model}
    res["host"] = {"cpus": os.cpu_count(), "platform": platform.platform()}
    res["commit"] = subprocess.run(
        ["git", "rev-parse", "HEAD"],  # noqa: S607
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    res["kb_fingerprint"] = kb.fingerprint()
    if not args.no_parity and args.ref:
        parity(eng, work, args, res)
    if hasattr(eng, "clear_cache"):
        eng.clear_cache()
    for w in work:  # warm-up (page in the mapped indexes)
        eng.annotate(*w)
    if args.prefix_check:
        prefix_check(core, eng, res)
    if args.batch_check:
        batch_check(core, eng, work, args, res)
    mode = skip_ab if args.skip_ab else ab if args.ab else None
    if mode is not None:
        mode(core, eng, work, args, res)
        res["load_after"] = [round(x, 1) for x in os.getloadavg()]
        if args.json:
            with open(args.json, "w") as f:
                json.dump(res, f, indent=1)
        return
    res["levels"] = []
    prof = hasattr(core, "profile_enable")
    for nt in [int(x) for x in args.threads.split(",")]:
        row = {"threads": nt, "load": [round(x, 1) for x in os.getloadavg()]}

        def run_pool():
            with ThreadPoolExecutor(nt) as ex:
                list(ex.map(lambda w: eng.annotate(*w), work))

        if hasattr(eng, "clear_cache"):
            eng.clear_cache()
        t = timeit(run_pool, args.repeats)  # repeats run with a warm cache when the cache is on
        row["pool_docs_s"] = round(len(work) / t, 1)
        if hasattr(eng, "clear_cache"):
            eng.clear_cache()
            t1 = timeit(run_pool, 1)
            row["pool_cold_docs_s"] = round(len(work) / t1, 1)
        if args.batch and hasattr(eng, "annotate_batch"):
            if hasattr(eng, "clear_cache"):
                eng.clear_cache()
            row["batch_cold_docs_s"] = round(
                len(work) / timeit(lambda: eng.annotate_batch(work, nt), 1), 1
            )
            row["batch_docs_s"] = round(
                len(work) / timeit(lambda: eng.annotate_batch(work, nt), args.repeats), 1
            )
        res["levels"].append(row)
        print(json.dumps(row), flush=True)
    if args.groups and prof:
        res["groups"] = groups(core, eng, work, args)
    if args.profile and prof:
        for nt in (1,):
            if hasattr(eng, "clear_cache"):
                eng.clear_cache()
            core.profile_enable(True)
            core.profile_take()
            t = time.perf_counter()
            with ThreadPoolExecutor(nt) as ex:
                list(ex.map(lambda w: eng.annotate(*w), work))
            wall = time.perf_counter() - t
            core.profile_enable(False)
            p = core.profile_take()
            tot = sum(p.values())
            res["profile_cold_1thread"] = {
                "wall_s": round(wall, 3),
                "stages_ms_per_doc": {k: round(v * 1e3 / len(work), 3) for k, v in p.items()},
            }
            print(
                "profile (cold cache, 1 thread), ms/doc:",
                json.dumps(res["profile_cold_1thread"]),
                "sum",
                round(tot / len(work) * 1e3, 2),
                flush=True,
            )
            # warm cache
            core.profile_enable(True)
            core.profile_take()
            t = time.perf_counter()
            with ThreadPoolExecutor(nt) as ex:
                list(ex.map(lambda w: eng.annotate(*w), work))
            wall = time.perf_counter() - t
            core.profile_enable(False)
            p = core.profile_take()
            res["profile_warm_1thread"] = {
                "wall_s": round(wall, 3),
                "stages_ms_per_doc": {k: round(v * 1e3 / len(work), 3) for k, v in p.items()},
            }
            print(
                "profile (warm cache, 1 thread), ms/doc:",
                json.dumps(res["profile_warm_1thread"]),
                flush=True,
            )
    if args.stream and hasattr(eng, "cache_stats"):
        sdocs = [annotate_args(d) for sp in ("validation", "test", "train") for d in read_aida(sp)]
        eng.clear_cache()
        eng.cache_stats(True)
        out = {}
        for rnd in (1, 2):
            t = time.perf_counter()
            with ThreadPoolExecutor(4) as ex:
                list(ex.map(lambda w: eng.annotate(*w), sdocs))
            dt = time.perf_counter() - t
            out[f"round{rnd}"] = {
                "docs": len(sdocs),
                "docs_s": round(len(sdocs) / dt, 1),
                "cache": eng.cache_stats(True),
            }
            print("stream", rnd, json.dumps(out[f"round{rnd}"]), flush=True)
        res["stream"] = out
    res["load_after"] = [round(x, 1) for x in os.getloadavg()]
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
