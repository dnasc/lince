"""Retrain config D under fixed and adaptive pruning at equal candidate budgets."""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path

from combo_eval import CORPORA, load, settings_of

from kb_lock import lock_path
from lince.features.cache import FeatureStore
from lince.kb.adapters import WIKIDATA
from lince.kb.store import KnowledgeBase
from lince.project.training import fit_catboost
from lince.ranking.disambiguate import Disambiguator

FIT = {
    "iterations": 1000,
    "od_wait": 70,
    "loss": "YetiRank",
    "depth": 6,
    "learning_rate": 0.05,
    "threads": 4,
}
SEEDS = (0, 1, 2)


def train(store, settings, original_card, model_root: Path, label: str) -> list[str]:
    tr = store.table(settings, "train", tag_dropout=0.3)
    va = store.table(settings, "testa", tag_dropout=0.3)
    features = Disambiguator(store.kb, settings).feature_names()
    paths = []
    for seed in SEEDS:
        cb = fit_catboost(
            tr.select(features),
            tr.y,
            tr.groups,
            va.select(features),
            va.y,
            va.groups,
            features,
            seed=seed,
            **FIT,
        )
        path = model_root / f"{label}-{seed}.cbm"
        cb.save_model(str(path))
        card = {
            **{
                k: original_card.get(k) for k in ("prune_model_sha256", "dense_model", "kge", "gnn")
            },
            "features": features,
            "settings": dataclasses.asdict(settings),
            "train": {
                "docs": len({k[0] for k in tr.keys}),
                "pairs": len(tr.y),
                "parameters": FIT,
                "seed": seed,
                "tag_dropout": 0.3,
                "best_iteration": cb.get_best_iteration(),
            },
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        path.with_suffix(".cbm.json").write_text(json.dumps(card, indent=2) + "\n")
        paths.append(str(path))
        print("trained", path.name, card["train"], flush=True)
    return paths


def evaluate(kb, models: dict[str, str], docs, known: set, reps: int) -> dict:
    variants = {k: Disambiguator(kb, settings_of(p)) for k, p in models.items()}
    for dis in variants.values():
        dis.warm()
        for doc in docs[:10]:
            dis.run(doc)
    counts = {name: Counter() for name in variants}
    elapsed = {name: [] for name in variants}
    rng = random.Random(17)
    for rep in range(reps):
        for doc in docs:
            order = list(variants)
            rng.shuffle(order)
            widths = []
            for name in order:
                start = time.perf_counter_ns()
                results, _ = variants[name].run(doc)
                elapsed[name].append((time.perf_counter_ns() - start) / 1e6)
                widths.append(sum(len(r.candidates) for r in results))
                if rep == 0:
                    tallies = counts[name]
                    tallies["pairs"] += widths[-1]
                    for row in results:
                        gold = row.mention.gold
                        if gold in known:
                            tallies["linked"] += 1
                            tallies["retained"] += any(uri == gold for uri, _ in row.candidates)
                            tallies["correct"] += row.uri == gold
            assert widths[0] == widths[1], f"unequal candidate budget in {doc.id}"
    return {
        k: dict(
            counts[k],
            mean_ms=statistics.mean(ts),
            p95_ms=statistics.quantiles(ts, n=20, method="inclusive")[18],
            timing_reps=reps,
        )
        for k, ts in elapsed.items()
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=lock_path())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="data/kb/ranker_combo_D_s0.cbm")
    parser.add_argument("--kb", default="data/kb/wd5m.duckdb")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    settings = settings_of(args.model)
    assert settings.prune_k == 10 and settings.prune_max is None
    original = json.loads(Path(args.model + ".json").read_text())
    policies = {
        "fixed10": settings,
        "adaptive": dataclasses.replace(settings, prune_min=5, prune_max=30),
    }
    out = {
        "settings": {"prune_k": 10, "prune_min": 5, "prune_max": 30},
        "fit": FIT,
        "seeds": SEEDS,
        "train": "train",
        "select": "testa",
        "results": {},
    }
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        kb = KnowledgeBase(args.kb, WIKIDATA, read_only=True)
        try:
            store = FeatureStore(kb)
            paths = {k: train(store, v, original, args.out.parent, k) for k, v in policies.items()}
            for split in ("testa", "testb", "kore50", "reuters128"):
                docs, _, known = load(CORPORA[split], kb)
                out["results"][split] = [
                    {
                        "seed": seed,
                        **evaluate(
                            kb, {k: v[i] for k, v in paths.items()}, docs, known, 3 if i == 0 else 1
                        ),
                    }
                    for i, seed in enumerate(SEEDS)
                ]
                args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
                print(split, out["results"][split], flush=True)
        finally:
            kb.close()


if __name__ == "__main__":
    main()
