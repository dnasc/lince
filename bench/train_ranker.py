"""Train a CatBoost candidate ranker on AIDA train, early-stopped on AIDA testa.

    uv run python bench/train_ranker.py data/kb/wd5m.duckdb --wikidata --prior-k 30 \
        --max-out-degree 200 --out data/kb/ranker.cbm

Rows are (mention, candidate) pairs from the same candidate generation used at
serving time; label = candidate is the gold entity. Mentions whose gold is not
among the candidates still contribute negatives. Report testb with
``bench/evaluate.py ... --algorithm ranker --prior-k 30 --max-out-degree 200 --model data/kb/ranker.cbm``
(serve with the same candidate and BFS settings the model was trained with).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import pickle
import random
import subprocess
import time
from pathlib import Path

import numpy as np
from catboost import CatBoost, Pool

from agdistis_ng.adapters import WIKIDATA
from agdistis_ng.aida import read_aida
from agdistis_ng.disambiguate import Disambiguator, Settings, model_card_path
from agdistis_ng.graphfeat import GROUPS
from agdistis_ng.kb import ALT, LABEL, Config, KnowledgeBase


def drop_tags(docs, rate: float, seed: int = 0):
    """Hide NER tags on a fraction of documents so the model also works without a tagger."""
    rng = random.Random(seed)
    for d in docs:
        if rng.random() < rate:
            d.mentions = [dataclasses.replace(m, tag=None) for m in d.mentions]
    return docs


def build(dis: Disambiguator, kb: KnowledgeBase, split: str, tag_dropout: float = 0.0, stage: str = "full",
          cache: bool = True):
    """(X, y, groups, keys, segs): segs lists (first row, last row, pairs) per document with candidates."""
    key = hashlib.sha1(json.dumps([dataclasses.asdict(dis.s), split, tag_dropout, stage,
                                   Path(__file__).parent.parent.joinpath("src/agdistis_ng/disambiguate.py")
                                   .stat().st_mtime], sort_keys=True, default=str).encode()).hexdigest()[:16]
    cache_file = Path(".tmp/featcache") / f"{split}_{key}.pkl"
    if cache and cache_file.exists():
        print(f"{split}: features from {cache_file}", flush=True)
        return pickle.loads(cache_file.read_bytes())
    xs, ys, groups, keys, segs = [], [], [], [], []
    t = time.time()
    docs = drop_tags(read_aida(split), tag_dropout)
    for di, d in enumerate(docs):
        if stage == "cheap":
            per_mention, _, priors = dis.candidates_only(d)
            pairs, x = dis.cheap_features(d, per_mention, priors)
        else:
            pairs, x = dis.features(d)
        if not pairs:
            continue
        uris = kb.uris(e for _, e in pairs)
        segs.append((len(xs), len(xs) + len(pairs), pairs))
        for (mi, e), row in zip(pairs, x):
            gold = d.mentions[mi].gold
            xs.append(row)
            ys.append(int(gold is not None and uris[e] == gold))
            groups.append(f"{d.id}:{mi}")
            keys.append((d.id, mi, gold))
    print(f"{split}: {len(docs)} docs, {len(xs):,} pairs, {sum(ys):,} positives, {time.time() - t:.0f}s",
          flush=True)
    out = (np.asarray(xs), np.asarray(ys), groups, keys, segs)
    if cache:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_bytes(pickle.dumps(out))
    return out


def fit(args, xtr, ytr, gtr, xva, yva, gva, feats):
    """CatBoost on pairs; ranking losses get group ids (rows are contiguous per mention)."""
    params = {"iterations": args.iterations, "depth": 6, "learning_rate": 0.05, "loss_function": args.loss,
              "eval_metric": "AUC", "random_seed": args.seed, "od_type": "Iter", "od_wait": 100, "verbose": 200,
              "thread_count": 8}
    if args.loss != "Logloss":
        params["eval_metric"] = "NDCG:top=1"
    listwise = args.loss != "Logloss"
    model = CatBoost(params)
    model.fit(Pool(xtr, ytr, feature_names=feats, group_id=gtr if listwise else None),
              eval_set=Pool(xva, yva, feature_names=feats, group_id=gva if listwise else None),
              use_best_model=True)
    return model


def oof_scores(args, xtr, ytr, gtr, xva, yva, gva, feats, segs, folds: int) -> np.ndarray:
    """First-pass scores on train from models that never saw the document (document folds)."""
    doc_of = np.zeros(len(ytr), dtype=np.int64)
    for k, (lo, hi, _) in enumerate(segs):
        doc_of[lo:hi] = k
    fold_of = doc_of % folds
    out = np.zeros(len(ytr))
    for f in range(folds):
        tr = fold_of != f
        print(f"oof fold {f + 1}/{folds}", flush=True)
        a = fit(args, xtr[tr], ytr[tr], [g for g, t in zip(gtr, tr) if t], xva, yva, gva, feats)
        out[~tr] = a.predict(xtr[~tr], prediction_type="RawFormulaVal")
    return out


def mention_accuracy(model, x, y, groups) -> tuple[float, int]:
    """Argmax per mention, over mentions that have the gold among their candidates."""
    score = model.predict(x, prediction_type="RawFormulaVal")
    best: dict[str, tuple[float, int]] = {}
    has_pos: set[str] = set()
    for g, s_, y_ in zip(groups, score, y):
        if y_:
            has_pos.add(g)
        if g not in best or s_ > best[g][0]:
            best[g] = (s_, y_)
    ok = sum(best[g][1] for g in has_pos)
    return ok / max(1, len(has_pos)), len(has_pos)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kb")
    ap.add_argument("--wikidata", action="store_true")
    ap.add_argument("--prior-k", type=int, default=30)
    ap.add_argument("--partial-names-k", type=int, default=0)
    ap.add_argument("--dense", default=None, help="dense index dir (scripts/build_dense.py)")
    ap.add_argument("--dense-k", type=int, default=0)
    ap.add_argument("--dense-pool", type=int, default=50_000)
    ap.add_argument("--kge", default=None, help="graph embedding dir (scripts/build_fastrp.py)")
    ap.add_argument("--max-out-degree", type=int, default=200)
    ap.add_argument("--out", default="data/kb/ranker.cbm")
    ap.add_argument("--iterations", type=int, default=1500)
    ap.add_argument("--tag-dropout", type=float, default=0.3)
    ap.add_argument("--stage", choices=["full", "cheap"], default="full",
                    help="cheap: stage-1 pruning model over CHEAP_FEATURES (no graph step)")
    ap.add_argument("--prune-model", default=None)
    ap.add_argument("--prune-k", type=int, default=10)
    ap.add_argument("--graph-mode", choices=["bfs", "fast"], default="bfs")
    ap.add_argument("--coref", action="store_true", help="in-document coreference candidates + features")
    ap.add_argument("--coref-k", type=int, default=5)
    ap.add_argument("--team", default=None, help="team flags dir (scripts/build_team_flags.py)")
    ap.add_argument("--gnn", default=None, help="relational-SIGN embedding dir (scripts/train_gnn.py)")
    ap.add_argument("--types", default=None, help="entity type dir (scripts/build_types.py + train_typer.py)")
    ap.add_argument("--doc-context", action="store_true", help="whole-document description similarity")
    ap.add_argument("--loss", choices=["Logloss", "YetiRank", "PairLogit", "QuerySoftMax"], default="Logloss",
                    help="ranking losses group the pairs by mention")
    ap.add_argument("--second-from", default=None,
                    help="train the SECOND-pass model on top of this first-pass model (same flags as it)")
    ap.add_argument("--folds", type=int, default=5, help="out-of-fold first-pass predictions for --second-from")
    ap.add_argument("--graph-extra", default="", help="extra graph feature groups: pr,mw,ppr (graphfeat.py)")
    ap.add_argument("--all-groups", action="store_true", help="compute/cache every graph group, then select columns")
    ap.add_argument("--drop-features", default="", help="ablation: comma-separated feature names to leave out")
    ap.add_argument("--seed", type=int, default=0, help="CatBoost seed (noise estimates)")
    ap.add_argument("--seeds", default="", help="comma-separated seeds: train one model per seed on the same "
                    "features, written to OUT with _s<seed> before the extension")
    ap.add_argument("--use", default=None,
                    help="with --all-groups: subset of {gnn,types,doc} actually used (the others are in the "
                    "cached feature pool but their columns are dropped), so configs share one feature build")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    kb = KnowledgeBase(args.kb, WIKIDATA if args.wikidata else Config(), read_only=True)
    kb.load_index()
    sliced = bool(args.graph_extra or args.drop_features or args.all_groups)
    dis = Disambiguator(kb, Settings(
        algorithm="hits", prior_k=args.prior_k, partial_names_k=args.partial_names_k,
        max_out_degree=args.max_out_degree, dense_path=args.dense, dense_k=args.dense_k, dense_pool=args.dense_pool, kge_path=args.kge,
        prune_model_path=args.prune_model, prune_k=args.prune_k, graph_mode=args.graph_mode,
        coref=args.coref, coref_k=args.coref_k, team_path=args.team, type_path=args.types, doc_context=args.doc_context, gnn_path=args.gnn,
        fuzzy_kind=LABEL if args.wikidata else ALT, common_entities=args.wikidata,
        graph_extra=tuple(GROUPS) if sliced else ()))  # features are cached with every group
    split = lambda v: tuple(x for x in v.split(",") if x)
    wanted = dataclasses.replace(dis.s, graph_extra=split(args.graph_extra), drop_features=split(args.drop_features))
    if args.use is not None:
        use = set(split(args.use))
        wanted = dataclasses.replace(
            wanted, gnn_path=wanted.gnn_path if "gnn" in use else None,
            type_path=wanted.type_path if "types" in use else None,
            doc_context=wanted.doc_context and "doc" in use)
    cache = not args.no_cache
    xtr, ytr, gtr, _, str_ = build(dis, kb, "train", args.tag_dropout, args.stage, cache)
    xva, yva, gva, _, sva = build(dis, kb, "testa", args.tag_dropout, args.stage, cache)
    if args.stage == "cheap":
        feats = list(Disambiguator.CHEAP_FEATURES)
    else:
        feats = list(dis.feature_names())
        if sliced:  # keep the requested columns of the cached all-groups matrix, in serving order
            assert not args.second_from, "--second-from with --graph-extra/--drop-features is not supported"
            names = Disambiguator(kb, wanted).feature_names()
            cols = [feats.index(f) for f in names]
            xtr, xva, feats = xtr[:, cols], xva[:, cols], list(names)
            dis = Disambiguator(kb, wanted)
    first_sha = None
    if args.second_from:
        import catboost
        first = catboost.CatBoost()
        first.load_model(args.second_from)
        first_sha = hashlib.sha256(Path(args.second_from).read_bytes()).hexdigest()
        s1_tr = oof_scores(args, xtr, ytr, gtr, xva, yva, gva, feats, str_, args.folds)
        s1_va = first.predict(xva, prediction_type="RawFormulaVal")
        g = kb.graph
        dis._tl.graph = g

        def stack(x, s1, segs):
            extra = np.zeros((len(x), len(Disambiguator.SECOND_FEATURES)))
            for lo, hi, pairs in segs:
                n_m = 1 + max(mi for mi, _ in pairs)
                extra[lo:hi] = dis.second_columns(pairs, n_m, s1[lo:hi], g)
            return np.column_stack([x, extra])

        xtr, xva = stack(xtr, s1_tr, str_), stack(xva, s1_va, sva)
        feats = list(dis.feature_names("second"))
    base_out = args.out
    seeds = [int(x) for x in args.seeds.split(',') if x] or [None]
    for sd in seeds:
        if sd is not None:
            args.seed = sd
            args.out = str(Path(base_out).with_name(Path(base_out).stem + f'_s{sd}' + Path(base_out).suffix))
        model = fit(args, xtr, ytr, gtr, xva, yva, gva, feats)
        model.save_model(args.out)
        acc_va, n_va = mention_accuracy(model, xva, yva, gva)
        imp = sorted(zip(feats, model.get_feature_importance(type="PredictionValuesChange")), key=lambda t: -t[1])
        out = {"model": args.out, "best_iteration": model.get_best_iteration(),
               "testa_accuracy_given_gold_in_candidates": round(acc_va, 4), "testa_mentions": n_va,
               "feature_importance": [(k, round(v, 1)) for k, v in imp]}
        git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "bench"],
                                    check=False, capture_output=True, text=True).stdout.strip())
        card = {
            "features": feats,
            "stage": args.stage,
            "prune_model_sha256": hashlib.sha256(Path(args.prune_model).read_bytes()).hexdigest()
            if args.prune_model else None,
            "settings": dataclasses.asdict(dis.s),
            "kb": {"path": args.kb, "fingerprint": kb.fingerprint()},
            "dense_model": json.loads(Path(args.dense, "card.json").read_text())["model"] if args.dense else None,
            "kge": json.loads(Path(args.kge, "card.json").read_text()) if args.kge else None,
            "team": json.loads(Path(args.team, "card.json").read_text()) if dis.s.team_path else None,
            "gnn": {k: v for k, v in json.loads(Path(args.gnn, "card.json").read_text()).items() if k != "train_args"}
            if dis.s.gnn_path else None,
            "types": {"index": json.loads(Path(args.types, "card.json").read_text()),
                      "typer": json.loads(Path(args.types, "typer", "card.json").read_text())} if dis.s.type_path else None,
            "loss": args.loss,
            "first_model_sha256": first_sha,
            "oof_folds": args.folds if args.second_from else None,
            "train": {"data": "AIDA-CoNLL train", "early_stopping": "AIDA-CoNLL testa",
                      "pairs": len(ytr), "iterations": args.iterations,
                      "tag_dropout": args.tag_dropout, "seed": args.seed},
            "code": {"git": git, "dirty": dirty},
            "sha256": hashlib.sha256(Path(args.out).read_bytes()).hexdigest(),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            **out,
        }
        with open(model_card_path(args.out), "w") as f:
            json.dump(card, f, indent=1)
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
