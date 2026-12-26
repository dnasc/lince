"""Train a CatBoost candidate ranker on AIDA train, early-stopped on AIDA testa.

    uv run python bench/train_ranker.py data/kb/wd5m.duckdb --wikidata --prior-k 30 \
        --max-out-degree 200 --out data/kb/ranker.cbm

``--settings-card`` starts from another ranker's settings and ``--set`` changes single fields, which
expresses configurations the fixed flags cannot (config D with the pairwise coreference model, #295)::

    uv run python bench/train_ranker.py data/kb/wd5m.duckdb --wikidata \
        --settings-card data/kb/ranker_combo_D_s0.cbm --set coref=true --set coref_links=model \
        --set coref_model_path=data/kb/coref_pair.cbm ... --seeds 0,1 --out data/kb/ranker_x.cbm

Rows are (mention, candidate) pairs from the same candidate generation used at
serving time; label = candidate is the gold entity. Mentions whose gold is not
among the candidates still contribute negatives. Report testb with
``bench/evaluate.py ... --algorithm ranker --prior-k 30 --max-out-degree 200 --model data/kb/ranker.cbm``
(serve with the same candidate and graph settings the model was trained with).

Feature extraction and the cache live in ``lince.features.cache`` (content-hash key, one superset table per
split sliced by column, ``.lince-cache/featcache/``). To compare variants of one configuration (``-graph``, ``+gnn``,
seeds) with a single table, use ``lince experiment experiments/<name>.yaml`` (docs/experiments.md);
``--drop-features`` here accepts feature group names (``-graph``) as well as columns.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from lince.features.cache import FeatureStore, drop_tags  # noqa: F401  (drop_tags kept for old importers)
from lince.graph.signals import GROUPS
from lince.kb.adapters import WIKIDATA
from lince.kb.store import ALT, LABEL, Config, KnowledgeBase
from lince.project.training import fit_catboost, mention_accuracy
from lince.ranking.disambiguate import Disambiguator, Settings, model_card_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.kb_lock import hold, lock_path  # noqa: E402


def build(
    dis: Disambiguator,
    kb: KnowledgeBase,
    split: str,
    tag_dropout: float = 0.0,
    stage: str = "full",
    cache: bool = True,
):
    """(X, y, groups, keys, segs): segs lists (first row, last row, pairs) per document with candidates.

    Thin wrapper over ``lince.features.cache.FeatureStore`` (content-hash cache in .lince-cache/featcache,
    one superset table per split sliced by column)."""
    store = getattr(kb, "_featstore", None)
    if store is None:
        store = kb._featstore = FeatureStore(kb)
    t = store.table(dis.s, split, tag_dropout, stage, cache)
    cols = Disambiguator.CHEAP_FEATURES if stage == "cheap" else dis.feature_names()
    return t.select(cols), t.y, t.groups, t.keys, t.segs


def fit(args, xtr, ytr, gtr, xva, yva, gva, feats):
    """CatBoost on pairs; ranking losses get group ids (rows are contiguous per mention)."""
    return fit_catboost(
        xtr,
        ytr,
        gtr,
        xva,
        yva,
        gva,
        list(feats),
        iterations=args.iterations,
        loss=args.loss,
        depth=args.depth,
        learning_rate=args.learning_rate,
        od_wait=args.od_wait,
        seed=args.seed,
        threads=8,
        verbose=200,
    )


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


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", type=Path, default=lock_path(), help="KB lock, held for the run")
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
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--od-wait", type=int, default=100, help="early-stopping patience")
    ap.add_argument(
        "--settings-card",
        default=None,
        help="start from the settings of this ranker's card (MODEL.cbm or MODEL.cbm.json); "
        "the candidate and artefact flags above are then ignored, use --set",
    )
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one Settings field (repeatable); VALUE is read as JSON "
        '(true, 0.35, null, ["pr"]) and otherwise as a string',
    )
    ap.add_argument("--tag-dropout", type=float, default=0.3)
    ap.add_argument(
        "--stage",
        choices=["full", "cheap"],
        default="full",
        help="cheap: stage-1 pruning model over CHEAP_FEATURES (no graph step)",
    )
    ap.add_argument("--prune-model", default=None)
    ap.add_argument("--prune-k", type=int, default=10)
    ap.add_argument(
        "--coref", action="store_true", help="in-document coreference candidates + features"
    )
    ap.add_argument("--coref-k", type=int, default=5)
    ap.add_argument("--team", default=None, help="team flags dir (scripts/build_team_flags.py)")
    ap.add_argument(
        "--gnn", default=None, help="relational-SIGN embedding dir (scripts/train_gnn.py)"
    )
    ap.add_argument(
        "--types", default=None, help="entity type dir (scripts/build_types.py + train_typer.py)"
    )
    ap.add_argument(
        "--doc-context", action="store_true", help="whole-document description similarity"
    )
    ap.add_argument(
        "--loss",
        choices=["Logloss", "YetiRank", "PairLogit", "QuerySoftMax"],
        default="Logloss",
        help="ranking losses group the pairs by mention",
    )
    ap.add_argument(
        "--second-from",
        default=None,
        help="train the SECOND-pass model on top of this first-pass model (same flags as it)",
    )
    ap.add_argument(
        "--folds", type=int, default=5, help="out-of-fold first-pass predictions for --second-from"
    )
    ap.add_argument(
        "--graph-extra", default="", help="extra graph feature groups: pr,mw,ppr (graph/signals.py)"
    )
    ap.add_argument(
        "--all-groups",
        action="store_true",
        help="compute/cache every graph group, then select columns",
    )
    ap.add_argument(
        "--drop-features", default="", help="ablation: comma-separated feature names to leave out"
    )
    ap.add_argument("--seed", type=int, default=0, help="CatBoost seed (noise estimates)")
    ap.add_argument(
        "--seeds",
        default="",
        help="comma-separated seeds: train one model per seed on the same "
        "features, written to OUT with _s<seed> before the extension",
    )
    ap.add_argument(
        "--use",
        default=None,
        help="with --all-groups: subset of {gnn,types,doc} actually used (the others are in the "
        "cached feature pool but their columns are dropped), so configs share one feature build",
    )
    ap.add_argument("--no-cache", action="store_true")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    with hold(args.lock):
        measure(args)


def parse_sets(items: list[str]) -> dict:
    out = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set {item!r}: expected KEY=VALUE")
        try:
            out[key] = json.loads(raw)
        except ValueError:
            out[key] = raw
    return out


def resolve_settings(args) -> Settings:
    """Settings from ``--settings-card`` or the fixed flags, then the ``--set`` overrides.

    Card paths stay as written: relative to the repository root, where training runs."""
    if args.settings_card:
        card = args.settings_card
        card = card if card.endswith(".json") else model_card_path(card)
        d = json.loads(Path(card).read_text())["settings"]
    else:
        d = dataclasses.asdict(flag_settings(args))
    d.update(parse_sets(args.set))
    unknown = sorted(set(d) - set(Settings.__dataclass_fields__))
    if unknown:
        raise SystemExit(f"unknown Settings fields: {unknown}")
    return Settings(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def flag_settings(args) -> Settings:
    return Settings(
        algorithm="hits",
        prior_k=args.prior_k,
        partial_names_k=args.partial_names_k,
        max_out_degree=args.max_out_degree,
        dense_path=args.dense,
        dense_k=args.dense_k,
        dense_pool=args.dense_pool,
        kge_path=args.kge,
        prune_model_path=args.prune_model,
        prune_k=args.prune_k,
        coref=args.coref,
        coref_k=args.coref_k,
        team_path=args.team,
        type_path=args.types,
        doc_context=args.doc_context,
        gnn_path=args.gnn,
        fuzzy_kind=LABEL if args.wikidata else ALT,
        common_entities=args.wikidata,
    )


def artefact_cards(s: Settings) -> dict:
    """What the ranker card records about the settings and the artefacts they read."""

    def card(*parts: str) -> dict:
        return json.loads(Path(*parts, "card.json").read_text())

    prune = s.prune_model_path
    return {
        "prune_model_sha256": hashlib.sha256(Path(prune).read_bytes()).hexdigest()
        if prune
        else None,
        "settings": dataclasses.asdict(s),
        "dense_model": card(s.dense_path)["model"] if s.dense_path else None,
        "kge": card(s.kge_path) if s.kge_path else None,
        "team": card(s.team_path) if s.team_path else None,
        "gnn": {k: v for k, v in card(s.gnn_path).items() if k != "train_args"}
        if s.gnn_path
        else None,
        "types": {"index": card(s.type_path), "typer": card(s.type_path, "typer")}
        if s.type_path
        else None,
    }


def measure(args) -> None:
    resolved = resolve_settings(args)
    kb = KnowledgeBase(args.kb, WIKIDATA if args.wikidata else Config(), read_only=True)
    kb.load_index()
    sliced = bool(args.graph_extra or args.drop_features or args.all_groups)
    dis = Disambiguator(
        kb, dataclasses.replace(resolved, graph_extra=tuple(GROUPS)) if sliced else resolved
    )  # features are cached with every group
    split = lambda v: tuple(x for x in v.split(",") if x)
    wanted = dataclasses.replace(
        resolved,
        graph_extra=split(args.graph_extra) or resolved.graph_extra,
        drop_features=split(args.drop_features) or resolved.drop_features,
    )
    if args.use is not None:
        use = set(split(args.use))
        wanted = dataclasses.replace(
            wanted,
            gnn_path=wanted.gnn_path if "gnn" in use else None,
            type_path=wanted.type_path if "types" in use else None,
            doc_context=wanted.doc_context and "doc" in use,
        )
    cache = not args.no_cache
    xtr, ytr, gtr, _, str_ = build(dis, kb, "train", args.tag_dropout, args.stage, cache)
    xva, yva, gva, _, sva = build(dis, kb, "testa", args.tag_dropout, args.stage, cache)
    if args.stage == "cheap":
        feats = list(Disambiguator.CHEAP_FEATURES)
    else:
        feats = list(dis.feature_names())
        if sliced:  # keep the requested columns of the cached all-groups matrix, in serving order
            assert not args.second_from, (
                "--second-from with --graph-extra/--drop-features is not supported"
            )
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
    seeds = [int(x) for x in args.seeds.split(",") if x] or [None]
    for sd in seeds:
        if sd is not None:
            args.seed = sd
            args.out = str(
                Path(base_out).with_name(Path(base_out).stem + f"_s{sd}" + Path(base_out).suffix)
            )
        model = fit(args, xtr, ytr, gtr, xva, yva, gva, feats)
        model.save_model(args.out)
        acc_va, n_va = mention_accuracy(model, xva, yva, gva)
        imp = sorted(
            zip(feats, model.get_feature_importance(type="PredictionValuesChange")),
            key=lambda t: -t[1],
        )
        out = {
            "model": args.out,
            "best_iteration": model.get_best_iteration(),
            "testa_accuracy_given_gold_in_candidates": round(acc_va, 4),
            "testa_mentions": n_va,
            "feature_importance": [(k, round(v, 1)) for k, v in imp],
        }
        git = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "src", "bench"],
                check=False,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        card = {
            "features": feats,
            "stage": args.stage,
            **artefact_cards(dis.s),
            "kb": {"path": args.kb, "fingerprint": kb.fingerprint()},
            "loss": args.loss,
            "first_model_sha256": first_sha,
            "oof_folds": args.folds if args.second_from else None,
            "train": {
                "data": "AIDA-CoNLL train",
                "early_stopping": "AIDA-CoNLL testa",
                "pairs": len(ytr),
                "iterations": args.iterations,
                "depth": args.depth,
                "learning_rate": args.learning_rate,
                "od_wait": args.od_wait,
                "tag_dropout": args.tag_dropout,
                "seed": args.seed,
            },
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
