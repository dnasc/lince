"""Second-stage models: trained on out-of-fold first-stage scores plus the second-pass columns."""

from __future__ import annotations

import numpy as np

from lince.experiments.config import CatBoostParams
from lince.experiments.scoring import (
    GroupTables,
    score_accuracy,
    score_accuracy_given_gold,
    table_accuracy,
)
from lince.experiments.spec import Variant
from lince.features.cache import Table
from lince.features.registry import SECOND_COLUMNS


def doc_folds(tab: Table, k: int) -> np.ndarray:
    """Fold index per row: documents are dealt round-robin, so no document straddles two folds."""
    fold = np.zeros(len(tab.y), dtype=np.int64)
    for i, (lo, hi, _) in enumerate(tab.segs):
        fold[lo:hi] = i % k
    return fold


def second_matrix(dis, graph, tab: Table, s1, cols: tuple[str, ...]) -> np.ndarray:
    """The ``cols`` of SECOND_COLUMNS for every row of ``tab`` given first-pass scores ``s1``."""
    extra = np.zeros((len(tab.y), len(SECOND_COLUMNS)))
    for lo, hi, pairs in tab.segs:
        extra[lo:hi] = dis.second_columns(pairs, 1 + max(mi for mi, _ in pairs), s1[lo:hi], graph)
    return extra[:, [SECOND_COLUMNS.index(c) for c in cols]]


def oof_scores(tab: Table, cols, k: int, fit) -> np.ndarray:
    """First-stage scores on ``tab`` from models that never saw the row's document (k document folds)."""
    fold = doc_folds(tab, k)
    x = tab.select(cols)
    groups = np.asarray(tab.groups)
    out = np.zeros(len(tab.y))
    for f in range(k):
        keep = fold != f
        model = fit(x[keep], tab.y[keep], list(groups[keep]))
        out[~keep] = model.predict(x[~keep], prediction_type="RawFormulaVal")
    return out


def second_latency(model1, model2, dis, graph, tab: Table, cols, second) -> dict:
    """p50 / p90 milliseconds per document of the first-stage scoring and of what the second pass adds
    (second columns + second model), from the cached feature rows of ``tab``; the rows are what the
    engine already computed for the first pass, so the second pass does not extract features again."""
    import time as _t

    from lince.core.env import predict_threads

    first, extra = [], []
    xs = tab.select(cols)
    idx = [SECOND_COLUMNS.index(c) for c in second]
    for lo, hi, pairs in tab.segs:
        x = xs[lo:hi]
        t0 = _t.perf_counter()
        s1 = model1.predict(x, prediction_type="RawFormulaVal", thread_count=predict_threads())
        t1 = _t.perf_counter()
        sec = dis.second_columns(pairs, 1 + max(mi for mi, _ in pairs), s1, graph)
        model2.predict(
            np.column_stack([x, sec[:, idx]]),
            prediction_type="RawFormulaVal",
            thread_count=predict_threads(),
        )
        t2 = _t.perf_counter()
        first.append((t1 - t0) * 1e3)
        extra.append((t2 - t1) * 1e3)
    q = lambda xs, p: float(np.percentile(xs, p))  # noqa: E731
    return {
        "docs": len(first),
        "first_p50_ms": q(first, 50),
        "second_p50_ms": q(extra, 50),
        "second_p90_ms": q(extra, 90),
    }


def fit_second_stage(
    v: Variant,
    model1,
    cb: CatBoostParams,
    seed: int,
    tabs: GroupTables,
    folds: int,
    kb,
    select: str,
) -> dict:
    """Train the second-stage model of variant ``v`` on out-of-fold first-stage scores of ``tabs.train``.

    Train rows use scores from fold models (``folds`` document folds, same CatBoost settings and
    early stopping on ``tabs.select`` as the first stage), so the second model does not learn from
    first-pass scores that are overfit to its own training documents. Early-stopping and evaluation
    rows use ``model1``, the model trained on all of train, as serving does. Returns the run fields
    that replace the first stage's."""
    from lince.project.training import fit_catboost
    from lince.ranking.disambiguate import Disambiguator

    cols, tr, es, evals = list(v.columns), tabs.train, tabs.select, tabs.evals

    def fit(x, y, g, xe, ye, ge, feats):
        return fit_catboost(x, y, g, xe, ye, ge, feats, seed=seed, **cb.model_dump())

    dis = Disambiguator(kb, v.settings)  # pyright: ignore[reportArgumentType]
    graph = kb.graph
    s1_oof = oof_scores(
        tr, cols, folds, lambda x, y, g: fit(x, y, g, es.select(cols), es.y, es.groups, cols)
    )
    feats2 = [*cols, *v.second]

    def stack(tab, s1):
        return np.column_stack([tab.select(cols), second_matrix(dis, graph, tab, s1, v.second)])

    def first_scores(tab):
        return model1.predict(tab.select(cols), prediction_type="RawFormulaVal")

    x_tr, x_es = stack(tr, s1_oof), stack(es, first_scores(es))
    model2 = fit(x_tr, tr.y, tr.groups, x_es, es.y, es.groups, feats2)

    def scores2(x):
        return model2.predict(x, prediction_type="RawFormulaVal")

    out = {
        "n_features": len(feats2),
        "best_iteration": int(model2.get_best_iteration()),
        "early_stop_acc_given_gold": round(score_accuracy_given_gold(es, scores2(x_es)), 4),
        "acc": {k: score_accuracy(t, scores2(stack(t, first_scores(t)))) for k, t in evals.items()},
        "oof_first_acc_train": round(score_accuracy(tr, s1_oof)["acc"], 4),
        "first_train_acc": round(table_accuracy(model1, tr, cols)["acc"], 4),
    }
    lat = select if "testb" not in evals else "testb"
    out["latency"] = {
        "split": lat,
        **second_latency(model1, model2, dis, graph, evals[lat], cols, v.second),
    }
    return out
