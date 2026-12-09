"""Reference: CatBoost YetiRank (as production config D) on the shared tables, same accuracy code."""

import sys

from catboost import CatBoost, Pool
from common import accuracy, feats, load_split, select, upper_bound

name = sys.argv[1] if len(sys.argv) > 1 else "D"
tr, va, te = (load_split(s) for s in ("train", "testa", "testb"))
print(
    "upper bound",
    {k: round(upper_bound(v), 4) for k, v in zip(("train", "testa", "testb"), (tr, va, te))},
)
cols = feats(name)
for seed in (0, 1):
    p = {
        "iterations": 1500,
        "depth": 6,
        "learning_rate": 0.05,
        "loss_function": "YetiRank",
        "eval_metric": "NDCG:top=1",
        "random_seed": seed,
        "od_type": "Iter",
        "od_wait": 100,
        "verbose": 0,
        "thread_count": 4,
    }
    m = CatBoost(p)
    m.fit(
        Pool(select(tr, cols), tr["y"], feature_names=cols, group_id=tr["mention"]),
        eval_set=Pool(select(va, cols), va["y"], feature_names=cols, group_id=va["mention"]),
        use_best_model=True,
    )
    sa = accuracy(va, m.predict(select(va, cols), prediction_type="RawFormulaVal"))
    sb = accuracy(te, m.predict(select(te, cols), prediction_type="RawFormulaVal"))
    print(
        name,
        "seed",
        seed,
        "iters",
        m.get_best_iteration(),
        f"testa {sa:.4f} testb {sb:.4f}",
        flush=True,
    )
