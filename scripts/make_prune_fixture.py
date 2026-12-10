"""The stage-1 pruning model of the golden feature test (``tests/fixtures/prune_toy.cbm``).

    uv run python scripts/make_prune_fixture.py

Builds ``examples/toy_kg`` in a temporary directory, extracts the cheap columns of its train split
and fits 20 YetiRank trees on them. Rerun it when ``CHEAP_COLUMNS`` changes length. With unchanged
code the file differs in CatBoost metadata only and the golden digest stays the same; when the
cheap columns changed, the new model prunes differently, so append a version to
``FEATURE_DIGESTS`` in ``src/lince/features/cache.py``.
"""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path

from catboost import CatBoost, Pool

from lince.features.cache import FeatureStore
from lince.project.project import build_project

ROOT = Path(__file__).resolve().parent.parent
TOY = ROOT / "examples" / "toy_kg"
OUT = ROOT / "tests" / "fixtures" / "prune_toy.cbm"


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        proj, _ = build_project(TOY / "config.yaml", Path(tmp) / "toy", log=lambda _m: None)
        kb = proj.kb()
        s = dataclasses.replace(
            proj.settings("classic"),
            dense_path=str(proj.path("dense")),
            kge_path=str(proj.path("kge")),
        )
        store = FeatureStore(kb, root=Path(tmp) / "cache", corpus_root=str(TOY / "corpus"))
        tab = store.table(s, str(TOY / "corpus" / "train.jsonl"), stage="cheap", cache=False)
        kb.close()
    params = {"loss_function": "YetiRank", "iterations": 20, "depth": 3, "random_seed": 0}
    model = CatBoost({**params, "thread_count": 1, "verbose": 0})
    model.fit(Pool(tab.X, tab.y, group_id=tab.groups))
    model.save_model(str(OUT))
    print(f"wrote {OUT} ({len(tab.columns)} columns, {OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
