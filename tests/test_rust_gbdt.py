"""The Rust CatBoost JSON evaluator must reproduce CatBoost's RawFormulaVal (synthetic model)."""

import numpy as np
import pytest

rc = pytest.importorskip("lince_core")
if not hasattr(rc, "Gbdt"):
    pytest.skip("lince_core built without Gbdt", allow_module_level=True)
cb = pytest.importorskip("catboost")


def _fit(tmp_path, nan_mode):
    r = np.random.default_rng(0)
    X = r.normal(size=(2000, 6))
    X[:, 3] = np.round(X[:, 3] * 3)  # few distinct values
    X[r.random(X.shape) < 0.05] = np.nan
    y = (
        np.nan_to_num(X[:, 0])
        + np.nan_to_num(X[:, 1]) * np.nan_to_num(X[:, 2])
        + r.normal(size=2000)
        > 0
    ).astype(int)
    m = cb.CatBoostClassifier(
        iterations=60, depth=5, verbose=0, thread_count=1, random_seed=0, nan_mode=nan_mode
    )
    m.fit(X, y)
    p = tmp_path / "m.json"
    m.save_model(str(p), format="json")
    return m, str(p), X


@pytest.mark.parametrize("nan_mode", ["Min", "Max"])
def test_matches_catboost(tmp_path, nan_mode):
    m, path, X = _fit(tmp_path, nan_mode)
    g = rc.Gbdt.from_json(path)
    ref = m.predict(X, prediction_type="RawFormulaVal", thread_count=1)
    np.testing.assert_allclose(g.predict_raw(X), ref, rtol=0, atol=1e-9)
    assert np.isnan(X).any()
    row = X[:5].copy()
    assert g.predict_raw(row).shape == (5,)
