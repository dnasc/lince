import math
import threading
import types

import numpy as np
import pytest
from catboost import CatBoostClassifier

from lince.core.document import Document, Mention
from lince.core.settings import Settings
from lince.features import registry as F
from lince.index.candidates import Candidates
from lince.index.coref import (
    PAIR_FEATURES,
    fold,
    link_probability,
    load_pair_model,
    model_links,
    pair_features,
    token_links,
)


def m(surface, tag=None, start=0):
    return Mention(start, start + len(surface), surface, None, tag)


def _feat(a, b, top=(-1, -1)):
    _, x = pair_features([a, b], list(top))
    return dict(zip(PAIR_FEATURES, x[0], strict=True))


def test_fold_drops_case_accents_and_punctuation():
    assert fold("  São-Paulo’s U.S. ") == "sao paulo s u s"


def test_pair_features_follow_their_definitions():
    f = _feat(m("Bill Clinton", "PER", 0), m("Clinton", "PER", 40), (7, 7))
    assert (f["suffix"], f["prefix"], f["same"], f["jaccard"]) == (1.0, 0.0, 0.0, 0.5)
    assert (f["n_tok_short"], f["n_tok_long"], f["long_first"], f["same_top"]) == (1, 2, 1.0, 1.0)
    assert f["tag_short"] == f["tag_long"] == 1.0 and f["char_gap"] == pytest.approx(np.log1p(28))
    assert _feat(m("UN"), m("United Nations"))["acronym"] == 1.0
    assert _feat(m("Israel"), m("Israeli"))["suffix"] == 0.0
    g = _feat(m("Israel"), m("Israeli"), (1, -1))
    tri = g["trigram"]
    assert isinstance(tri, float) and tri > 0.5 and g["has_top"] == 0.0 and g["same_top"] == 0.0


def test_token_rule_matches_tokens_not_substrings():
    ms = [m("Israeli"), m("Israel"), m("Bill Clinton", "PER"), m("Clinton", "PER")]
    assert token_links(ms) == {3: (2, 1.0)}
    assert token_links([m("Boston Celtics", "ORG"), m("Boston", "LOC")]) == {}
    assert token_links([m("Washington", "LOC"), m("George Washington", "PER")]) == {0: (1, 1.0)}
    # the nearest longer mention before wins over one after it
    ms = [m("Ann Smith"), m("Bob Smith"), m("Smith"), m("Carl Smith")]
    assert token_links(ms) == {2: (1, 1.0)}


class _Fixed:
    def __init__(self, p):
        self.p = p

    def predict(self, x, prediction_type):
        assert prediction_type == "RawFormulaVal"
        p = np.asarray(self.p[: len(x)], dtype=float)
        return np.log(p / (1 - p))


def test_model_links_take_the_best_longer_mention_above_threshold():
    ms = [m("Clinton"), m("Bill Clinton"), m("Hillary Clinton"), m("Gore")]
    # pairs: (0,1) (0,2) (0,3) (1,2) (1,3) (2,3)
    got = model_links(ms, [-1] * 4, _Fixed([0.6, 0.9, 0.99, 0.99, 0.1, 0.1]), 0.5)
    assert got == {0: (2, pytest.approx(0.9))}  # (0,3) is same length; (1,2) too
    assert model_links(ms, [-1] * 4, _Fixed([0.4] * 6), 0.5) == {}
    assert model_links([m("Paris")], [-1], _Fixed([]), 0.5) == {}


def _model(tmp_path) -> str:
    rng = np.random.default_rng(0)
    x, y = [], []
    pairs = [
        (m("Bill Clinton", "PER"), m("Clinton", "PER"), 1),
        (m("Bill Clinton", "PER"), m("Paris", "LOC"), 0),
        (m("Paris", "LOC"), m("Gore", "PER"), 0),
    ]
    for _ in range(300):
        a, b, label = pairs[int(rng.integers(3))]
        _, f = pair_features([a, b], [-1, -1])
        x.append(f[0])
        y.append(label)
    model = CatBoostClassifier(iterations=20, verbose=False, thread_count=1)
    model.fit(x, y)
    path = str(tmp_path / "pair.cbm")
    model.save_model(path)
    return path


def _candidates(s: Settings) -> Candidates:
    kb = types.SimpleNamespace(
        graph=types.SimpleNamespace(version=1),
        index=None,
        prior=lambda qs, k: [[(5, 1.0)] if q == "Bill Clinton" else [] for q in qs],
        in_degree=lambda: np.zeros(10),
    )
    return Candidates(kb, s, threading.local(), {}, {})  # type: ignore[arg-type]


def test_candidate_generation_borrows_through_the_chosen_links(tmp_path):
    doc = Document("d", "", [m("Bill Clinton", "PER"), m("Clinton", "PER"), m("Paris", "LOC")])
    path = _model(tmp_path)
    s = Settings(coref=True, coref_links="model", coref_model_path=path, coref_threshold=0.5)
    c = _candidates(s)
    c.tl.coref, c.tl.coref_added, c.tl.meta = {}, set(), {}
    per = {0: [5], 1: [], 2: [7]}
    c._add_coref(doc, per, {(0, 5): 1.0})
    assert per[1] == [5] and c.tl.coref_p[1] > 0.5 and set(c.tl.coref_p) == {1}
    assert ("coref_model", path) in c.pools
    assert _candidates(Settings(coref=True, coref_links="tokens"))._links(doc) == {1: (0, 1.0)}
    assert _candidates(Settings(coref=True))._links(doc) == {1: (0, 1.0)}


def test_settings_and_columns_of_the_model_links():
    with pytest.raises(ValueError, match="unknown"):
        Settings(coref_links="nope")
    with pytest.raises(ValueError, match="coref_model_path"):
        Settings(coref=True, coref_links="model")
    with pytest.raises(ValueError, match="coref_model_path"):
        Settings(coref_links="model", coref_model_path="p")
    s = Settings(coref=True, coref_links="model", coref_model_path="p")
    assert F.feature_columns(s)[-1] == "coref_p"
    assert "coref_p" not in F.feature_columns(Settings(coref=True))


class _Raw:
    def __init__(self, raw):
        self.raw = raw

    def predict(self, x, prediction_type):
        return np.asarray(self.raw[: len(x)], dtype=float)


def test_link_probability_is_stable_at_the_extremes():
    p = link_probability(_Raw([-1000.0, -750.0, 0.0, 750.0, 1000.0]), [[0.0]] * 5)
    assert p == [0.0, pytest.approx(math.exp(-750.0), rel=1e-12), 0.5, 1.0, 1.0]


def _odd_model(tmp_path, width: int, cat: bool) -> str:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, width)).tolist()
    if cat:
        for row in x:
            row[0] = "PER" if row[0] > 0 else "LOC"
    y = [int(r[1] > 0) for r in x]
    model = CatBoostClassifier(iterations=5, verbose=False, thread_count=1)
    model.fit(x, y, cat_features=[0] if cat else None)
    path = str(tmp_path / f"pair_{width}_{cat}.cbm")
    model.save_model(path)
    return path


@pytest.mark.parametrize(("width", "cat"), [(16, False), (18, False), (17, True)])
def test_pair_models_of_another_shape_are_refused(tmp_path, width, cat):
    with pytest.raises(ValueError, match="17 float features and no categorical"):
        load_pair_model(_odd_model(tmp_path, width, cat))


@pytest.mark.parametrize(("width", "cat"), [(16, False), (18, False), (17, True)])
def test_rust_refuses_pair_models_of_another_shape(tmp_path, width, cat):
    path = _odd_model(tmp_path, width, cat)
    rc = pytest.importorskip("lince_core")
    if not hasattr(rc, "Engine"):
        pytest.skip("lince_core built without the engine module")
    from lince.engines.rust import make_engine
    from tests.test_pinned_state import make_kb

    kb = make_kb(tmp_path)
    with pytest.raises(ValueError, match="17 float features and no categorical"):
        make_engine(kb, coref=True, coref_links="model", coref_model_path=path)
    kb.close()


def test_rust_candidates_need_tags_when_links_read_them(tmp_path):
    rc = pytest.importorskip("lince_core")
    if not hasattr(rc, "Engine"):
        pytest.skip("lince_core built without the engine module")
    from lince.engines.rust import make_engine
    from tests.test_pinned_state import make_kb

    kb = make_kb(tmp_path)
    text, spans = "Berlin and Berlin", [(0, 6), (11, 17)]
    eng = make_engine(kb, coref=True, coref_links="tokens")
    with pytest.raises(ValueError, match="pass tags"):
        eng.candidates(text, spans)
    with pytest.raises(ValueError, match="one tag per mention"):
        eng.candidates(text, spans, ["LOC"])
    assert eng.candidates(text, spans, ["LOC", None])[0] is not None
    assert make_engine(kb, coref=True, coref_links="subset").candidates(text, spans)[0] is not None
    kb.close()
