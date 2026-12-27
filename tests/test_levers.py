import dataclasses
import types

import numpy as np

from lince.core.document import Mention
from lince.graph.csr import GraphVersion
from lince.ranking.disambiguate import Disambiguator, Settings, check_model_card


def m(surface, gold=None, start=0):
    return Mention(start, start + len(surface), surface, gold)


def test_coref_antecedent_detection():
    ms = [
        m("Bill Clinton"),
        m("Clinton"),
        m("Dean Jones"),
        m("Jones"),
        m("Hillary Bill Clinton Jr"),
        m("US"),
        m("US Open"),
        m("Open"),
        m("Paris"),
    ]
    ante = Disambiguator.coref_antecedents(ms)
    assert ante[0] == 4  # longest superset wins
    assert ante[1] == 4
    assert ante[3] == 2
    assert ante[5] == 6 and ante[7] == 6
    assert 2 not in ante and 8 not in ante and 4 not in ante  # no proper superset
    # identical surfaces are not coreference links
    assert Disambiguator.coref_antecedents([m("Paris"), m("Paris")]) == {}


def test_coref_does_not_read_gold():
    a = [m("Dean Jones", gold="Q1"), m("Jones", gold="Q2")]
    b = [m("Dean Jones", gold=None), m("Jones", gold="Q9")]
    assert Disambiguator.coref_antecedents(a) == Disambiguator.coref_antecedents(b) == {1: 0}


def _dis(**kw):
    g = GraphVersion.from_edges(np.array([0, 1, 4]), np.array([1, 2, 5]), 8)
    kb = types.SimpleNamespace(
        graph=g, coarse_types=lambda: np.array([0, 1, 1, 2, 1, 2, 0, 0, 0], dtype=np.int8)
    )
    return Disambiguator(kb, Settings(**kw))


def test_second_pass_columns_use_only_ids_and_scores():
    d = _dis()
    # mention 0: entities 0 (linked to 1, 2 via 1) and 3; mention 1: entity 1 and 4
    pairs = [(0, 0), (0, 3), (1, 1), (1, 4)]
    s1 = np.array([0.0, 1.0, 5.0, -5.0])  # top-1: mention0 -> 3, mention1 -> 1
    cols = d.second_columns(pairs, 2, s1)
    assert cols.shape == (4, len(Disambiguator.SECOND_FEATURES))
    names = Disambiguator.SECOND_FEATURES
    coh2 = cols[:, names.index("coh2")]
    # entity 0 is adjacent to the other mention's top-1 (entity 1); entity 3 is not related to it
    assert coh2[0] == 1.0 and coh2[1] == 0.0
    assert cols[:, names.index("coh2_gap")].tolist()[:2] == [0.0, 1.0]
    # coarse type agreement: entity 1 (type 1) vs top of mention 0 (entity 3, type 2) -> 0
    assert cols[2, names.index("type_agree")] == 0.0
    p1 = cols[:, names.index("p1")]
    np.testing.assert_allclose(p1[:2].sum(), 1.0)
    # deterministic and independent of anything but (pairs, scores)
    np.testing.assert_array_equal(cols, d.second_columns(list(pairs), 2, s1.copy()))


def test_second_pass_ignores_own_mention_top1():
    d = _dis()
    cols = d.second_columns(
        [(0, 0), (0, 1)], 1, np.array([3.0, 0.0])
    )  # one mention: nothing to compare to
    names = Disambiguator.SECOND_FEATURES
    assert (cols[:, names.index("coh2")] == 0).all() and (
        cols[:, names.index("type_agree")] == 0
    ).all()


def test_feature_names_compose():
    base = Disambiguator.FEATURES
    assert _dis().feature_names() == base
    d = _dis(coref=True, team_path="x", doc_context=True)
    assert (
        d.feature_names()
        == base
        + Disambiguator.COREF_FEATURES
        + Disambiguator.TEAM_FEATURES
        + Disambiguator.DOC_FEATURES
    )
    assert (
        d.feature_names("second")[-len(Disambiguator.SECOND_FEATURES) :]
        == Disambiguator.SECOND_FEATURES
    )


def test_old_card_defaults(tmp_path):
    import json

    card = {
        "features": list(Disambiguator.FEATURES),
        "settings": dataclasses.asdict(Settings()),
        "kge": None,
    }
    for k in ("coref", "coref_k", "team_path", "doc_context"):
        card["settings"].pop(k)  # a card written before the flags existed
    f = tmp_path / "m.cbm"
    f.write_bytes(b"")
    (tmp_path / "m.cbm.json").write_text(json.dumps(card))
    check_model_card(str(f), Disambiguator.FEATURES, Settings())
    try:
        check_model_card(str(f), Disambiguator.FEATURES, Settings(coref=True))
    except ValueError as e:
        assert "coref" in str(e)
    else:
        raise AssertionError("coref mismatch not detected")
