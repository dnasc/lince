"""Feature-group registry: column order is a contract (model cards, Rust engine), groups are the new API."""

import dataclasses
import itertools
import json

import numpy as np
import pytest

from lince.features import registry as F
from lince.graph.signals import GROUPS
from lince.ranking.disambiguate import Disambiguator, Settings

# The former Disambiguator.feature_names / CHEAP_FEATURES, verbatim, as the reference for "order preserved".
OLD_FEATURES = (
    "prior",
    "log_prior",
    "prior_rank",
    "prior_rel",
    "src_exact",
    "src_fuzzy",
    "src_prior",
    "src_partial",
    "string_sim",
    "coherence",
    "hits_auth",
    "local_pagerank",
    "log_indegree",
    "n_candidates",
    "mention_chars",
    "mention_tokens",
    "n_mentions",
    "indegree_rank",
    "coherence_gap",
    "entity_coarse",
    "mention_tag",
    "type_match",
    "dense_sim",
    "dense_rank",
    "dense_gap",
    "has_description",
    "src_dense",
    "kge_coh",
    "kge_coh_w",
    "kge_gap",
)
OLD_CHEAP = (
    "prior",
    "log_prior",
    "prior_rank",
    "prior_rel",
    "src_exact",
    "src_fuzzy",
    "src_prior",
    "src_partial",
    "string_sim",
    "log_indegree",
    "n_candidates",
    "mention_chars",
    "mention_tokens",
    "n_mentions",
    "indegree_rank",
    "entity_coarse",
    "mention_tag",
    "type_match",
    "dense_sim",
    "dense_rank",
    "dense_gap",
    "has_description",
    "src_dense",
)


def old_feature_names(s: Settings, stage: str = "full") -> tuple[str, ...]:
    D = Disambiguator
    names = (
        OLD_FEATURES
        + (D.COREF_FEATURES if s.coref else ())
        + (D.TEAM_FEATURES if s.team_path else ())
        + (D.TYPE_FEATURES if s.type_path else ())
        + (D.DOC_FEATURES if s.doc_context else ())
        + (D.GNN_FEATURES if s.gnn_path else ())
    )
    names += tuple(f for grp in GROUPS if grp in s.graph_extra for f in GROUPS[grp])
    names += D.SECOND_FEATURES if stage == "second" else ()
    return tuple(f for f in names if f not in s.drop_features)


def combos():
    for coref, team, types, doc, gnn in itertools.product([False, True], repeat=5):
        for ge in [(), ("pr",), ("ppr", "mw"), tuple(GROUPS)]:
            yield Settings(
                coref=coref,
                team_path="t" if team else None,
                type_path="y" if types else None,
                doc_context=doc,
                gnn_path="g" if gnn else None,
                graph_extra=ge,
            )


def test_order_preserved_for_all_combinations():
    for s in combos():
        for stage in ("full", "second"):
            assert F.feature_columns(s, stage) == old_feature_names(s, stage)
            assert Disambiguator(None, s).feature_names(stage) == old_feature_names(s, stage)


def test_order_preserved_with_column_drops():
    s = Settings(
        team_path="t",
        gnn_path="g",
        graph_extra=("pr", "ppr"),
        drop_features=("coherence", "kge_gap", "ppr"),
    )
    assert F.feature_columns(s) == old_feature_names(s)
    assert "ppr" not in F.feature_columns(s) and "ppr_gap" in F.feature_columns(s)


def test_cheap_columns_and_stage_flags():
    assert F.CHEAP_COLUMNS == OLD_CHEAP == Disambiguator.CHEAP_FEATURES
    assert all(F.LEAVES[F.group_of(c)].stage == "cheap" for c in OLD_CHEAP)
    assert F.LEAVES["second_pass"].stage == "second"
    assert F.LEAVES["csr_coherence"].stage == "full"


def test_group_columns_round_trip():
    everything = Settings(
        coref=True,
        coref_links="model",
        coref_model_path="m",
        team_path="t",
        type_path="y",
        doc_context=True,
        gnn_path="g",
        graph_extra=tuple(GROUPS),
        stage1_score=True,
        cbd_path="c",
    )
    cols = F.feature_columns(everything, "second")
    assert set(cols) == F.ALL_COLUMNS and len(cols) == len(F.ALL_COLUMNS)
    for name in (*F.LEAVES, *F.COMPOSITES):
        sub = F.columns_of(name)
        assert sub == tuple(c for c in cols if c in set(sub))  # canonical order
        assert {F.group_of(c) for c in sub} == set(F.expand(name))  # column -> group -> column
    assert {c for n in F.LEAVES for c in F.LEAVES[n].columns} == F.ALL_COLUMNS
    assert F.columns_of("gnn") == tuple(Disambiguator.GNN_FEATURES)
    assert F.columns_of("ppr") == GROUPS["ppr"] and F.columns_of("tc") == GROUPS["tc"]
    assert set(F.columns_of("graph")) >= {
        "coherence",
        "hits_auth",
        "kge_coh",
        "gnn_coh",
        "ppr",
        "log_pagerank",
    }
    assert not set(F.columns_of("graph")) & set(F.columns_of("base"))


def test_drop_by_group_and_column():
    s = Settings(team_path="t", type_path="y", gnn_path="g", graph_extra=("pr", "ppr"))
    full = F.feature_columns(s)
    for item in ("-graph", "graph"):
        d = dataclasses.replace(s, drop_features=(item,))
        got = F.feature_columns(d)
        assert got == tuple(c for c in full if c not in set(F.columns_of("graph")))
    assert F.feature_columns(dataclasses.replace(s, drop_features=("-gnn", "-types"))) == tuple(
        c for c in full if c not in set(F.columns_of("gnn")) | set(F.columns_of("types"))
    )
    # bare "ppr" is the column (old behaviour); "-ppr" the group
    assert "ppr_gap" in F.feature_columns(dataclasses.replace(s, drop_features=("ppr",)))
    assert "ppr_gap" not in F.feature_columns(dataclasses.replace(s, drop_features=("-ppr",)))
    with pytest.raises(ValueError, match="unknown feature group"):
        F.feature_columns(dataclasses.replace(s, drop_features=("-nonsense",)))
    with pytest.raises(ValueError):
        F.feature_columns(dataclasses.replace(s, drop_features=("typo_column",)))


def test_switch_on_off():
    s = Settings(team_path="t")
    off = F.switch_off(s, "team")
    assert not set(F.columns_of("team")) & set(F.feature_columns(off))
    back = F.switch_on(off, "team")
    assert F.feature_columns(back) == F.feature_columns(s)
    on = F.switch_on(s, "+gnn", {"gnn_path": "data/x"})
    assert on.gnn_path == "data/x" and set(F.columns_of("gnn")) <= set(F.feature_columns(on))
    on = F.switch_on(s, "doc_context")  # pulls in nothing else: dense is a base group
    assert on.doc_context
    on = F.switch_on(s, "mw")
    assert on.graph_extra == ("mw",)
    on = F.switch_on(on, "pagerank")
    assert on.graph_extra == ("pr", "mw")  # GROUPS order, not insertion order


def test_export_json_roundtrip(tmp_path):
    s = Settings(team_path="t", graph_extra=("pr",))
    path = F.write_json(tmp_path / "features.json", s)
    d = json.loads(path.read_text())
    assert d["columns"] == list(F.feature_columns_all())
    assert d["features"] == list(F.feature_columns(s))
    assert (
        d["groups"]["mw"]["graph_extra_key"] == "mw"
        and d["groups"]["team"]["setting"] == "team_path"
    )
    assert d["composites"]["graph"] and "second_pass" in d["groups"]
    assert d["cheap_columns"] == list(OLD_CHEAP)
    assert "team" in d["active"] and "gnn_sim" not in d["active"]


def test_select_columns_slices_in_order():
    from lince.features.cache import Table

    cols = F.feature_columns(Settings(team_path="t"))
    x = np.arange(len(cols) * 3, dtype=float).reshape(3, len(cols))
    tab = Table(x, np.zeros(3), ["a:0"] * 3, [], [], cols, 0, 0, {})
    sub = F.feature_columns(F.switch_off(Settings(team_path="t"), "team"))
    assert np.array_equal(tab.select(sub), x[:, [cols.index(c) for c in sub]])
