"""Every ``Settings`` field is forwarded to the Rust engine, refused by ``rust_blockers`` or irrelevant.

Classified against rust/lince_core/src/engine (``Engine::new`` arguments and what they feed), not by name.
A new field fails ``test_every_field_is_classified`` until it lands in one of the sets below.
"""

from __future__ import annotations

import dataclasses

import pytest

from lince.core.settings import Settings
from lince.engines import annotate, rust
from lince.engines.annotate import make_rust_engine, rust_blockers

FORWARDED = {
    "prior_k",
    "common_entities",
    "heuristic_expansion",
    "threshold_trigram",
    "search_limit",
    "fuzzy_kind",
    "prune_k",
    "max_out_degree",
    "dense_path",
    "dense_k",
    "dense_pool",
    "dense_pop",
    "dense_gate",
    "context_chars",
    "kge_path",
    "model_path",
    "prune_model_path",
    "team_path",
    "doc_context",
    "gnn_path",
    "type_path",
    "graph_extra",
    "graph_dir",
    "ppr_iters",
    "ppr_alpha",
    "coref",
    "coref_k",
    "coref_links",
    "coref_threshold",
    "coref_model_path",
}

# Rust reads these from the ranker card that model_path names, not from Settings.
FROM_CARD = {
    "stage1_score": "the STAGE1 columns run when the card's feature list has them (bindings.rs)",
}

BLOCKED = {
    "algorithm": "hits",
    "graph_mode": "bfs",
    "second_pass": True,
    "drop_features": ("graph",),
    "acronym": True,
    "stem_fallback": True,
    "prune_max": 20,
    "partial_names_k": 3,
    "cbd_path": "data/kb/cbd",
    "affix_clean": False,
    "label_preprocess": False,
    "mention_norm": "lince",
}

IRRELEVANT = {
    "max_depth": "BFS depth; graph_mode fast reads the global CSR",
    "hits_iterations": "HITS runs on the BFS subgraph only",
    "beta": "algorithm hybrid only",
    "prune_min": "lower bound of adaptive pruning, which needs prune_max",
    "model2_path": "needs second_pass",
    "mw_k": "graph_extra mw, refused",
    "mw_hub_cap": "graph_extra mw, refused",
    "tcoh_path": "graph_extra tc, refused",
}

RUNNABLE = Settings(algorithm="ranker", graph_mode="fast")


def unclassified(fields) -> set[str]:
    return set(fields) - FORWARDED - set(FROM_CARD) - set(BLOCKED) - set(IRRELEVANT)


def test_every_field_is_classified():
    groups = [FORWARDED, set(FROM_CARD), set(BLOCKED), set(IRRELEVANT)]
    assert sum(map(len, groups)) == len(set().union(*groups)), "a field is in two classes"
    assert unclassified(Settings.__dataclass_fields__) == set()
    assert set().union(*groups) <= set(Settings.__dataclass_fields__)


def test_a_new_field_is_unclassified():
    @dataclasses.dataclass(frozen=True)
    class Grown(Settings):
        new_signal: int = 0

    assert unclassified(Grown.__dataclass_fields__) == {"new_signal"}


def test_forwarded_fields_reach_make_engine(monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(annotate, "rust_refusal", lambda *a: None)
    monkeypatch.setattr(rust, "make_engine", lambda kb, **kw: seen.update(kw))
    make_rust_engine(None, None, dataclasses.replace(RUNNABLE, dense_path="d"), None)
    assert set(seen) & set(Settings.__dataclass_fields__) == FORWARDED


@pytest.mark.parametrize(
    "over",
    [{}, {"max_out_degree": None}, {"max_out_degree": 0}, {"max_out_degree": 7}],
    ids=["defaults", "cap-none", "cap-0", "cap-7"],
)
def test_forwarded_fields_keep_their_values(monkeypatch, over):
    # None is "no hub cap" in Python (fastcoh.candidate_relation) and in Rust (Option<usize>)
    seen: dict = {}
    monkeypatch.setattr(annotate, "rust_refusal", lambda *a: None)
    monkeypatch.setattr(rust, "make_engine", lambda kb, **kw: seen.update(kw))
    s = dataclasses.replace(RUNNABLE, dense_path="d", **over)
    make_rust_engine(None, None, s, None)
    assert {k: seen[k] for k in FORWARDED} == {k: getattr(s, k) for k in FORWARDED}


@pytest.mark.parametrize(("field", "value"), sorted(BLOCKED.items()))
def test_blocked_fields_are_refused(field, value):
    assert rust_blockers(RUNNABLE) == []
    assert getattr(RUNNABLE, field) != value
    kw = {"prune_k": 10, "prune_min": 5} if field == "prune_max" else {}
    kw |= {"heuristic_expansion": False} if field == "mention_norm" else {}
    assert rust_blockers(dataclasses.replace(RUNNABLE, **kw, **{field: value}))


def test_partial_names_are_refused():
    why = rust_blockers(dataclasses.replace(RUNNABLE, partial_names_k=3))
    assert why == ["partial_names_k 3 (partial-name candidates run in Python only)"]
