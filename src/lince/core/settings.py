"""Pipeline settings.

``Settings`` field names and defaults are the feature-cache key (``features.cache.key_parts``) and are
bound by model cards: renaming one invalidates both.
"""

from __future__ import annotations

from dataclasses import dataclass

# kb.schema.ALT, written out so this bottom layer imports nothing from lince (tests/test_settings.py)
_ALT = 1


@dataclass(frozen=True)
class Settings:
    max_depth: int = 2
    threshold_trigram: float = 0.87
    heuristic_expansion: bool = True
    # ablation (#271, off = Python only): skip the corporate-affix strip, or the label preprocessing
    # (re-casing, punctuation, camelCase split) of mentions and of candidate labels before comparing
    affix_clean: bool = True
    label_preprocess: bool = True
    # "lince" (#271): core/mention.py's normalisation in place of the three steps above and of the
    # trigram comparison: NFKC labels, exact matches on the folded key, Kondrak's n-gram similarity
    mention_norm: str = "agdistis"
    algorithm: str = "hits"  # or "pagerank"
    hits_iterations: int = 20
    common_entities: bool = False  # True skips the type whitelist
    max_out_degree: int | None = None  # hub cap in BFS; None = Java behaviour
    search_limit: int = 100
    fuzzy_kind: int = _ALT  # label kind read by the fuzzy pass (LABEL for alias-only KBs)
    # IMPROVEMENT (off = Java): also add the k most linked entities whose label contains every
    # mention token ("Steve" -> "Steve Jobs") and let graph coherence choose.
    partial_names_k: int = 0
    # MAG candidate rules (off = AGDISTIS defaults, decisions.md 2026-12-09 departures 1 and 6):
    # an all-caps mention of at most 4 characters is first looked up among all-caps aliases, and
    # the label search is skipped when that finds a candidate; a label search that finds nothing
    # after the "'s"/"s" retries is retried with the Lancaster-stemmed label.
    acronym: bool = False
    stem_fallback: bool = False
    # IMPROVEMENT (off = Java): add the top-k entities by anchor prior p(e|m) to each mention's
    # candidates; algorithm "prior" ranks by p(e|m), "hybrid" by log p(e|m) + beta * coherence.
    prior_k: int = 0
    beta: float = 2.0
    model_path: str | None = None  # CatBoost model for algorithm "ranker"
    # IMPROVEMENT: dense context (scripts/build_dense.py). With dense_path the ranker gets
    # context-similarity features; dense_k > 0 also adds the k entities whose labels contain
    # the mention tokens and whose description is most similar to the mention's context.
    dense_path: str | None = None
    dense_k: int = 0
    context_chars: int = 150
    dense_pool: int = 50_000  # max label matches scored per mention
    dense_pop: float = 0.05  # retrieval score = cosine + dense_pop * log(1 + in-degree)
    dense_gate: float = 0.9  # skip dense retrieval when the best prior is at least this
    # IMPROVEMENT: graph-embedding coherence (scripts/build_fastrp.py): similarity between a
    # candidate and the other mentions' candidates even when no short path links them.
    kge_path: str | None = None
    # IMPROVEMENT (off): multitask relational-SIGN entity embeddings (scripts/train_gnn.py): context-tower
    # similarity to the candidate's z (gnn_sim/rank/gap) and embedding coherence with the other mentions.
    gnn_path: str | None = None
    # IMPROVEMENT: two-stage ranking. A stage-1 model over CHEAP_FEATURES keeps the best
    # prune_k candidates per mention before the BFS and graph features.
    prune_model_path: str | None = None
    prune_k: int = 10
    # With prune_max set, redistribute the fixed-width document budget within these bounds.
    prune_min: int = 5
    prune_max: int | None = None
    # IMPROVEMENT (off): the stage-1 score of each candidate and its gap to the mention's best as
    # ranker columns (group "stage1"). Scored on the whole candidate pool before the cut, so the
    # values do not depend on prune_k; needs prune_model_path.
    stage1_score: bool = False
    # "bfs": local subgraph (coherence + HITS + PageRank features); "fast": coherence straight
    # from the global CSR between candidates (identical values, no subgraph, no HITS/PageRank)
    graph_mode: str = "bfs"
    # IMPROVEMENT: in-document coreference. A mention whose tokens are a proper subset of another
    # mention's tokens in the same document ("Jones" / "Dean Jones") borrows that mention's top
    # ``coref_k`` candidates (by its prior) and the ranker gets COREF_FEATURES.
    coref: bool = False
    coref_k: int = 5
    # SPIKE (#272): which mention each one borrows from. "subset" is the rule above; "tokens" a
    # token-suffix rule with a PER guard; "model" a pairwise CatBoost (index/coref.py) at
    # ``coref_model_path`` whose link probability, above ``coref_threshold``, is column ``coref_p``.
    coref_links: str = "subset"
    coref_model_path: str | None = None
    coref_threshold: float = 0.5
    # IMPROVEMENT: second pass. After the first ranker scored everything, each candidate is
    # re-scored against the current top-1 of the other mentions (SECOND_FEATURES) by ``model2_path``.
    second_pass: bool = False
    model2_path: str | None = None
    # IMPROVEMENT: sports-team flag per entity (scripts/build_team_flags.py): TEAM_FEATURES tell
    # "Boston" the NHL club from Boston the city, using the doc's share of team-like mentions.
    team_path: str | None = None
    # IMPROVEMENT: general fine-grained entity typing (scripts/build_types.py, scripts/train_typer.py):
    # a mention typer trained on Wikipedia links predicts p(type | context) over ~1.5k Wikidata classes
    # and TYPE_FEATURES score each candidate's class set against it. Directory with the type index
    # (vocab.json, indptr.npy, indices.npy) and ``typer/`` (weights.npz, card.json).
    type_path: str | None = None
    # IMPROVEMENT: similarity of the candidate description to the WHOLE document (needs dense_path)
    doc_context: bool = False
    # IMPROVEMENT (off = parity with the Rust engine): extra graph signals, a subset of
    # ("pr", "mw", "ppr") = global PageRank, Milne-Witten relatedness, personalised PageRank
    # (src/lince/graph/signals.py; static artefacts from scripts/build_graph_aux.py in ``graph_dir``).
    graph_extra: tuple[str, ...] = ()
    graph_dir: str = "data/kb/graph"
    mw_k: int = 5  # other mentions' candidates considered by MW: top-k by prior
    mw_hub_cap: int = 20_000  # in-lists longer than this are intersected by binary search
    ppr_iters: int = 8
    ppr_alpha: float = 0.85
    tcoh_path: str = (
        "data/kb/types"  # class index for graph_extra "tc" (type coherence through class nodes)
    )
    # IMPROVEMENT (off): lexical context, MAG's context index (scripts/build_cbd.py): BM25 of the
    # other mentions' tokens against the candidate's description and out-neighbour labels.
    cbd_path: str | None = None
    # ablation: columns or feature groups ("graph", "-gnn"; see features/registry.py) removed from the ranker input
    # (the model then has fewer columns)
    drop_features: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.prune_max is not None and not 1 <= self.prune_min <= self.prune_k <= self.prune_max:
            raise ValueError("adaptive pruning requires 1 <= prune_min <= prune_k <= prune_max")
        if self.prune_max is not None and self.coref:
            raise ValueError("adaptive pruning cannot be combined with coreference")
        if self.mention_norm not in ("agdistis", "lince"):
            raise ValueError(f"mention_norm: unknown {self.mention_norm!r}")
        if self.mention_norm == "lince" and self.heuristic_expansion:
            raise ValueError("mention_norm 'lince' leaves name expansion to coref")
        if self.coref_links not in ("subset", "tokens", "model"):
            raise ValueError(f"coref_links: unknown {self.coref_links!r}")
        if (self.coref_links == "model") != bool(self.coref_model_path) or (
            self.coref_model_path and not self.coref
        ):
            raise ValueError("coref_model_path goes with coref and coref_links 'model'")
