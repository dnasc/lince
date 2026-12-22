"""The AGDISTIS pipeline: candidates -> BFS subgraph -> HITS/PageRank -> argmax per mention.

Mirrors ``NEDAlgo_HITS.run`` and ``CandidateUtil.insertCandidatesIntoText``
with the default configuration (popularity, context and acronym search off,
commonEntities off, algorithm=hits, maxDepth=2, threshholdTrigram=0.87,
heuristicExpansionOn=true).

The stages live in ``candidates``, ``prune``, ``columns`` and ``modelcard``; ``Settings`` in
``core.settings``. Their public names stay importable from here.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from lince.artefacts.gnn import GNN_FEATURES, GnnIndex
from lince.artefacts.types import TYPE_FEATURES
from lince.core.document import Document, Mention
from lince.core.env import predict_threads
from lince.core.settings import Settings
from lince.features.columns import TAGS, ColumnResources, Columns, mention_groups
from lince.features.registry import (
    BASE_COLUMNS,
    CHEAP_COLUMNS,
    COREF_COLUMNS,
    DOC_COLUMNS,
    SECOND_COLUMNS,
    TEAM_COLUMNS,
    feature_columns,
)
from lince.graph.csr import GraphVersion, Subgraph, bfs_subgraph, coherence, hits, pagerank
from lince.index.candidates import Candidates, coref_antecedents
from lince.index.dense import DenseIndex
from lince.kb.store import KnowledgeBase
from lince.ranking.modelcard import (
    MODEL_BOUND_SETTINGS,
    check_model_card,
    load_ranker,
    load_second_ranker,
    model_card_path,
)
from lince.ranking.prune import keep_best, load_prune_model, needs_pruning

__all__ = [
    "MODEL_BOUND_SETTINGS",
    "Disambiguator",
    "Result",
    "Settings",
    "Trace",
    "check_model_card",
    "model_card_path",
]


@dataclass
class Result:
    mention: Mention
    uri: str | None
    score: float
    candidates: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class Trace:
    kb_version: int
    n_candidates: int
    subgraph_nodes: int
    subgraph_edges: int
    ms_candidates: float
    ms_graph: float
    ms_rank: float


class Disambiguator:
    profile: str | None = None  # the project profile it was built for (Project.disambiguator)

    def __init__(self, kb: KnowledgeBase, settings: Settings = Settings()):
        self.kb = kb
        self.s = settings
        # per-request scratch state lives in a thread-local, so one instance can serve
        # concurrent requests from a thread pool
        self._tl = threading.local()
        self._load_lock = threading.Lock()
        self._memo: dict = {}
        self._pool_cache: dict = {}
        self._res = ColumnResources(self._load_lock)

    @property
    def _meta(self) -> dict[tuple[int, int], dict]:
        return self._tl.meta

    @property
    def _qvec(self) -> np.ndarray | None:
        return self._tl.qvec

    def warm(self) -> None:
        """Load every lazy resource up front (before serving concurrent requests)."""
        g = self.kb.graph
        self.kb.in_degree()
        self.kb.coarse_types()
        if self.s.dense_path:
            DenseIndex.load(self.s.dense_path).encode_mentions(Document("w", "warm up", []))
        if self.s.kge_path:
            DenseIndex.load(self.s.kge_path)
        if self.s.gnn_path:
            GnnIndex.load(self.s.gnn_path)
        if self.s.algorithm == "ranker":
            self._model()
        del g

    def _candidates(
        self, doc: Document
    ) -> tuple[list[list[int]], list[int], dict[tuple[int, int], float]]:
        """Per mention, accepted candidate ids; all ids in insertion order; p(e|m) per (mention, id)."""
        gen = Candidates(self._pinned(), self.s, self._tl, self._memo, self._pool_cache)
        return gen.generate(doc)

    @staticmethod
    def coref_antecedents(mentions: list[Mention]) -> dict[int, int]:
        return coref_antecedents(mentions)

    def _columns(self) -> Columns:
        return Columns(self._pinned(), self.s, self._tl, self._res)

    def _pinned(self) -> KnowledgeBase:
        """The KB pinned by the ``run`` in progress on this thread, else the live one."""
        return getattr(self._tl, "kb", None) or self.kb

    FEATURES = BASE_COLUMNS
    COREF_FEATURES = COREF_COLUMNS
    TEAM_FEATURES = TEAM_COLUMNS
    DOC_FEATURES = DOC_COLUMNS
    GNN_FEATURES = GNN_FEATURES
    TYPE_FEATURES = TYPE_FEATURES
    SECOND_FEATURES = SECOND_COLUMNS
    TAGS = TAGS
    # features computable before the graph step (used by the stage-1 pruning model)
    CHEAP_FEATURES = CHEAP_COLUMNS

    def feature_names(self, stage: str = "full") -> tuple[str, ...]:
        """Columns of the first-pass ranker ("full") or of the second-pass ranker ("second"),
        from the group registry (features/registry.py); ``Settings.drop_features`` takes columns or groups."""
        return feature_columns(self.s, stage)

    def _model(self):
        if getattr(self, "_cb", None) is not None:
            return self._cb
        with self._load_lock:
            if getattr(self, "_cb", None) is None:
                self._cb = load_ranker(self.s, self.feature_names())
        return self._cb

    def _model2(self):
        if getattr(self, "_cb2", None) is not None:
            return self._cb2
        with self._load_lock:
            if getattr(self, "_cb2", None) is None:
                self._cb2 = load_second_ranker(self.s, self.feature_names("second"))
        return self._cb2

    def _prune_model(self):
        if getattr(self, "_cb1", None) is not None:
            return self._cb1
        with self._load_lock:
            if getattr(self, "_cb1", None) is None:
                self._cb1 = load_prune_model(self.s, self.CHEAP_FEATURES)
        return self._cb1

    @staticmethod
    def _groups(cm: np.ndarray):
        return mention_groups(cm)

    def cheap_features(
        self, doc: Document, per_mention, priors
    ) -> tuple[list[tuple[int, int]], np.ndarray]:
        return self._columns().cheap_features(doc, per_mention, priors)

    def _prune(
        self, doc: Document, per_mention: list[list[int]], seeds: list[int], priors: dict
    ) -> tuple[list[list[int]], list[int]]:
        """Keep the ``prune_k`` best candidates per mention by the stage-1 model.

        With ``stage1_score`` every pair is scored, also when no mention needs a cut, and the scores
        are kept for the ranker columns (``self._tl.s1``)."""
        self._tl.s1 = None
        if self.s.stage1_score and not self.s.prune_model_path:
            raise ValueError("stage1_score needs prune_model_path (the stage-1 model)")
        if self.s.prune_max is not None and not self.s.prune_model_path:
            raise ValueError("adaptive pruning needs Settings.prune_model_path")
        cut = needs_pruning(self.s, per_mention)
        if not cut and not self.s.stage1_score:
            return per_mention, seeds
        pairs, x = self.cheap_features(doc, per_mention, priors)
        score = (
            self._prune_model().predict(
                x, prediction_type="RawFormulaVal", thread_count=predict_threads()
            )
            if pairs
            else np.empty(0)
        )
        if self.s.stage1_score:
            self._tl.s1 = {pr: float(v) for pr, v in zip(pairs, score, strict=True)}
        if not cut:
            return per_mention, seeds
        coref = self._tl.coref if self.s.coref else None
        return keep_best(self.s, per_mention, seeds, pairs, score, coref)

    def _features(
        self, doc: Document, per_mention: list[list[int]], priors: dict, sub, local: dict[int, int]
    ) -> tuple[list[tuple[int, int]], np.ndarray]:
        """One row per (mention, candidate); columns follow ``feature_names()``."""
        return self._columns().features(doc, per_mention, priors, sub, local)

    def second_columns(
        self,
        pairs: list[tuple[int, int]],
        n_mentions: int,
        s1: np.ndarray,
        graph: GraphVersion | None = None,
    ) -> np.ndarray:
        """SECOND_FEATURES for every (mention, entity) pair given the first-pass scores ``s1``."""
        return self._columns().second_columns(pairs, n_mentions, s1, graph)

    def features(self, doc: Document, graph: GraphVersion | None = None):
        """(pairs, X) for training a ranker: pairs are (mention index, entity id)."""
        g = graph or self.kb.graph
        per_mention, seeds, priors = self._candidates(doc)
        per_mention, seeds = self._prune(doc, per_mention, seeds, priors)
        self._tl.graph = g
        if self.s.graph_mode == "fast":
            return self._features(doc, per_mention, priors, None, {})
        sub = bfs_subgraph(
            g, np.array(seeds, dtype=np.int64), self.s.max_depth, self.s.max_out_degree
        )
        local = {int(u): k for k, u in enumerate(sub.nodes.tolist())}
        return self._features(doc, per_mention, priors, sub, local)

    def candidates_only(self, doc: Document):
        """(per_mention, seeds, priors) without the graph step (stage-1 training)."""
        return self._candidates(doc)

    def run(
        self, doc: Document, graph: GraphVersion | KnowledgeBase | None = None
    ) -> tuple[list[Result], Trace]:
        """Link ``doc`` on one KB version: ``graph`` is a graph version, or a KB pinned with
        ``KnowledgeBase.pinned`` (a batch shares one); by default the current version.

        Labels, facts and graph all come from that version, and the trace reports it."""
        kb = graph if isinstance(graph, KnowledgeBase) else self.kb.pinned(graph)
        prev = getattr(self._tl, "kb", None)
        self._tl.kb = kb
        try:
            return self._run(doc, kb, kb.graph)
        finally:
            self._tl.kb = prev

    def _run(  # noqa: PLR0915
        self, doc: Document, kb: KnowledgeBase, g: GraphVersion
    ) -> tuple[list[Result], Trace]:
        t0 = time.perf_counter()
        per_mention, seeds, priors = self._candidates(doc)
        per_mention, seeds = self._prune(doc, per_mention, seeds, priors)
        self._tl.graph = g
        t1 = time.perf_counter()
        fast = self.s.graph_mode == "fast" and self.s.algorithm == "ranker"
        if fast:
            sub = Subgraph(
                np.array(seeds, dtype=np.int64),
                np.zeros(len(seeds), dtype=np.int8),
                sp.csr_matrix((len(seeds), len(seeds))),
            )
        else:
            sub = bfs_subgraph(
                g, np.array(seeds, dtype=np.int64), self.s.max_depth, self.s.max_out_degree
            )
        t2 = time.perf_counter()
        if self.s.algorithm == "hits":
            score, _ = hits(sub.adj, self.s.hits_iterations)
        elif self.s.algorithm == "pagerank":
            score = pagerank(sub.adj)
        elif self.s.algorithm == "coherence":
            local0 = {int(u): k for k, u in enumerate(sub.nodes.tolist())}
            pairs = [(local0[e], mi) for mi, cands in enumerate(per_mention) for e in cands]
            auth, _ = hits(sub.adj, self.s.hits_iterations)
            score = auth.copy()
            if pairs:
                cl = np.array([p[0] for p in pairs])
                cm = np.array([p[1] for p in pairs])
                coh = coherence(sub.adj, cl, cm, len(per_mention))
                # one candidate may serve several mentions; keep its best coherence
                best = np.zeros(len(sub.nodes))
                np.maximum.at(best, cl, coh)
                score = best + auth  # authority (sums to 1) only breaks ties
        elif self.s.algorithm == "ranker":
            score = np.zeros(len(sub.nodes))  # the model scores every pair; HITS runs in _features
        elif self.s.algorithm in ("prior", "hybrid"):
            score, _ = hits(sub.adj, self.s.hits_iterations)  # authority: tie-break only
        else:
            raise ValueError(f"unknown algorithm {self.s.algorithm!r}")

        local = {int(u): k for k, u in enumerate(sub.nodes.tolist())}
        pair_score: dict[tuple[int, int], float] = {}
        if self.s.algorithm == "ranker":
            pairs, x = self._features(doc, per_mention, priors, None if fast else sub, local)
            if pairs:
                pred = self._model().predict(
                    x, prediction_type="RawFormulaVal", thread_count=predict_threads()
                )
                if self.s.second_pass:
                    x2 = np.column_stack([x, self.second_columns(pairs, len(per_mention), pred, g)])
                    pred = self._model2().predict(
                        x2, prediction_type="RawFormulaVal", thread_count=predict_threads()
                    )
                pair_score = {pr: float(v) for pr, v in zip(pairs, pred, strict=True)}
        elif self.s.algorithm in ("prior", "hybrid"):
            coh_pair: dict[tuple[int, int], float] = {}
            if self.s.algorithm == "hybrid":
                pairs = [(mi, e) for mi, cands in enumerate(per_mention) for e in cands]
                if pairs:
                    cl = np.array([local[e] for _, e in pairs])
                    cm = np.array([mi for mi, _ in pairs])
                    coh = coherence(sub.adj, cl, cm, len(per_mention))
                    norm = max(1, len(per_mention) - 1)
                    coh_pair = {pr: c / norm for pr, c in zip(pairs, coh.tolist(), strict=True)}
            for mi, cands in enumerate(per_mention):
                for e in cands:
                    p = priors.get((mi, e), 0.0)
                    if self.s.algorithm == "prior":
                        pair_score[(mi, e)] = p + 1e-6 * score[local[e]]
                    else:
                        pair_score[(mi, e)] = (
                            np.log(p + 1e-3)
                            + self.s.beta * coh_pair.get((mi, e), 0.0)
                            + 1e-6 * score[local[e]]
                        )
        t3 = time.perf_counter()

        def sc(mi: int, e: int) -> float:
            return pair_score[(mi, e)] if pair_score else float(score[local[e]])

        uris = kb.uris(seeds)
        pos = {e: k for k, e in enumerate(seeds)}
        results = []
        for mi, (m, cands) in enumerate(zip(doc.mentions, per_mention, strict=True)):
            ranked = sorted(cands, key=lambda e: (-sc(mi, e), pos[e]))
            best = ranked[0] if ranked else None
            results.append(
                Result(
                    m,
                    uris.get(best) if best is not None else None,
                    sc(mi, best) if best is not None else 0.0,
                    [(uris[e], sc(mi, e)) for e in ranked],
                )
            )
        trace = Trace(
            g.version,
            len(seeds),
            len(sub.nodes),
            int(sub.adj.nnz),
            (t1 - t0) * 1e3,
            (t2 - t1) * 1e3,
            (t3 - t2) * 1e3,
        )
        return results, trace
