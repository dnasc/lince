"""The classic profile's graph stage: scores from a document's subgraph, without a trained model."""

from __future__ import annotations

import math

import numpy as np

from lince.core.settings import Settings
from lince.graph.csr import Subgraph, coherence, hits, pagerank

CLASSIC_ALGORITHMS = ("hits", "pagerank", "coherence", "prior", "hybrid")


def classic_scores(
    s: Settings, sub: Subgraph, per_mention: list[list[int]], priors: dict[tuple[int, int], float]
) -> dict[tuple[int, int], float]:
    """The score of every (mention index, candidate id) pair under ``s.algorithm``."""
    if s.algorithm not in CLASSIC_ALGORITHMS:
        raise ValueError(f"unknown algorithm {s.algorithm!r}")
    pairs = [(i, e) for i, cands in enumerate(per_mention) for e in cands]
    if not pairs:
        return {}
    local = {int(e): k for k, e in enumerate(sub.nodes.tolist())}
    if s.algorithm == "pagerank":
        pr = pagerank(sub.adj)
        return {(i, e): float(pr[local[e]]) for i, e in pairs}
    auth, _ = hits(sub.adj, s.hits_iterations)
    if s.algorithm == "hits":
        return {(i, e): float(auth[local[e]]) for i, e in pairs}
    if s.algorithm == "prior":
        return {(i, e): priors.get((i, e), 0.0) + 1e-6 * float(auth[local[e]]) for i, e in pairs}
    m = len(per_mention)
    c = coherence(
        sub.adj,
        np.array([local[e] for _, e in pairs], dtype=np.int64),
        np.array([i for i, _ in pairs], dtype=np.int64),
        m,
    )
    if s.algorithm == "coherence":
        best: dict[int, float] = {}
        for (_, e), v in zip(pairs, c.tolist(), strict=True):
            best[e] = max(best.get(e, v), v)
        return {(i, e): best[e] + float(auth[local[e]]) for i, e in pairs}
    denom = max(1, m - 1)
    return {
        (i, e): (math.log(priors.get((i, e), 0.0) + 1e-3) + s.beta * (v / denom))
        + 1e-6 * float(auth[local[e]])
        for (i, e), v in zip(pairs, c.tolist(), strict=True)
    }
