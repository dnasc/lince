"""The classic profile's graph stage: scores from a document's subgraph, without a trained model."""

from __future__ import annotations

import numpy as np

from lince.core.settings import Settings
from lince.graph.csr import Subgraph, coherence, hits, pagerank

CLASSIC_ALGORITHMS = ("hits", "pagerank", "coherence", "prior", "hybrid")


def classic_scores(
    s: Settings, sub: Subgraph, per_mention: list[list[int]], priors: dict[tuple[int, int], float]
) -> dict[tuple[int, int], float]:
    """The score of every (mention index, candidate id) pair under ``s.algorithm``."""
    local = {int(u): k for k, u in enumerate(sub.nodes.tolist())}
    if s.algorithm == "pagerank":
        score = pagerank(sub.adj)
    else:
        score, _ = hits(sub.adj, s.hits_iterations)
    if s.algorithm == "coherence":
        pairs = [(local[e], mi) for mi, cands in enumerate(per_mention) for e in cands]
        if pairs:
            cl = np.array([p[0] for p in pairs])
            cm = np.array([p[1] for p in pairs])
            coh = coherence(sub.adj, cl, cm, len(per_mention))
            best = np.zeros(len(sub.nodes))
            np.maximum.at(best, cl, coh)
            score = best + score
    if s.algorithm in ("hits", "pagerank", "coherence"):
        return {
            (mi, e): float(score[local[e]]) for mi, cands in enumerate(per_mention) for e in cands
        }
    coh_pair: dict[tuple[int, int], float] = {}
    if s.algorithm == "hybrid":
        pairs = [(mi, e) for mi, cands in enumerate(per_mention) for e in cands]
        if pairs:
            cl = np.array([local[e] for _, e in pairs])
            cm = np.array([mi for mi, _ in pairs])
            coh = coherence(sub.adj, cl, cm, len(per_mention))
            norm = max(1, len(per_mention) - 1)
            coh_pair = {pr: c / norm for pr, c in zip(pairs, coh.tolist(), strict=True)}
    out: dict[tuple[int, int], float] = {}
    for mi, cands in enumerate(per_mention):
        for e in cands:
            p = priors.get((mi, e), 0.0)
            if s.algorithm == "prior":
                out[(mi, e)] = p + 1e-6 * score[local[e]]
            else:
                out[(mi, e)] = (
                    np.log(p + 1e-3) + s.beta * coh_pair.get((mi, e), 0.0) + 1e-6 * score[local[e]]
                )
    return out
