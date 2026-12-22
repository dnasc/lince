"""The classic profile's graph stage: scores from a document's subgraph, without a trained model."""

from __future__ import annotations

from lince.core.settings import Settings
from lince.graph.csr import Subgraph

CLASSIC_ALGORITHMS = ("hits", "pagerank", "coherence", "prior", "hybrid")


def classic_scores(
    s: Settings, sub: Subgraph, per_mention: list[list[int]], priors: dict[tuple[int, int], float]
) -> dict[tuple[int, int], float]:
    """The score of every (mention index, candidate id) pair under ``s.algorithm``."""
    raise NotImplementedError("#281: clean-room implementation pending")
