"""``KnowledgeBase.pinned``: one request's view of a KB version."""

from __future__ import annotations

import duckdb
import numpy as np

from lince.graph.csr import GraphVersion
from lince.index.memindex import MemIndex
from lince.kb.store import KnowledgeBase


class PinnedKB(KnowledgeBase):
    """``KnowledgeBase.pinned``: the KB's methods over one fixed (graph, index) pair.

    Not initialised as a KB: attributes it does not set itself (connection, config, locks, caches)
    are the KB's, so it opens nothing and holds nothing beyond the two references."""

    def __init__(self, kb: KnowledgeBase, graph: GraphVersion, index: MemIndex | None) -> None:  # pyright: ignore[reportMissingSuperCall]
        self._kb = kb
        self._state = (graph, index)

    def __getattr__(self, name: str):
        return getattr(self._kb, name)

    @property
    def con(self) -> duckdb.DuckDBPyConnection:
        return self._kb.con

    def pinned(self, graph: GraphVersion | None = None) -> KnowledgeBase:
        g, idx = self._state
        return self if graph is None or graph is g else PinnedKB(self._kb, graph, idx)

    def in_degree(self, graph: GraphVersion | None = None) -> np.ndarray:
        return self._kb.in_degree(graph or self.graph)

    def coarse_types(self) -> np.ndarray:
        return self._kb.coarse_types()

    def release_connection(self) -> None:
        self._kb.release_connection()
