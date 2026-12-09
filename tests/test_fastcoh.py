import numpy as np
import pytest

from lince.graph.csr import GraphVersion, bfs_subgraph, coherence
from lince.graph.fastcoh import candidate_coherence


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("cap", [None, 3, 6])
@pytest.mark.parametrize("delta", [False, True])
def test_matches_bfs_coherence(seed, cap, delta):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 120))
    m = int(rng.integers(n, 5 * n))
    g = GraphVersion.from_edges(rng.integers(0, n, m), rng.integers(0, n, m), n)
    if delta:
        g = g.apply(
            add=[(int(a), int(b)) for a, b in rng.integers(0, n, (15, 2))],
            remove=[(int(a), int(b)) for a, b in zip(*g.base.nonzero())][:10],
        )
    nm = int(rng.integers(2, 8))
    k = int(rng.integers(2, 25))
    ids = rng.integers(0, n, k)  # duplicates across mentions allowed
    men = rng.integers(0, nm, k)
    seeds = np.array(list(dict.fromkeys(ids.tolist())))
    sub = bfs_subgraph(g, seeds, 2, cap)
    local = {int(u): i for i, u in enumerate(sub.nodes.tolist())}
    ref = coherence(sub.adj, np.array([local[int(i)] for i in ids]), men, nm)
    np.testing.assert_array_equal(candidate_coherence(g, ids, men, nm, cap), ref)


def test_empty():
    g = GraphVersion.from_edges(np.array([0]), np.array([1]), 3)
    assert (
        len(candidate_coherence(g, np.array([], dtype=np.int64), np.array([], dtype=int), 2, 5))
        == 0
    )
