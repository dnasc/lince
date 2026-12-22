"""The classic graph stage on hand-checked examples from its behaviour specification (#281)."""

import math

import numpy as np
import pytest
import scipy.sparse as sp

from lince.core.settings import Settings
from lince.graph.csr import GraphVersion, bfs_subgraph, build_csr, coherence, hits, pagerank
from lince.ranking.classic import classic_scores


def _graph(edges, n):
    s, d = zip(*edges, strict=True)
    return GraphVersion.from_edges(np.array(s), np.array(d), n)


def _edges(sub):
    return sorted(zip(*[x.tolist() for x in sub.adj.nonzero()], strict=True))


EXAMPLE = [(1, 5), (1, 3), (2, 5), (3, 4), (5, 6), (6, 1), (7, 1)]


def test_subgraph_expands_out_edges_up_to_depth():
    sub = bfs_subgraph(_graph(EXAMPLE, 8), np.array([3, 1, 3]), 2)
    assert sub.nodes.tolist() == [3, 1, 5, 4, 6]
    assert sub.level.tolist() == [0, 0, 1, 1, 2]
    # 6 -> 1 is left out: node 6 sits at the maximum depth and is never expanded
    assert _edges(sub) == [(0, 3), (1, 0), (1, 2), (2, 4)]
    assert sub.adj.nnz == 4


def test_hub_cap_drops_every_edge_of_a_node_above_it():
    sub = bfs_subgraph(_graph(EXAMPLE, 8), np.array([3, 1, 3]), 2, 1)
    assert sub.nodes.tolist() == [3, 1, 4]
    assert sub.level.tolist() == [0, 0, 1]
    assert _edges(sub) == [(0, 2)]


def test_a_node_at_the_cap_keeps_its_edges():
    sub = bfs_subgraph(_graph(EXAMPLE, 8), np.array([1]), 1, 2)
    assert sub.nodes.tolist() == [1, 3, 5]


def test_depth_zero_is_the_seeds_alone():
    sub = bfs_subgraph(_graph(EXAMPLE, 8), np.array([3, 1, 3]), 0)
    assert sub.nodes.tolist() == [3, 1]
    assert sub.level.tolist() == [0, 0]
    assert sub.adj.shape == (2, 2) and sub.adj.nnz == 0


TRIANGLE = build_csr(np.array([0, 0, 1]), np.array([1, 2, 2]), 3)


def test_hits_updates_simultaneously_with_l1_norm():
    a, h = hits(TRIANGLE, 1)
    np.testing.assert_allclose(a, [0, 1 / 3, 2 / 3])
    np.testing.assert_allclose(h, [2 / 3, 1 / 3, 0])
    a, h = hits(TRIANGLE, 2)
    np.testing.assert_allclose(a, [0, 0.4, 0.6])
    np.testing.assert_allclose(h, [0.6, 0.4, 0])


def test_hits_without_iterations_is_all_ones():
    a, h = hits(TRIANGLE, 0)
    assert a.tolist() == h.tolist() == [1.0, 1.0, 1.0]


def test_hits_leaves_the_callers_matrix_alone():
    m = sp.csr_matrix(
        (np.ones(3, dtype=np.float32), np.array([2, 1, 2]), np.array([0, 2, 3, 3])), shape=(3, 3)
    )
    assert not m.has_sorted_indices
    hits(m, 2)
    assert m.indices.tolist() == [2, 1, 2]


CHAIN = build_csr(np.array([0]), np.array([1]), 2)  # node 1 is dangling


def test_pagerank_spreads_dangling_mass_and_normalises():
    # one update: w = 0.5 / 2; new = 0.85 * (S + w) + 0.15 / 2; it sums to 1
    assert pagerank(CHAIN, max_iterations=1).tolist() == [0.28750000000000003, 0.7125]


def test_pagerank_stops_at_the_first_distance_under_the_threshold():
    # distances 0.425, ~0.18, ~0.077: the third update is the last
    third = pagerank(CHAIN, max_iterations=3, threshold=0.0)
    fourth = pagerank(CHAIN, max_iterations=4, threshold=0.0)
    assert pagerank(CHAIN).tolist() == third.tolist() != fourth.tolist()
    assert third.tolist() == [0.3394296875000001, 0.6605703125]


def test_pagerank_uses_the_single_precision_reciprocal():
    star = build_csr(np.zeros(3, dtype=int), np.array([1, 2, 3]), 4)
    r = float(np.float32(1) / np.float32(3))
    w = 0.75 / 4
    new = [0.85 * w + 0.15 / 4] + [0.85 * (0.25 * r + w) + 0.15 / 4] * 3
    total = np.sum(np.array(new))
    assert pagerank(star, max_iterations=1).tolist() == (np.array(new) / total).tolist()


def test_pagerank_of_nothing_is_empty():
    assert pagerank(build_csr(np.array([], int), np.array([], int), 0)).shape == (0,)


# mentions 0, 1, 2; candidate 11 serves mentions 0 and 1
DOC_EDGES = [(10, 20), (20, 30), (11, 30), (40, 10)]
PER_MENTION = [[10, 11], [20, 11], [30]]
PRIORS = {(0, 10): 0.6, (0, 11): 0.4, (1, 20): 0.9, (2, 30): 1.0}


def _scores(algorithm, **kw):
    g = _graph(DOC_EDGES, 50)
    sub = bfs_subgraph(g, np.array([10, 11, 20, 30]), 2)
    s = Settings(algorithm=algorithm, **kw)
    local = {e: k for k, e in enumerate(sub.nodes.tolist())}
    return classic_scores(s, sub, PER_MENTION, PRIORS), sub, local


def test_classic_hits_scores_each_candidate_by_authority():
    got, sub, local = _scores("hits")
    auth, _ = hits(sub.adj, 20)
    assert got == {(i, e): float(auth[local[e]]) for i, c in enumerate(PER_MENTION) for e in c}
    assert got[(0, 11)] == got[(1, 11)] == 0.0  # nothing points at 11
    assert got[(2, 30)] > got[(1, 20)] > 0


def test_classic_pagerank_scores_each_candidate_by_local_pagerank():
    got, sub, local = _scores("pagerank")
    pr = pagerank(sub.adj)
    assert got == {(i, e): float(pr[local[e]]) for i, c in enumerate(PER_MENTION) for e in c}


def test_classic_coherence_counts_other_mentions_within_two_hops():
    got, sub, local = _scores("coherence")
    auth, _ = hits(sub.adj, 20)
    # 10 reaches 20 (mention 1) and 30 (mention 2); 11 reaches 30 directly and 20 through 30;
    # 20 reaches 10, 11 and 30; 30 reaches 20 and 11
    count = {10: 2, 11: 2, 20: 2, 30: 2}
    assert got == {
        (i, e): count[e] + float(auth[local[e]]) for i, c in enumerate(PER_MENTION) for e in c
    }


@pytest.mark.parametrize("seed", range(200))
def test_a_shared_candidate_has_one_coherence_count(seed):
    """A candidate reaches itself in two hops, so each of its mentions sees the others: the
    coherence algorithm's maximum over mentions is then the count under any one of them. If this
    ever fails, the maximum starts to matter and needs a test of its own."""
    r = np.random.default_rng(seed)
    n = int(r.integers(3, 25))
    m = int(r.integers(0, 3 * n))
    adj = build_csr(r.integers(0, n, m), r.integers(0, n, m), n)
    per_mention = [sorted(set(r.integers(0, n, 4).tolist())) for _ in range(int(r.integers(2, 6)))]
    pairs = [(i, e) for i, c in enumerate(per_mention) for e in c]
    c = coherence(
        adj, np.array([e for _, e in pairs]), np.array([i for i, _ in pairs]), len(per_mention)
    )
    counts: dict[int, set[float]] = {}
    for (_, e), v in zip(pairs, c.tolist(), strict=True):
        counts.setdefault(e, set()).add(v)
    assert all(len(v) == 1 for v in counts.values())


def test_classic_prior_breaks_ties_by_authority():
    got, sub, local = _scores("prior")
    auth, _ = hits(sub.adj, 20)
    assert auth[local[20]] > 0
    assert got[(1, 20)] == 0.9 + 1e-6 * float(auth[local[20]])
    assert got[(1, 11)] == 0.0 + 1e-6 * float(auth[local[11]])


def test_classic_hybrid_adds_scaled_coherence_to_the_log_prior():
    got, sub, local = _scores("hybrid", beta=2.0)
    auth, _ = hits(sub.adj, 20)
    assert auth[local[20]] > 0
    assert got[(1, 20)] == (math.log(0.9 + 1e-3) + 2.0 * (2 / 2)) + 1e-6 * float(auth[local[20]])
    assert got[(1, 11)] == (math.log(1e-3) + 2.0 * (2 / 2)) + 1e-6 * float(auth[local[11]])


def test_classic_scores_refuses_an_unknown_algorithm():
    with pytest.raises(ValueError, match="unknown algorithm 'ranker'"):
        _scores("ranker")


def test_classic_scores_without_candidates_is_empty():
    sub = bfs_subgraph(_graph(DOC_EDGES, 50), np.array([], dtype=np.int64), 2)
    assert classic_scores(Settings(), sub, [[]], {}) == {}
