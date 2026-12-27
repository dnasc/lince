import numpy as np
import pytest

from lince.graph.csr import GraphVersion, bfs_subgraph, build_csr, global_pagerank, hits, pagerank


def random_edges(rng, n, m):
    return rng.integers(0, n, m), rng.integers(0, n, m)


def test_hits_without_edges_is_zero_not_nan():
    a, h = hits(build_csr(np.array([], int), np.array([], int), 3))
    assert np.all(a == 0) and np.all(h == 0)


def test_pagerank_sums_to_one():
    rng = np.random.default_rng(1)
    s, d = random_edges(rng, 50, 120)
    pr = pagerank(build_csr(s, d, 50))
    assert pr.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("seed", range(8))
def test_delta_equals_rebuild(seed):
    """Random add/remove sequences: base + delta must equal a CSR rebuilt from scratch."""
    rng = np.random.default_rng(seed)
    n = 200
    s, d = random_edges(rng, n, 800)
    truth = set(zip(s.tolist(), d.tolist()))
    g = GraphVersion.from_edges(s, d, n)
    n_now = n
    for _step in range(6):
        n_now += int(rng.integers(0, 5))  # new entities appear (append-only ids)
        existing = list(truth)
        rem = [existing[i] for i in rng.choice(len(existing), 40, replace=False)]
        rem += [
            (int(a), int(b)) for a, b in zip(*random_edges(rng, n_now, 5))
        ]  # absent edges: no-op
        add = [(int(a), int(b)) for a, b in zip(*random_edges(rng, n_now, 40))]
        add += rem[:5]  # resurrect a few removed in the same step (removal applies first)
        g = g.apply(add=add, remove=rem, n=n_now)
        truth -= set(rem)
        truth |= set(add)

        ref_s = np.array([e[0] for e in truth])
        ref_d = np.array([e[1] for e in truth])
        ref = build_csr(ref_s, ref_d, n_now)
        assert (g.to_csr() != ref).nnz == 0
        assert g.n_edges() == len(truth)
        indptr, indices = g.csr_arrays()
        assert indptr.dtype == indices.dtype == np.int32 and len(indptr) == n_now + 1
        np.testing.assert_array_equal(indptr, ref.indptr)
        np.testing.assert_array_equal(indices, ref.indices)

        x = rng.random(n_now)
        np.testing.assert_allclose(g.matvec_operator().matvec(x), ref @ x)
        np.testing.assert_allclose(g.matvec_operator().rmatvec(x), ref.T @ x)

        seeds = rng.choice(n_now, 5, replace=False)
        a = bfs_subgraph(g, seeds, 2)
        b = bfs_subgraph(GraphVersion(ref, n_now), seeds, 2)
        assert a.nodes.tolist() == b.nodes.tolist()
        assert (a.adj != b.adj).nnz == 0

        for u, v in rem[:10]:
            assert g.has_edge(u, v) == ((u, v) in truth)

    compacted = g.compact()
    assert compacted.delta_ratio() == 0
    assert (compacted.base != g.to_csr()).nnz == 0


def test_versions_are_immutable():
    g0 = GraphVersion.from_edges(np.array([0, 1]), np.array([1, 2]), 3)
    g1 = g0.apply(add=[(2, 0)], remove=[(0, 1)])
    assert g0.has_edge(0, 1) and not g0.has_edge(2, 0)
    assert not g1.has_edge(0, 1) and g1.has_edge(2, 0)
    assert (g0.version, g1.version) == (0, 1)


def test_global_pagerank_warm_start_converges_faster():
    rng = np.random.default_rng(3)
    n = 2000
    s, d = random_edges(rng, n, 10000)
    g = GraphVersion.from_edges(s, d, n)
    pr, _it_cold = global_pagerank(g)
    g2 = g.apply(add=[(int(a), int(b)) for a, b in zip(*random_edges(rng, n, 20))])
    pr2_cold, it2_cold = global_pagerank(g2)
    pr2_warm, it2_warm = global_pagerank(g2, start=pr)
    assert it2_warm < it2_cold
    np.testing.assert_allclose(pr2_warm, pr2_cold, atol=1e-6)
