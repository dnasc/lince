import math

import numpy as np
import scipy.sparse as sp

from lince.graph.csr import GraphVersion
from lince.graph.signals import GraphAux, mw_relatedness, pagerank_global, ppr_mass


def aux_of(g: GraphVersion) -> GraphAux:
    rev = g.base.T.tocsr()
    rev.sort_indices()
    return GraphAux(
        np.zeros(g.n, np.float32), rev.indptr.astype(np.int64), rev.indices.astype(np.int32), {}
    )


def tiny():
    # in(0) = {1,2,3}, in(4) = {1,2}, in(6) = {5,7}, 8 nodes
    src = [1, 2, 3, 1, 2, 5, 7]
    dst = [0, 0, 0, 4, 4, 6, 6]
    return GraphVersion.from_edges(np.array(src), np.array(dst), 8)


def test_milne_witten_known_values():
    aux = aux_of(tiny())
    rel = mw_relatedness(aux, np.array([0, 4, 6]), np.array([0, 4, 6]))
    want = 1 - (math.log(3) - math.log(2)) / (math.log(8) - math.log(2))
    assert rel[0, 1] == rel[1, 0] and abs(rel[0, 1] - want) < 1e-6
    assert rel[0, 2] == 0 and rel[1, 2] == 0  # disjoint in-links
    assert np.allclose(np.diag(rel), 1.0)
    assert mw_relatedness(aux, np.array([2]), np.array([0]))[0, 0] == 0  # no in-links


def test_milne_witten_hub_path_matches_sparse_path():
    aux = aux_of(tiny())
    ents = np.array([0, 4, 6, 3])
    a = mw_relatedness(aux, ents, ents, hub_cap=100)
    b = mw_relatedness(
        aux, ents, ents, hub_cap=2
    )  # entity 0 (in-degree 3) goes through the binary search
    c = mw_relatedness(aux, ents, ents, hub_cap=1)  # everything with in-degree >= 2 is a hub
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(a, c)


def test_ppr_matches_closed_form_and_excludes_far_nodes():
    # path 0 - 1 - 2 - 3, node 4 isolated
    g = GraphVersion.from_edges(np.array([0, 1, 2]), np.array([1, 2, 3]), 5)
    aux = aux_of(g)
    cands = np.array([0, 1, 3, 4])
    restart = np.zeros((4, 1))
    restart[0, 0] = 1.0  # restart at node 0
    x = ppr_mass(g, aux, cands, restart, max_out_degree=None, iters=200)[:, 0]
    # reference on the whole path graph (neighbourhood of the candidates covers it: 2 is a neighbour of 1 and 3)
    a = np.zeros((5, 5))
    for u, v in [(0, 1), (1, 2), (2, 3)]:
        a[u, v] = a[v, u] = 1
    p = a / np.maximum(a.sum(1, keepdims=True), 1)
    r = np.zeros(5)
    r[0] = 1
    ref = 0.15 * np.linalg.solve(np.eye(5) - 0.85 * p.T, r)
    np.testing.assert_allclose(x, ref[cands], atol=1e-8)
    assert x[1] > x[2] > 0 and x[3] == 0  # decays with distance, isolated node gets nothing


def test_ppr_hub_cap_blocks_expansion():
    # hub 0 links to 1..6; candidates 1 and 2 are connected only through it
    g = GraphVersion.from_edges(np.zeros(6, dtype=int), np.arange(1, 7), 7)
    aux = aux_of(g)
    restart = np.array([[1.0], [0.0]])
    assert ppr_mass(g, aux, np.array([1, 2]), restart, max_out_degree=None)[1, 0] > 0
    assert (
        ppr_mass(g, aux, np.array([1, 2]), restart, max_out_degree=2)[1, 0] == 0
    )  # hub not expanded


def test_pagerank_global():
    cyc = sp.csr_matrix((np.ones(3), ([0, 1, 2], [1, 2, 0])), shape=(3, 3))
    pr, _ = pagerank_global(cyc)
    np.testing.assert_allclose(pr, 1 / 3, atol=1e-6)
    star = sp.csr_matrix((np.ones(3), ([1, 2, 3], [0, 0, 0])), shape=(4, 4))  # 0 is a dangling sink
    pr, _ = pagerank_global(star)
    assert abs(pr.sum() - 1) < 1e-6 and pr[0] > 2 * pr[1] and abs(pr[1] - pr[2]) < 1e-9


def test_type_coherence_shares_class_through_profile():
    from lince.graph.signals import TypeProfile, type_coherence

    # classes: 0 = "basketball team", 1 = "baseball team", 2 = "city"; entities 0 Bulls, 1 White Sox, 2 Lakers, 3 Chicago(city)
    rows = [[0], [1], [0], [2]]
    indptr = np.cumsum([0] + [len(r) for r in rows])
    indices = np.array([c for r in rows for c in r])
    tp = TypeProfile(indptr, indices, 3)
    assert tp.idf[0] > 0
    # mention 0: Bulls / White Sox / Chicago(city); mention 1: Lakers only
    ent = np.array([0, 1, 3, 2])
    cm = np.array([0, 0, 0, 1])
    w = np.array([0.4, 0.4, 0.2, 1.0])
    coh, top = type_coherence(tp, ent, cm, w, 2, [(0, 3), (3, 4)])
    assert coh[0] > 0.99 and coh[1] == 0 and coh[2] == 0  # only the basketball team matches Lakers
    assert top[0] > 0.99 and top[1] == 0
    assert (
        0 < coh[3] < 0.5 and top[3] > 0.99
    )  # soft profile of mention 0 is diluted, its top-1 (Bulls) matches
