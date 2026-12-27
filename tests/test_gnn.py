import numpy as np
import pytest

from lince.artefacts.gnn import (
    GROUPS,
    HOP_DIM,
    SELF_DIM,
    GnnIndex,
    build_group_adjacency,
    export_context_tower,
    gnn_columns,
    make_model,
    propagate,
    rel_group,
    return_coefficient,
)

G = len(GROUPS)


def tiny():
    # 0-1 (type), 1-2 (geo), 2-3 (geo), 0-3 (other); node 4 isolated
    h = np.array([0, 1, 2, 0])
    t = np.array([1, 2, 3, 3])
    g = np.array([0, 1, 1, G - 1])
    return build_group_adjacency(h, t, g, 5), h, t, g


def test_rel_group():
    assert rel_group("P31") == 0 and rel_group("P17") == 1 and rel_group("P54") == 2
    assert rel_group("P641") == 3 and rel_group("P9999") == G - 1


def test_adjacency_is_row_normalised_and_symmetric_in_support():
    adj, *_ = tiny()
    geo = adj[1].toarray()
    assert np.allclose(geo.sum(1), [0, 1, 1, 1, 0])  # rows with edges sum to 1, others 0
    assert np.allclose(geo > 0, (geo > 0).T)  # both directions
    assert geo[2, 1] == pytest.approx(0.5) and geo[2, 3] == pytest.approx(0.5)


def test_propagate_matches_dense_and_two_hops():
    adj, *_ = tiny()
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 4)).astype(np.float16)
    out = np.zeros((5, 4), dtype=np.float16)
    propagate(adj[1], x, out, chunk=2)  # several chunks
    ref = adj[1].toarray() @ x.astype(np.float32)
    assert np.allclose(out, ref, atol=2e-3)
    out2 = np.zeros_like(out)
    propagate(adj[1], out, out2, chunk=3)
    assert np.allclose(
        out2, adj[1].toarray() @ (adj[1].toarray() @ x.astype(np.float32)), atol=5e-3
    )
    assert np.allclose(out[4], 0)  # isolated node: nothing to aggregate


def test_return_coefficient_is_the_self_share_of_two_hops():
    adj, *_ = tiny()
    a = adj[1].toarray()
    c = return_coefficient(adj[1])
    assert np.allclose(c, np.diag(a @ a))
    # removing x_i from the input changes A(AX)_i by exactly c_i * x_i
    x = np.random.default_rng(1).normal(size=(5, 3))
    full = a @ (a @ x)
    x2 = x.copy()
    x2[2] = 0
    assert np.allclose((full - a @ (a @ x2))[2], c[2] * x[2])


def test_model_forward_and_group_dropout():
    torch = pytest.importorskip("torch")
    m = make_model(n_types=7, head_sizes={"country": 3}, width=16, hidden=32, dim=8, ctx_in=12)
    m.eval()
    b = 4
    xs = torch.randn(b, SELF_DIM)
    hx = torch.randn(b, G * 2, HOP_DIM)
    keep = torch.ones(b, G)
    u, z = m.embed(xs, hx, keep)
    assert z.shape == (b, 8) and torch.allclose(z.norm(dim=1), torch.ones(b), atol=1e-5)
    assert m.type_head(u).shape == (b, 7) and m.heads["country"](u).shape == (b, 3)
    drop = keep.clone()
    drop[:, 1] = 0
    # a dropped group's input has no influence
    hx2 = hx.clone()
    hx2[:, 2:4] = torch.randn(b, 2, HOP_DIM)
    assert torch.allclose(m.embed(xs, hx, drop)[1], m.embed(xs, hx2, drop)[1], atol=1e-6)
    assert not torch.allclose(m.embed(xs, hx, keep)[1], m.embed(xs, hx2, keep)[1], atol=1e-4)
    assert m.context(torch.randn(b, 12)).shape == (b, 8)


def test_numpy_context_tower_matches_torch(tmp_path):
    torch = pytest.importorskip("torch")
    m = make_model(n_types=3, head_sizes={}, width=8, hidden=16, dim=6, ctx_in=10)
    m.eval()
    export_context_tower(m, tmp_path / "tower.npz")
    z = np.load(tmp_path / "tower.npz")
    idx = GnnIndex(np.zeros((1, 6), np.float16), np.zeros(1, bool), {k: z[k] for k in z.files}, {})
    x = np.random.default_rng(0).normal(size=(5, 10)).astype(np.float32)
    assert np.allclose(
        idx.context_vectors(x), m.context(torch.from_numpy(x)).detach().numpy(), atol=1e-4
    )


def test_gnn_columns():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(6, 4)).astype(np.float32)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    has = np.array([1, 1, 1, 1, 1, 0], bool)
    idx = GnnIndex(z.astype(np.float16), has, {}, {})
    ctx = z[[0, 2]].copy()  # mention 0's context equals entity 0, mention 1's entity 2
    cm = np.array([0, 0, 1, 1, 1])
    ent = np.array([0, 1, 2, 3, 5])
    groups = [(0, 2), (2, 5)]
    c = gnn_columns(idx, ctx, cm, ent, np.full(5, 0.5), groups, 2)
    assert (
        c["gnn_sim"][0] == pytest.approx(1.0, abs=1e-2)
        and c["gnn_rank"][0] == 0
        and c["gnn_gap"][0] == 0
    )
    assert c["gnn_sim"][4] == -1.0  # no vector
    assert c["gnn_rank"][2] == 0 and c["gnn_gap"][2] == pytest.approx(0, abs=1e-2)
    assert set(c) == {"gnn_sim", "gnn_rank", "gnn_gap", "gnn_coh", "gnn_coh_w", "gnn_coh_gap"}
    one = gnn_columns(idx, ctx[:1], cm[:2], ent[:2], np.full(2, 0.5), [(0, 2)], 1)
    assert np.all(one["gnn_coh"] == 0)


def test_propagate_matches_pyg_mean_aggregation():
    torch = pytest.importorskip("torch")
    pyg = pytest.importorskip("torch_geometric.nn")
    adj, h, t, g = tiny()
    m = g == 1
    ei = torch.tensor(
        np.stack([np.concatenate([h[m], t[m]]), np.concatenate([t[m], h[m]])]), dtype=torch.long
    )  # src, dst
    x = np.random.default_rng(2).normal(size=(5, 4)).astype(np.float32)
    ref = pyg.SimpleConv(aggr="mean")(torch.from_numpy(x), ei).numpy()
    out = np.zeros_like(x)
    propagate(adj[1], x, out)
    assert np.allclose(out, ref, atol=1e-5)
