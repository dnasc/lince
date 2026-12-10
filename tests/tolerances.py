"""Max |Rust - Python| per feature column in the parity tests; columns not listed must agree to 1e-9."""

FLOAT_TOL = {
    "dense_sim": 1e-6,
    "dense_gap": 1e-6,
    "doc_sim": 1e-6,
    "doc_sim_gap": 1e-6,
    "dense_rank": 1.0,
    "kge_coh": 1e-6,
    "kge_coh_w": 1e-6,
    "kge_gap": 1e-6,
}

# float32 MLPs (GNN context tower, typer) and dot products summed in another order than numpy's BLAS;
# measured on AIDA testb: gnn <= 4.8e-7, type_sum 1.5e-5 (float32 sums near 100), type_ll 2.5e-5
D_TOL = FLOAT_TOL | dict.fromkeys(
    ("gnn_sim", "gnn_gap", "gnn_coh", "gnn_coh_w", "gnn_coh_gap"), 1e-6
)
D_TOL |= dict.fromkeys(("type_mean", "type_cos", "type_max", "type_cos_gap"), 1e-5)
D_TOL |= {"gnn_rank": 1.0, "type_sum": 1e-4, "type_ll": 1e-4, "type_ll_gap": 1e-4}
