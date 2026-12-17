# Experiment ablation_d

Group ablation of config D (team + gnn + pr + ppr + types; bench/results/combo/summary.md): each variant removes one feature group from D's ranker input and retrains. Same candidates, features cached once.

commit `29eb866` | config `3d1ee9ba60f0f667` | 2026-12-09T11:28:02-0300 | seeds [0, 1] | 249s | feature cache {'hit': 0, 'extract': 5, 'sliced': 1}

Train: `train` (tag dropout 0.3). **Select**: `testa` (early stopping and model choice; scored here with the tags as given). **Report**: `testb`, `kore50`, `reuters128` (scored once after the configuration is fixed, never used to choose).
CatBoost {"iterations": 1500, "depth": 6, "learning_rate": 0.05, "loss": "YetiRank", "od_wait": 100, "threads": 8}. Cells: in-KB accuracy in points, mean ± sample sd over 2 seeds, (Δ vs base).

| variant | #feat | testa (select) | testb (report) | kore50 (report) | reuters128 (report) | OOD pooled (report) |
|---|---|---|---|---|---|---|
| base | 52 | 92.07 ± 0.29 | 90.11 ± 0.35 | 57.80 ± 1.50 | 79.97 ± 0.46 | 75.86 ± 0.09 |
| -graph | 38 | 91.15 ± 0.47 (-0.92) | 85.32 ± 0.16 (-4.80) | 51.77 ± 2.01 (-6.03) | 78.27 ± 0.11 (-1.70) | 73.36 ± 0.47 (-2.50) |
| -gnn | 46 | 92.30 ± 0.29 (+0.23) | 88.91 ± 0.26 (-1.20) | 60.99 ± 1.00 (+3.19) | 77.38 ± 0.46 (-2.58) | 74.34 ± 0.19 (-1.51) |
| -types | 44 | 92.02 ± 0.17 (-0.04) | 90.11 ± 0.26 (+0.00) | 59.57 ± 2.01 (+1.77) | 78.11 ± 0.34 (-1.86) | 74.67 ± 0.09 (-1.18) |
| -team | 48 | 91.84 ± 0.00 (-0.22) | 90.14 ± 0.03 (+0.02) | 58.16 ± 1.00 (+0.35) | 78.59 ± 1.03 (-1.37) | 74.80 ± 0.65 (-1.05) |
| -coref | 52 | = base (no-op) | = base (no-op) | = base (no-op) | = base (no-op) | = base (no-op) |
| -doc_context | 52 | = base (no-op) | = base (no-op) | = base (no-op) | = base (no-op) | = base (no-op) |

AIDA numbers here use the KB's prior `pem`; on the shared Wikidata5M KB that is ReFinED's, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

No-op variants (identical to base, not run): -coref, -doc_context.

Columns removed relative to base:
- -graph: -14 (coherence, coherence_gap, gnn_coh, gnn_coh_gap, gnn_coh_w, hits_auth, kge_coh, kge_coh_w, kge_gap, local_pagerank, log_pagerank, pagerank_rank, ppr, ppr_gap)
- -gnn: -6 (gnn_coh, gnn_coh_gap, gnn_coh_w, gnn_gap, gnn_rank, gnn_sim)
- -types: -8 (type_cos, type_cos_gap, type_ll, type_ll_gap, type_max, type_mean, type_n, type_sum)
- -team: -4 (cand_is_team, doc_digits, doc_sportiness, mention_team_share)
