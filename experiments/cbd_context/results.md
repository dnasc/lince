# Experiment cbd_context

Lexical CBD context (#43, from the MAG spike #37): BM25 of the document's other mentions against each candidate's description + out-neighbour labels (data/kb/cbd, scripts/build_cbd.py), on top of config D and in place of the dense context. Decision rule fixed on #43 before the run: keep only if mean testa(+cbd) - mean testa(base) >= 0.5 points and the worst +cbd seed beats the best base seed on testa.

commit `db21b75` | config `e90606e5a5bef7c3` | 2026-12-15T16:48:16-0300 | seeds [0, 1, 2] | 6982s | feature cache {'hit': 0, 'extract': 6, 'sliced': 0}

Train: `train` (tag dropout 0.3). **Select**: `testa` (early stopping and model choice; scored here with the tags as given). **Report**: `testb`, `kore50`, `reuters128` (scored once after the configuration is fixed, never used to choose).
CatBoost {"iterations": 1500, "depth": 6, "learning_rate": 0.05, "loss": "YetiRank", "od_wait": 100, "threads": 8}. Cells: in-KB accuracy in points, mean ± sample sd over 3 seeds, (Δ vs base).

| variant | #feat | testa (select) | testb (report) | kore50 (report) | reuters128 (report) | OOD pooled (report) |
|---|---|---|---|---|---|---|
| base | 52 | 91.97 ± 0.26 | 90.02 ± 0.30 | 57.92 ± 1.08 | 79.54 ± 0.81 | 75.53 ± 0.57 |
| +cbd | 55 | 91.93 ± 0.09 (-0.04) | 90.34 ± 0.19 (+0.32) | 59.34 ± 1.08 (+1.42) | 79.11 ± 0.73 (-0.43) | 75.44 ± 0.68 (-0.09) |
| -dense | 47 | 92.33 ± 0.14 (+0.35) | 90.38 ± 0.11 (+0.36) | 59.10 ± 0.41 (+1.18) | 79.81 ± 0.98 (+0.27) | 75.96 ± 0.77 (+0.44) |
| -dense +cbd | 50 | 91.80 ± 0.21 (-0.17) | 90.17 ± 0.30 (+0.15) | 58.87 ± 0.71 (+0.95) | 79.11 ± 0.37 (-0.43) | 75.35 ± 0.42 (-0.18) |

AIDA numbers here use the KB's prior `pem`; on the shared Wikidata5M KB that is ReFinED's, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

Columns removed relative to base:
- +cbd: -0, +3 (cbd_bm25, cbd_gap, cbd_rank)
- -dense: -5 (dense_gap, dense_rank, dense_sim, has_description, src_dense)
- -dense +cbd: -5 (dense_gap, dense_rank, dense_sim, has_description, src_dense), +3 (cbd_bm25, cbd_gap, cbd_rank)
