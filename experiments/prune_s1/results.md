# Experiment prune_s1

Stage-1 score as a ranker column for config D (issue #85). prune_width (#81, docs/spikes/2026-12-10-prune-width.md) found prune_k 30 lifts KORE50 but costs 0.39 testa against prune_k 10. Each prune_k is retrained with D's 52 columns and with D plus the stage1 group (stage1_score, stage1_gap: the prune model's score of the candidate, computed on the whole pool before the cut, and its gap to the mention's best). Choice rule, fixed before the run: best mean testa over seeds; among the variants whose mean testa is within one seed sd (sample sd of the best variant) of the best, choose the simplest, in this order: base (prune_k 10, 52 columns) < prune_k=10 +stage1 < prune_k=30 < prune_k=30 +stage1.

commit `7d102dc` | config `3858f9261c80ff61` | 2026-12-10T09:00:10-0300 | seeds [0, 1, 2] | 1s | feature cache {'hit': 12, 'extract': 0, 'sliced': 0}

Train: `train` (tag dropout 0.3). **Select**: `testa` (early stopping and model choice; scored here with the tags as given). **Report**: `testb`, `kore50`, `reuters128` (scored once after the configuration is fixed, never used to choose).
CatBoost {"iterations": 1500, "depth": 6, "learning_rate": 0.05, "loss": "YetiRank", "od_wait": 100, "threads": 8}. Cells: in-KB accuracy in points, mean ± sample sd over 3 seeds, (Δ vs base).

| variant | #feat | testa (select) | testb (report) | kore50 (report) | reuters128 (report) | OOD pooled (report) |
|---|---|---|---|---|---|---|
| base | 52 | 91.97 ± 0.26 | 90.02 ± 0.30 | 57.92 ± 1.08 | 79.54 ± 0.81 | 75.53 ± 0.57 |
| prune_k=10 +stage1 | 54 | 91.78 ± 0.02 (-0.19) | 88.16 ± 0.16 (-1.86) | 57.45 ± 0.71 (-0.47) | 78.51 ± 0.58 (-1.02) | 74.61 ± 0.35 (-0.92) |
| prune_k=30 | 52 | 91.58 ± 0.11 (-0.39) | 90.21 ± 0.12 (+0.20) | 63.12 ± 0.71 (+5.20) | 79.59 ± 0.80 (+0.05) | 76.54 ± 0.76 (+1.01) |
| prune_k=30 +stage1 | 54 | 91.81 ± 0.11 (-0.16) | 88.00 ± 0.06 (-2.01) | 59.10 ± 1.48 (+1.18) | 78.24 ± 0.25 (-1.29) | 74.69 ± 0.15 (-0.83) |

AIDA numbers here use the KB's prior `pem`; on the shared Wikidata5M KB that is ReFinED's, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

Columns removed relative to base:
- prune_k=10 +stage1: -0, +2 (stage1_gap, stage1_score)
- prune_k=30: -0
- prune_k=30 +stage1: -0, +2 (stage1_gap, stage1_score)
