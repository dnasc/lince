# Experiment second_pass

Issue #5: feed first-pass top-1 decisions back as features (SECOND_FEATURES). Base D vs D + a second model trained on out-of-fold (5 document folds) first-stage scores; "cheap" keeps only the columns that need no graph lookup (first-pass score, gap, softmax, coarse type and team agreement with the others' top-1).

commit `b90d0f0` (dirty) | config `b8eedebf205b3a53` | 2026-12-09T14:30:34-0300 | seeds [0, 1] | 0s | feature cache {'hit': 6, 'extract': 0, 'sliced': 0}

Train: `train` (tag dropout 0.3). **Select**: `testa` (early stopping and model choice; scored here with the tags as given). **Report**: `testb`, `kore50`, `reuters128` (scored once after the configuration is fixed, never used to choose).
CatBoost {"iterations": 1500, "depth": 6, "learning_rate": 0.05, "loss": "YetiRank", "od_wait": 100, "threads": 8}. Cells: in-KB accuracy in points, mean ± sample sd over 2 seeds, (Δ vs base).

| variant | #feat | testa (select) | testb (report) | kore50 (report) | reuters128 (report) | OOD pooled (report) |
|---|---|---|---|---|---|---|
| base | 52 | 92.07 ± 0.29 | 90.11 ± 0.35 | 57.80 ± 1.50 | 79.97 ± 0.46 | 75.86 ± 0.09 |
| +second_pass | 61 | 92.94 ± 0.17 (+0.87) | 90.24 ± 0.24 (+0.12) | 57.09 ± 0.50 (-0.71) | 80.05 ± 1.49 (+0.08) | 75.79 ± 1.12 (-0.07) |
| +second_cheap | 57 | 92.67 ± 0.09 (+0.61) | 90.28 ± 0.24 (+0.17) | 56.74 ± 1.00 (-1.06) | 79.40 ± 0.11 (-0.57) | 75.20 ± 0.28 (-0.66) |

AIDA numbers here use the KB's prior `pem`; on the shared Wikidata5M KB that is ReFinED's, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

Second-stage variants (trained on out-of-fold first-stage scores):

| variant | second columns | first stage testa | first stage testb | first stage kore50 | first stage reuters128 | p50 ms/doc first | p50 ms/doc added | p90 ms/doc added |
|---|---|---|---|---|---|---|---|---|
| +second_pass | s1, s1_gap, p1, coh2, coh2_gap, kge2, kge2_gap, type_agree, team_agree | 92.07 ± 0.29 | 90.11 ± 0.35 | 57.80 ± 1.50 | 79.97 ± 0.46 | 0.30 | 0.89 | 1.91 |
| +second_cheap | s1, s1_gap, p1, type_agree, team_agree | 92.07 ± 0.29 | 90.11 ± 0.35 | 57.80 ± 1.50 | 79.97 ± 0.46 | 0.33 | 0.92 | 1.82 |

Latency: milliseconds per document on `testb` (230 documents with candidates), mean over seeds of the per-seed p50/p90: first stage = scoring the cached feature rows; added = second columns + second model. Feature extraction is not repeated (the rows are reused).

Columns removed relative to base:
- +second_pass: -0, +9 (s1, s1_gap, p1, coh2, coh2_gap, kge2, kge2_gap, type_agree, team_agree)
- +second_cheap: -0, +5 (s1, s1_gap, p1, type_agree, team_agree)
