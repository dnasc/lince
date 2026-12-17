## In-KB accuracy of the feature tables

| corpus | seed | in-KB | correct | accuracy | gold scored | wrong, gold scored |
|---|---|---|---|---|---|---|
| testa | 0 | 4695 | 4313 | 91.86 | 4643 | 7.1% |
| testa | 1 | 4695 | 4332 | 92.27 | 4643 | 6.7% |
| kore50 | 0 | 141 | 83 | 58.87 | 117 | 29.1% |
| kore50 | 1 | 141 | 80 | 56.74 | 117 | 31.6% |
| reuters128 | 0 | 619 | 493 | 79.64 | 553 | 10.8% |
| reuters128 | 1 | 619 | 497 | 80.29 | 553 | 10.1% |
| testa_notags | 0 | 4695 | 4305 | 91.69 | 4643 | 7.3% |
| testa_notags | 1 | 4695 | 4310 | 91.80 | 4643 | 7.2% |

## Recall misses (no candidate, pruned; company suffix = `\b(?:Inc|Incs|Corp|Corps|Co|Plc|PLC|PLCs|Ltd)\.?$` on the no-candidate surfaces)

| corpus | no candidate | pruned | pruned s1 ranks | suffix |
|---|---|---|---|---|
| testa | 42 | 10 | 11-30 | 0 |
| kore50 | 14 | 10 | 12-24 | 0 |
| reuters128 | 58 | 8 | 12-31 | 17 |

No-candidate surfaces ending in a company suffix:

- testa: 
- kore50: 
- reuters128: Eskey Inc; J.P. Stevens and Co Inc; General Electric Co Plc; MoodyMoody's Investors Service Inc; Standard and PoorStandard and Poor's Corp; Alex. Brown and Sons Inc; Moodys Investors Service Inc; The Readers Digest Association Inc; Dillon Read and Co Inc; Duponts Conoco Incs; Photographic Sciences Corp; Stifel, Nicolaus and Co Inc; Investment Technologies Inc; J.P. Morgan and Co Inc; Dillon, Read and Co Inc; Reuters Holdings Plc; Western Digtial Corp

## Error split (dump categories; recall = no_candidate + pruned)

| corpus | seed | in-KB | correct | recall | ranking | recall share |
|---|---|---|---|---|---|---|
| testa | 0 | 4695 | 4313 | 52 | 330 | 13.6% |
| testa | 1 | 4695 | 4332 | 52 | 311 | 14.3% |
| kore50 | 0 | 141 | 83 | 24 | 34 | 41.4% |
| kore50 | 1 | 141 | 80 | 24 | 37 | 39.3% |
| reuters128 | 0 | 619 | 493 | 66 | 60 | 52.4% |
| reuters128 | 1 | 619 | 497 | 66 | 56 | 54.1% |

## Confidence (top score; 'confident' = at least the median top score of correct testa links of the same seed)

| corpus | seed | errors scored | median top, correct | median top, errors | confident errors | errors with margin >= 1 |
|---|---|---|---|---|---|---|
| testa | 0 | 382 | 5.97 | 3.94 | 3.1% | 54.2% |
| testa | 1 | 363 | 6.62 | 4.34 | 3.3% | 57.9% |
| kore50 | 0 | 58 | 3.32 | 1.73 | 0.0% | 43.1% |
| kore50 | 1 | 61 | 3.26 | 1.64 | 0.0% | 39.3% |
| reuters128 | 0 | 86 | 4.79 | 2.43 | 0.0% | 52.3% |
| reuters128 | 1 | 82 | 5.34 | 2.78 | 1.2% | 52.4% |

## Share of mean |SHAP| per group (mean of the seeds)

| group | testa | kore50 | reuters128 | testa_notags | kore50 - testa | reuters128 - testa | testa_notags - testa |
|---|---|---|---|---|---|---|---|
| prior | 27.3 | 25.8 | 27.6 | 28.5 | -1.5 | +0.3 | +1.2 |
| gnn_coh | 17.9 | 22.4 | 18.2 | 18.5 | +4.4 | +0.3 | +0.5 |
| gnn_sim | 9.6 | 10.1 | 11.0 | 9.7 | +0.5 | +1.4 | +0.1 |
| csr_coherence | 7.4 | 8.1 | 7.7 | 7.6 | +0.7 | +0.3 | +0.2 |
| mention | 6.9 | 4.5 | 4.1 | 3.5 | -2.3 | -2.8 | -3.3 |
| ppr | 6.6 | 6.8 | 7.0 | 6.8 | +0.2 | +0.4 | +0.3 |
| pagerank | 6.0 | 5.1 | 5.6 | 6.2 | -1.0 | -0.4 | +0.2 |
| types | 5.2 | 4.3 | 5.6 | 5.7 | -0.9 | +0.4 | +0.5 |
| popularity | 4.4 | 3.2 | 3.8 | 4.5 | -1.1 | -0.5 | +0.1 |
| kge | 3.2 | 3.9 | 4.0 | 3.4 | +0.6 | +0.7 | +0.2 |
| team | 2.4 | 2.4 | 1.9 | 2.5 | -0.0 | -0.5 | +0.1 |
| dense | 1.7 | 1.9 | 1.9 | 1.7 | +0.2 | +0.2 | +0.0 |
| string | 1.3 | 1.5 | 1.4 | 1.2 | +0.2 | +0.2 | -0.1 |
| hits | 0.0 | 0.0 | 0.0 | 0.0 | +0.0 | +0.0 | +0.0 |

## Decisive groups (sum over seeds): errors the group alone puts the wrong row above the gold / correct links it alone keeps above the runner-up; mean SHAP push to the wrong row over ranking errors

| group | testa err/ok (of 641/6863) | testa push | kore50 err/ok (of 71/157) | kore50 push | reuters128 err/ok (of 116/736) | reuters128 push | testa_notags err/ok (of 671/6833) | testa_notags push |
|---|---|---|---|---|---|---|---|---|
| prior | 294 / 504 | +1.28 | 21 / 28 | +0.93 | 33 / 127 | +1.09 | 304 / 636 | +0.96 |
| gnn_coh | 80 / 378 | -0.43 | 28 / 21 | +0.48 | 20 / 41 | +0.35 | 138 / 620 | -0.08 |
| gnn_sim | 26 / 119 | -0.20 | 1 / 3 | -0.04 | 3 / 22 | -0.26 | 31 / 152 | -0.13 |
| csr_coherence | 38 / 91 | +0.05 | 6 / 2 | +0.02 | 6 / 4 | +0.19 | 55 / 91 | +0.08 |
| mention | 63 / 80 | +0.21 | 0 / 0 | -0.05 | 2 / 10 | +0.01 | 16 / 45 | -0.04 |
| ppr | 48 / 45 | +0.18 | 6 / 6 | -0.05 | 9 / 26 | +0.20 | 73 / 56 | +0.18 |
| pagerank | 107 / 58 | +0.38 | 1 / 3 | +0.15 | 8 / 4 | +0.03 | 129 / 79 | +0.28 |
| types | 36 / 53 | +0.10 | 1 / 1 | +0.02 | 0 / 17 | +0.12 | 74 / 63 | +0.08 |
| popularity | 80 / 54 | +0.27 | 0 / 3 | +0.10 | 13 / 1 | +0.08 | 103 / 64 | +0.18 |
| kge | 21 / 48 | -0.02 | 6 / 3 | +0.09 | 5 / 24 | +0.05 | 51 / 57 | +0.05 |
| team | 21 / 84 | -0.15 | 1 / 2 | +0.00 | 2 / 9 | +0.02 | 24 / 132 | -0.08 |
| dense | 9 / 16 | +0.00 | 0 / 0 | -0.03 | 1 / 7 | -0.01 | 7 / 17 | -0.01 |
| string | 15 / 10 | +0.06 | 1 / 0 | +0.09 | 0 / 11 | -0.12 | 17 / 14 | +0.03 |
| hits | 0 / 0 | +0.00 | 0 / 0 | +0.00 | 0 / 0 | +0.00 | 0 / 0 | +0.00 |

## Gold-row feature shift against testa (standardised mean difference)

| feature | group | kore50 SMD | reuters128 SMD | testa_notags SMD |
|---|---|---|---|---|
| type_match | mention | -4.35 | -4.35 | -4.35 |
| mention_tag | mention | -3.13 | -3.13 | -3.13 |
| ppr | ppr | -1.93 | -0.28 | -0.00 |
| gnn_coh_w | gnn_coh | -1.82 | +0.23 | +0.00 |
| n_mentions | mention | -1.17 | -0.92 | +0.00 |
| doc_digits | team | -1.05 | -0.78 | +0.00 |
| prior | prior | -0.89 | +0.28 | +0.00 |
| kge_coh_w | kge | -0.86 | +0.40 | +0.00 |
| coherence | csr_coherence | +0.20 | -0.85 | +0.00 |
| doc_sportiness | team | -0.41 | -0.81 | -0.00 |
| src_dense | dense | +0.80 | -0.07 | +0.00 |
| cand_is_team | team | -0.44 | -0.75 | +0.00 |
