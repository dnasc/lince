# Spike: why config D transfers poorly to KORE50 and Reuters-128

Question (#216): why does config D score 57.80 on KORE50 and 79.97 on Reuters-128 against 92.06
on testa, and which feature groups carry AIDA-specific signal?
Answer: on Reuters-128 the gap is mostly recall: 10.66 of its 20.03 error points are golds that
never reach the ranker (1.11 on testa), and once the gold is scored D ranks it nearly as well as
on testa (10.5% ranking errors against 6.9%). KORE50 loses on both: 17.02 points of recall and a
ranking error rate of 30.3%. No feature group carries most of the shift. The clearest one is
`gnn_coh` on KORE50's short documents: it alone decides 28 of 71 ranking errors, and the
document-level features of KORE50's golds sit 1-2 sd away from testa's. Missing NER tags explain
almost nothing: testa with every tag hidden loses 0.32 points.
Status: done, no training, 2026-12-16. Follow-ups: #237, #238.

## Setup

- Models: config D seeds 0 and 1, `data/kb/ranker_combo_D_s0.cbm` and `_s1.cbm`, as in
  [2026-12-16-config-d-errors](../reviews/2026-12-16-config-d-errors/report.md) (#213).
- Corpora: AIDA testa (4695 in-KB mentions, scored with its tags and with every tag hidden),
  KORE50 (141), Reuters-128 (619). Not testb: this analysis chooses what to work on next.
- Inputs: the #213 dump (`bench/error_split.py collect`, in the main checkout's
  `.tmp/w11-213/dump`, not tracked) for error categories and scores; the ranker feature tables of
  the feature cache for SHAP values and feature shift.
- Code: `bench/ood_shift.py`; its statistics are tested on synthetic rows in
  `tests/test_ood_shift.py`. Commands, from a worktree with the main checkout as data root:

```
LINCE_DATA_ROOT=<main checkout> uv run python bench/ood_shift.py features \
    --model data/kb/ranker_combo_D_s0.cbm --corpora testa,kore50,reuters128,testa_notags \
    --dump .tmp/w11-213/dump --out <worktree>/.tmp/ood_shift
LINCE_DATA_ROOT=<main checkout> uv run python bench/ood_shift.py report <worktree>/.tmp/ood_shift \
    --models data/kb/ranker_combo_D_s0.cbm,data/kb/ranker_combo_D_s1.cbm \
    --dump .tmp/w11-213/dump --corpora testa,kore50,reuters128,testa_notags
```

`features` takes the KB lock itself and asserts that each model's argmax over the tables gives
the dump's correct counts (testa 4313 / 4332, KORE50 83 / 80, Reuters-128 493 / 497); it ran in
under a minute once it had the lock (three tables from the cache, testa extracted, then
`testa_notags`). `report` needs no KB. Its full output is
[bench/results/ood_shift/report.md](../../bench/results/ood_shift/report.md); the tables below
are taken from it.

## Measured

### Where the errors are

Recall = the dump's `no_candidate` + `pruned` categories; ranking = every other error. Points are
over in-KB mentions, mean of the two seeds.

| corpus | accuracy | recall errors | recall pt | ranking errors | ranking pt | ranking error rate, gold scored |
|---|---|---|---|---|---|---|
| testa | 92.06 | 52 | 1.11 | 320.5 | 6.83 | 6.9% (of 4643) |
| KORE50 | 57.80 | 24 | 17.02 | 35.5 | 25.18 | 30.3% (of 117) |
| Reuters-128 | 79.97 | 66 | 10.66 | 58 | 9.37 | 10.5% (of 553) |

"Gold scored" counts the mentions whose gold is among the ranker's rows (the positives of the
feature table). Reuters-128's recall misses (58 no candidate, 8 pruned, the same for both seeds)
are mostly not names a ranker could see: offset artefacts of the corpus ("NorandaNoranda's",
"MoodyMoody's Investors Service Inc"), typos ("Western Digtial Corp", "Ashai Shimbun"), tickers
("GECL.L", "DD", "ASH"), golds annotated as a successor company ("Texacos" -> Chevron), and 19 of
the 58 ending in a company suffix ("J.P. Morgan and Co Inc", "Reuters Holdings Plc"; counted by
regex on the dump, `.tmp/w12-216/suffix.py`, not tracked). KORE50's 24 are single first names
and surnames ("Steve" -> Steve Jobs, "Allen" -> Paul Allen, "Munich" -> FC Bayern Munich), 10 of
them cut by the stage-1 pruner at ranks 12-24.

### Confidence of the errors

"Confident" = a top score at least the median top score of that seed's correct testa links.

| corpus, seed | errors scored | median top, correct | median top, errors | confident errors | margin >= 1 |
|---|---|---|---|---|---|
| testa 0 | 382 | 5.97 | 3.94 | 3.1% | 54.2% |
| testa 1 | 363 | 6.62 | 4.34 | 3.3% | 57.9% |
| KORE50 0 | 58 | 3.32 | 1.73 | 0.0% | 43.1% |
| KORE50 1 | 61 | 3.26 | 1.64 | 0.0% | 39.3% |
| Reuters-128 0 | 86 | 4.79 | 2.43 | 0.0% | 52.3% |
| Reuters-128 1 | 82 | 5.34 | 2.78 | 1.2% | 52.4% |

D is not confidently wrong out of domain: no KORE50 error and one Reuters-128 error reach testa's
median confidence. Its correct OOD links also score lower (KORE50 median 3.3 against 6.0-6.6),
so a score threshold set on testa does not carry over, as #213 found for a gate.

### Feature-group importance (share of mean |SHAP|, mean of the seeds)

| group | testa | KORE50 | Reuters-128 | testa, no tags | KORE50 - testa | Reuters-128 - testa |
|---|---|---|---|---|---|---|
| prior | 27.3 | 25.8 | 27.6 | 28.5 | -1.5 | +0.3 |
| gnn_coh | 17.9 | 22.4 | 18.2 | 18.5 | +4.4 | +0.3 |
| gnn_sim | 9.6 | 10.1 | 11.0 | 9.7 | +0.5 | +1.4 |
| csr_coherence | 7.4 | 8.1 | 7.7 | 7.6 | +0.7 | +0.3 |
| mention | 6.9 | 4.5 | 4.1 | 3.5 | -2.3 | -2.8 |
| ppr | 6.6 | 6.8 | 7.0 | 6.8 | +0.2 | +0.4 |
| pagerank | 6.0 | 5.1 | 5.6 | 6.2 | -1.0 | -0.4 |
| types | 5.2 | 4.3 | 5.6 | 5.7 | -0.9 | +0.4 |
| popularity | 4.4 | 3.2 | 3.8 | 4.5 | -1.1 | -0.5 |
| kge | 3.2 | 3.9 | 4.0 | 3.4 | +0.6 | +0.7 |
| team | 2.4 | 2.4 | 1.9 | 2.5 | -0.0 | -0.5 |
| dense | 1.7 | 1.9 | 1.9 | 1.7 | +0.2 | +0.2 |
| string | 1.3 | 1.5 | 1.4 | 1.2 | +0.2 | +0.2 |

The importance profile barely moves: every group but `gnn_coh` on KORE50 and `mention` stays
within 1.5 points. The `mention` drop is the NER tag: KORE50 and Reuters-128 carry none, and
testa with its tags hidden shows the same drop (-3.3).

### Which groups decide the errors

Pairwise SHAP: for a ranking error, the group's SHAP on the wrong top row minus on the gold row;
for a correct link, on the gold minus the runner-up. A group "decides" a pair when its difference
alone is larger than the score gap. Counts summed over the two seeds; "push" is the mean
difference over ranking errors (positive: towards the wrong row).

| group | testa err / ok (of 641 / 6863) | push | KORE50 err / ok (of 71 / 157) | push | Reuters-128 err / ok (of 116 / 736) | push |
|---|---|---|---|---|---|---|
| prior | 294 / 504 | +1.28 | 21 / 28 | +0.93 | 33 / 127 | +1.09 |
| gnn_coh | 80 / 378 | -0.43 | 28 / 21 | +0.48 | 20 / 41 | +0.35 |
| gnn_sim | 26 / 119 | -0.20 | 1 / 3 | -0.04 | 3 / 22 | -0.26 |
| csr_coherence | 38 / 91 | +0.05 | 6 / 2 | +0.02 | 6 / 4 | +0.19 |
| pagerank | 107 / 58 | +0.38 | 1 / 3 | +0.15 | 8 / 4 | +0.03 |
| popularity | 80 / 54 | +0.27 | 0 / 3 | +0.10 | 13 / 1 | +0.08 |
| ppr | 48 / 45 | +0.18 | 6 / 6 | -0.05 | 9 / 26 | +0.20 |
| types | 36 / 53 | +0.10 | 1 / 1 | +0.02 | 0 / 17 | +0.12 |
| team | 21 / 84 | -0.15 | 1 / 2 | +0.00 | 2 / 9 | +0.02 |

(`mention`, `kge`, `dense`, `string` and `hits` decide at most 6 OOD errors each; full table in
the report.) On testa `gnn_coh` pushes errors towards the gold (-0.43) and keeps 378 correct
links for 80 errors. On KORE50 it pushes towards the wrong row (+0.48) and decides more errors
(28) than correct links (21); on Reuters-128 it still keeps more than it breaks (41 / 20). That
matches `experiments/ablation_d`: removing `gnn` raises KORE50 by +3.19 and lowers Reuters-128 by
-2.58. The prior decides the most errors everywhere, a share that does not grow out of domain.

### Shift of the gold rows' features against testa (standardised mean difference)

| feature | group | KORE50 | Reuters-128 | testa, no tags |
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

KORE50's golds have less collective support (`ppr`, `gnn_coh_w`, `kge_coh_w`) in documents with
fewer mentions, and a lower prior. Reuters-128's
golds differ less, mostly in fewer mentions per document and lower `coherence`.

### Missing NER tags

testa scored with every tag hidden (`testa_notags`, tag dropout 1.0): 91.69 / 91.80 against
91.86 / 92.27, a loss of 0.32 points (mean). D was trained with tag dropout 0.3, and the tag-free
input costs it little; it does not explain an OOD gap of 12 or 34 points.

## Guessed

- About 19 of Reuters-128's 58 no-candidate golds might be recovered by a lookup retry without
  the company suffix, at most about 3 points on Reuters-128 and next to nothing on AIDA, whose
  mentions rarely carry "Inc" or "Plc". Whether the stripped names reach the gold is
  `unverified`; #238 measures it before building anything.
- Training on short windows of AIDA documents could teach the ranker how far to trust collective
  signals in a thin context, which is KORE50's case; a share of the 28 `gnn_coh`-decided KORE50
  errors is the most it could fix. #237 tests it with a rule fixed beforehand.
- KORE50's first-name and surname mentions ("Steve", "Allen") need context the features do not
  hold; neither follow-up touches the 24 recall misses there.

## Decisions asked

None for the owner. Follow-up issues: #237 (train on short windows of AIDA train documents), #238
(lookup retry without company suffixes). Not filed: tag-free training or selection, since hiding
every testa tag costs 0.32 points.
