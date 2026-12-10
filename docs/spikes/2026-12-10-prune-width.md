# Spike: does a ranker retrained on wider stage-1 lists beat config D?

Question (#81): config D's stage-1 prune keeps 10 candidates per mention and cuts 10 KORE50 golds
(ranks 12-24, docs/reviews/2026-12-09-kore50-errors). Does retraining D's ranker on lists of 20 or
30 win under the accuracy protocol? Answer: no. testa falls as the list grows (91.97, 91.77, 91.58),
so the rule chooses `prune_k` 10 and the default stays. The wider lists do help KORE50 (+3.8 and
+5.2 points) and cost 32% and 63% more stage-2 time per document. Status: done, 2026-12-10,
commit `7036ab3`.

## Setup

- Config: D (`data/kb/ranker_combo_D_s0.cbm` settings: stage-1 model `data/kb/prune_potion.cbm`,
  52 columns, graph mode `fast`). Only `prune_k` changes: 10 (control), 20, 30.
- Experiment: `experiments/prune_width.yaml`, run with `lince experiment experiments/prune_width.yaml`.
  Train on AIDA train (tag dropout 0.3), early stop on testa, seeds 0, 1, 2. CatBoost YetiRank,
  1500 iterations, depth 6, learning rate 0.05, od_wait 100.
- Rule, written into the YAML before the run: the best mean testa over seeds wins; a smaller
  `prune_k` is preferred when its mean is within one seed sd of the best.
- Results: `experiments/prune_width/results.md` and `results.json` (runner),
  `pruned_golds.json` (`bench/prune_width.py`), `latency.json` (`bench/rust_perf.py`).

### Checks

- **prune_k reaches the training lists.** `prune_k` is not one of the cache's sliceable fields
  (`SLICE_FIELDS` in `src/lince/features/cache.py`), so it is part of the cache key, and the dry
  run puts each value in its own extraction group (`4970f6ceac`, `5986246795`, `a72b734cb1`).
  `FeatureStore._extract` calls `Disambiguator.features`, which prunes to `prune_k` before the
  stage-2 columns. The train table grows from 158,911 to 287,736 and 386,381 rows
  (`.tmp/prune_width.log`).
- **A slice of a wide table would not be the same.** On testb, every row of the `prune_k` 10 table
  is also in the 30 table, but 23 of the 52 columns differ on those shared rows: ranks, gaps,
  `n_candidates`, coherence, kge/gnn coherence, PPR, team share. Each value needs its own
  extraction, and that is what the runner does.
- **The control reproduces D.** The per-seed correct counts equal `bench/results/combo/eval.json`
  for D@0, D@1 and D@2 on all four corpora: testa 4313 / 4332 / 4309, testb 3972 / 3994 / 3970,
  KORE50 83 / 80 / 82, Reuters128 493 / 497 / 487. The control was run on its own first and
  checked before the wider variants were trained.
- **The refits are the runner's fits.** `bench/prune_width.py` refits every model from the cached
  tables and exits non-zero unless it gets the runner's correct counts on every split. It got them
  for all 9 models.

## Measured

In-KB accuracy in points, mean ± sample sd over 3 seeds (`experiments/prune_width/results.md`).
testa chooses. The other columns are reported at the chosen setting, `prune_k` 10. The 20 and 30
rows of those columns are exploratory and were not used to choose.

| prune_k | testa (select) | testb | KORE50 | Reuters128 | stage-2 ms/doc | total ms/doc |
|---|---|---|---|---|---|---|
| **10 (chosen)** | **91.97 ± 0.26** | **90.02 ± 0.30** | **57.92 ± 1.08** | **79.54 ± 0.81** | 6.98 | 10.04 |
| 20 | 91.77 ± 0.17 | 90.37 ± 0.18 | 61.70 ± 1.23 | 79.05 ± 0.57 | 9.23 | 12.03 |
| 30 | 91.58 ± 0.11 | 90.21 ± 0.12 | 63.12 ± 0.71 | 79.59 ± 0.80 | 11.40 | 14.02 |

- **Choice.** `prune_k` 10 has the best mean testa. 20 is 0.20 below it and 30 is 0.39 below it.
  The tie-break never applies, because the best value is also the smallest. 30's loss is 1.5 times
  the control's seed sd (0.26), and testa is lower for every seed (4303 / 4294 / 4302 against
  4313 / 4332 / 4309).
- **testa loses although its recall goes up.** The golds that reach the ranker on testa rise from
  4643 to 4649 and 4653 of 4695 (table positives at tag dropout 0), but the ranker gets fewer of
  them right.
- **The 10 pruned KORE50 golds** (`experiments/prune_width/pruned_golds.json`).
  - `prune_k` 20: 7 of the 10 reach the ranker and 2 are linked (Steve → Steve Jobs, Meijer → Erik
    Meijer), the same 2 for all three seeds.
  - `prune_k` 30: all 10 reach the ranker and 3 or 4 are linked. Steve, John (John Lasseter) and
    Meijer are linked for all three seeds; Eva (Eva Perón) for seeds 0 and 2.
  - On KORE50, mean correct goes from 81.7 to 89.0 at 30, a gain of 7.3 mentions. Of these, 3.7 are
    pruned golds and the other 3.7 are mentions whose gold D already scored.
- **Latency.** Rust engine (`bench/rust_perf.py --model .tmp/prune_width/models/D_pk<k>_s0.cbm
  --prune-k <k> --threads 1 --profile --no-parity`) on AIDA testb, 231 docs, one thread, cold-cache
  profile, median of three rounds run in different orders.
  - Stage 2 is `s2_features` + `s2_coherence` + `s2_kge` + `s2_other_cols` + `s2_gbdt`;
    `s2_other_cols` holds the PageRank/PPR, GNN and type groups.
  - Per round, stage 2 was 8.02 / 6.98 / 6.67 ms at 10, 9.67 / 9.23 / 8.92 at 20, and
    11.40 / 26.34 / 11.09 at 30. The 26.34 ran while other jobs loaded the machine (16 docs/s
    instead of about 70).
  - Stage 1 does not grow with `prune_k`: 0.3 to 0.7 ms/doc in every run (lower at 30).

## Compute

- Extraction and training: one KB process, 288 s wall for the full run, peak RSS 5.4 GB.
  - Each `prune_k` extracts six tables in about 50 s.
  - Each of the 9 CatBoost fits takes 10-40 s.
  - The control ran first on its own (107 s, peak RSS 3.9 GB).
- The refits in `bench/prune_width.py` take about 4 minutes and do not load the KB.
- Latency: 9 `rust_perf.py` runs of about 1.5 minutes each.
- The table re-extraction was minutes, not the hours the issue expected. `results.md` shows the
  last re-run on the committed code, which read every table and fit from the cache
  (`hit` 18, `extract` 0).

## Guessed (not measured)

- The testa loss at 20 and 30 looks like a harder ranking problem: 2.6 times as many negatives
  on testa (94,683 against 35,941) for 10 more golds. The stage-1 score is not a ranker column, so the ranker cannot tell
  a candidate that stage 1 ranked 25th from one it ranked 2nd. Adding the stage-1 score or rank as a
  column might keep the KORE50 recall without the testa loss. Not tried.
- KORE50 and testb improve at 20 and 30 while testa falls. That pattern alone does not justify
  a wider default, because testb and KORE50 are not selection splits.

## Decisions asked

- None. The rule chooses `prune_k` 10, the shipped default, so `docs/decisions.md` is unchanged.
