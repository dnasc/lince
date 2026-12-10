# Spike: does a ranker retrained on wider stage-1 lists beat config D?

Question (#81): does config D's ranker, retrained on stage-1 lists of 20 or 30 candidates, win under the accuracy protocol?
Answer: no. Mean testa is 91.97 at 10, 91.77 at 20 and 91.58 at 30, so the rule chooses `prune_k` 10 and the default stays.
Wider lists raise KORE50 by 3.8 and 5.2 points and cost 32% and 63% more stage-2 time per document (medians).
Status: done, 2026-12-10, commit `7036ab3` (experiment run).

## Setup

- Motivation: D's prune keeps 10 candidates per mention and cuts 10 KORE50 golds ranked 12-24 by stage 1
  (`docs/reviews/2026-12-09-kore50-errors/report.md`).
- Config: D (`data/kb/ranker_combo_D_s0.cbm` settings: stage-1 model `data/kb/prune_potion.cbm`, 52 columns,
  graph mode `fast`). Only `prune_k` changes: 10 (control), 20, 30.
- Experiment: `lince experiment experiments/prune_width.yaml`. Train on AIDA train (tag dropout 0.3), early
  stop on testa, seeds 0, 1, 2. CatBoost YetiRank, 1500 iterations, depth 6, learning rate 0.05, od_wait 100.
- Rule, written into the YAML before the run: the best mean testa over seeds wins; a smaller `prune_k` is
  preferred when its mean is within one seed sd of the best.
- Outputs in `experiments/prune_width/`:
  - `results.md`, `results.json`: the runner.
  - `table_stats.json`: `bench/prune_width.py stats`, table sizes from the feature cache.
  - `pruned_golds.json`: `bench/prune_width.py refit --error-split <bench/error_split.py collect output>/kore50.jsonl.gz`.
  - `latency.json`: `bench/prune_width.py latency` over the `bench/rust_perf.py` runs it names.

### Checks

- **prune_k reaches the training lists.** `prune_k` is not one of the cache's sliceable fields (`SLICE_FIELDS`
  in `src/lince/features/cache.py`), so it is part of the cache key. The dry run puts each value in its own
  extraction group (`4970f6ceac`, `5986246795`, `a72b734cb1`; pinned in `tests/test_config.py`).
  `FeatureStore._extract` calls `Disambiguator.features`, which prunes to `prune_k` before the stage-2 columns.
  The train table has 158,911, 287,736 and 386,381 rows (`table_stats.json`).
- **A slice of a wide table would not be the same.** On testb, every row of the `prune_k` 10 table is also in
  the 20 and 30 tables, but 23 of the 52 columns change value on those shared rows (`table_stats.json`, "testb
  rows shared with prune_k 10"): ranks, gaps, `n_candidates`, coherence, kge and gnn coherence, PPR, team
  share. Each value needs its own extraction, and that is what the runner does.
- **The control reproduces D.** Its per-seed correct counts equal `bench/results/combo/eval.json` D@0, D@1 and
  D@2 on all four corpora. `bench/prune_width.py refit` asserts it: testa 4313 / 4332 / 4309, testb
  3972 / 3994 / 3970, KORE50 83 / 80 / 82, Reuters128 493 / 497 / 487.
- **The refits are the runner's fits.** `bench/prune_width.py refit` refits every model from the cached tables
  and exits non-zero unless it gets the runner's correct counts on every split. It got them for all 9 models.

## Measured

In-KB accuracy in points, mean ± sample sd over 3 seeds (`results.md`). testa chooses. The other columns are
reported at the chosen setting, `prune_k` 10. The 20 and 30 rows of those columns are exploratory and were
not used to choose. Latency is the median of three rounds (`latency.json`).

| prune_k | testa (select) | testb | KORE50 | Reuters128 | stage-2 ms/doc | total ms/doc |
|---|---|---|---|---|---|---|
| **10 (chosen)** | **91.97 ± 0.26** | **90.02 ± 0.30** | **57.92 ± 1.08** | **79.54 ± 0.81** | 6.98 | 10.04 |
| 20 | 91.77 ± 0.17 | 90.37 ± 0.18 | 61.70 ± 1.23 | 79.05 ± 0.57 | 9.23 | 12.03 |
| 30 | 91.58 ± 0.11 | 90.21 ± 0.12 | 63.12 ± 0.71 | 79.59 ± 0.80 | 11.40 | 14.02 |

- **Choice.** `prune_k` 10 has the best mean testa; 20 is 0.20 below it and 30 is 0.39 below it. The best
  value is also the smallest, so the tie-break does not apply. testa at 30 is lower for every seed:
  4303 / 4294 / 4302 against 4313 / 4332 / 4309.
- **testa recall and accuracy.** The testa mentions whose gold reaches the ranker go from 4643 to 4649 and
  4653 of 4695. Negatives go from 35,941 to 68,987 and 94,683 (`table_stats.json`, testa at tag dropout 0).
  Correct counts fall (above).
- **The 10 pruned KORE50 golds** (`pruned_golds.json`).
  - At `prune_k` 20, 7 of the 10 reach the ranker. 2 are linked under all three seeds: Steve → Steve Jobs,
    Meijer → Erik Meijer.
  - At `prune_k` 30, all 10 reach the ranker. Steve, John (John Lasseter) and Meijer are linked under all three
    seeds, and Eva (Eva Perón) under seeds 0 and 2.
- **Where the KORE50 gain comes from at 30.** Mean correct goes from 81.7 to 89.0, +7.3 mentions. The pruned
  golds account for 3.7 of them. The other 3.7 are a net change on the KORE50 mentions D already had
  candidates for: 6.7 gained and 3.0 lost per seed on average, against the same seed's D (`pruned_golds.json`,
  `other_kore50_gained` / `other_kore50_lost`).
- **Latency.** Rust engine on AIDA testb (231 docs), one thread, cold-cache profile. Command:
  `bench/rust_perf.py --model .tmp/prune_width/models/D_pk<k>_s0.cbm --prune-k <k> --threads 1 --profile --no-parity`.
  - Three rounds, run in the orders 10-20-30, 30-20-10 and 10-30-20.
  - Stage 2 is `s2_features` + `s2_coherence` + `s2_kge` + `s2_other_cols` + `s2_gbdt`. `s2_other_cols` holds
    the PageRank/PPR, GNN and type groups.
  - Stage 2 per round, in ms/doc: 8.02 / 6.98 / 6.67 at 10, 9.67 / 9.23 / 8.92 at 20, 11.40 / 26.34 / 11.09
    at 30.
  - Paired against 10 in the same round: +21 / +32 / +34% at 20, and +42 / +66% at 30. The 30 figure leaves
    out round 2, which ran while other jobs loaded the machine (16 docs/s against about 70).
  - Stage 1 (`s1_prune_gbdt`) is 0.61-0.74 ms/doc at 10, 0.60-0.66 at 20 and 0.30-0.41 at 30.
  - On testb, the mentions with fewer candidates than `prune_k` are 1809, 2307 and 3616 of 5252
    (`table_stats.json`, `mentions_below_prune_k`).

## Compute

- Extraction and training: one KB process, 288 s wall for the full run, peak RSS 5.4 GB.
  - Each `prune_k` extracts six tables in about 50 s.
  - Each CatBoost fit takes 10-40 s.
  - These figures come from the run log, which is not in the repo. The committed `results.md` is a later
    re-run on the committed code that read every table and fit from the cache (`hit` 18, `extract` 0).
- `bench/prune_width.py refit`: about 4 minutes, no KB.
- Latency: 9 `rust_perf.py` runs of about 1.5 minutes each.
- Re-extracting the tables took minutes, not the hours the issue expected.

## Guessed (not measured)

- **Why testa falls at 20 and 30.** Two explanations compete, and neither was tested:
  - Longer lists may be a harder ranking problem: 2.6 times as many testa negatives for 10 more golds. D does
    see proxies of the stage-1 order (prior, prior_rank, dense_sim, dense_rank, string_sim, the `src_*`
    flags), but not the stage-1 score itself.
  - The list-relative columns change meaning with `prune_k`: `n_candidates`, the ranks, the gaps and the
    coherence features are computed over the kept list. These are among the 23 columns that shift on shared
    rows. A ranker trained at 30 learns them on a different distribution, so testa can move even for mentions
    whose top candidates did not change.
- **Why stage 1 is cheaper at 30.** In the Rust engine's `Gbdt::topk_group` (`rust/lince_core/src/gbdt.rs`),
  a mention with at most `prune_k` candidates returns before any tree is evaluated. At 30, 69% of testb
  mentions have fewer than 30 candidates, against 34% below 10 at 10. Early exit (`prune_early_exit`) may also
  stop sooner when only a few rows must be cut. Both are likely causes; the per-path share was not measured.
- KORE50 and testb improve at 20 and 30 while testa falls. That pattern alone does not justify a wider
  default, because neither KORE50 nor testb is a selection split.

## Decisions asked

- None. The rule chooses `prune_k` 10, the shipped default, so `docs/decisions.md` is unchanged.

## Follow-up issues

- #85: the stage-1 score or rank as a ranker column.
