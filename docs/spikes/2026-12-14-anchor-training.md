# Spike: Wikipedia anchor mentions as extra ranker training data

Question: does adding Wikipedia anchor mentions to AIDA train improve config D's ranker (issue #4)?
Answer: no. With 18k or 180k anchors the ranker loses about 0.5 points on testa, so the selection
rule keeps the base; testb moves the same way (-0.3). Status: done, null-to-negative, not adopted.
Date 2026-12-14.

## Setup

- Code: branch `exp/anchor-training` (base `70085ac`); the run is
  `lince experiment experiments/anchor_training.yaml`, results in
  `experiments/anchor_training/results.md` and `results.json`.
- Model: config D (`data/kb/ranker_combo_D_s0.cbm` settings, 52 columns), YetiRank, 1500
  iterations, depth 6, learning rate 0.05, od_wait 100, tag dropout 0.3, seeds 0 and 1.
- New experiment key `extra_train` (`docs/experiments.md`): the anchor rows are appended to the
  AIDA train rows of one variant. Candidates, columns, early stopping (testa) and scoring are the
  base's. No feature column, `Settings` field or serving path changes, so Python/Rust parity is
  untouched.
- Data: the six BLINK Wikipedia pretraining shards already in `data/raw/blink_wiki/` (2,700,000
  rows; no download). One row is one linked mention in a window of its paragraph. The rows are
  shuffled across paragraphs: in two shards (900,000 rows), 893,406 de-marked texts are distinct
  and 887,528 occur once, so a paragraph cannot be rebuilt and each anchor is a one-mention
  document with no NER tag. Corpora:

  ```
  uv run --with lmdb python -I scripts/prepare_anchor_corpus.py \
      data/raw/blink_wiki/train-000{00,03,07,10,13,17}-of-00020.parquet \
      --kb data/kb/wd5m.duckdb --wiki-lmdb .tmp/refined-data/wikipedia_data/qcode_to_wiki.lmdb \
      --sizes 18000,180000 --out .tmp/anchors
  ```

  Title to Q-id through ReFinED's `qcode_to_wiki.lmdb` (4,778,974 titles map to KB entities);
  only mentions that start with an upper-case letter (about 75% of the rows in shard 0), at most
  50 per entity, seed 0. 18,000 anchors over 14,704 entities, 180,000 over 109,658
  (`.tmp/anchors/anchors_stats.json`, not tracked). Peak RSS 3.6 GB, 17 s.
- Protocol and selection rule posted on the issue before the run
  (https://github.com/dnasc/lince/issues/4#issuecomment-7717512549): a variant replaces the base
  only if its mean testa is at least 0.30 points above the base's; testb, KORE50 and Reuters-128
  are scored once per configuration and not used to choose.

## Results

Extraction (log of the run): AIDA train 158,911 rows (18,151 in-KB mentions); anchors 18k
87,847 rows (17,760 mentions with the gold among the candidates, 98.7%), 39 s; anchors 180k
842,707 rows (177,282, 98.5%), 355 s. Whole run 702 s, peak RSS 5.3 GB.

In-KB accuracy (points) per seed, from `experiments/anchor_training/results.json`:

| variant | train rows | seed | best it | testa | testb | kore50 | reuters128 |
|---|---|---|---|---|---|---|---|
| base | 158,911 | 0 | 314 | 91.86 | 89.86 | 58.87 | 79.64 |
| base | 158,911 | 1 | 652 | 92.27 | 90.36 | 56.74 | 80.29 |
| anchors_18k | 246,758 | 0 | 281 | 91.42 | 89.62 | 59.57 | 79.64 |
| anchors_18k | 246,758 | 1 | 258 | 91.61 | 89.89 | 60.99 | 78.84 |
| anchors_180k | 1,001,618 | 0 | 755 | 91.61 | 89.80 | 61.70 | 79.64 |
| anchors_180k | 1,001,618 | 1 | 478 | 91.50 | 89.77 | 62.41 | 80.29 |

Means (± sample sd): base testa 92.07 ± 0.29, testb 90.11 ± 0.35 (the same as
`experiments/ablation_d`); anchors_18k testa 91.51 ± 0.14 (-0.55), testb 89.75 ± 0.19 (-0.36);
anchors_180k testa 91.55 ± 0.08 (-0.51), testb 89.79 ± 0.02 (-0.33).

## Measured

1. Neither variant passes the rule: both are about 0.5 points below the base on testa (24 to 26
   of 4,695 mentions on the mean). The base stays.
2. testb, scored once per configuration, agrees in sign: -0.36 and -0.33.
3. KORE50 rises (+2.48 and +4.26 points, that is +3.5 and +6 of 141 mentions) and Reuters-128 is
   flat or lower (-0.73, +0.00). These are report splits: they were not used to choose and do not
   change the decision.
4. Ten times more anchors cost 9x the extraction of the 1x corpus (355 s against 39 s) and 5 to
   13x the base's fit time, and change testa by +0.04 over the 1x corpus.

## Guessed (not measured)

- The anchors are one-mention documents, so the 14 columns of the `graph` group (coherence, HITS,
  PageRank, PPR, GNN and KGE coherence) carry no signal on their rows, while that group is what
  config D gains most from (-4.8 testb without the graph group, `experiments/ablation_d`). The
  extra rows push the trees toward local features that AIDA's own rows already cover.
- Anchor gold sits among the candidates 98.5% of the time (measured); that it is mostly the
  prior's top candidate, so the rows add few hard cases, is `unverified`.
- The KORE50 gain matches KORE50's design (ambiguous short sentences, little context), the
  setting the anchor rows resemble; with 141 mentions it is a hypothesis, not a result.

## Decisions asked

Recorded in `docs/decisions.md`, 2026-12-14, "Wikipedia anchor mentions are not added to the
ranker's training data". The `extra_train` key stays for a future corpus with whole documents.
