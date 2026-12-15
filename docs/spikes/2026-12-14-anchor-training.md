# Spike: Wikipedia anchor mentions as extra ranker training data

Question: does adding Wikipedia anchor mentions to AIDA train improve config D's ranker (issue #4)?
Answer: no. With 18k or 180k anchors the ranker loses about 0.5 points on testa, so the selection
rule keeps the base; testb moves the same way (-0.3). The anchors' prior is probably in-sample
(the KB's `pem` is derived from Wikipedia links), so the answer holds for anchors as extracted
here. Status:
done, null-to-negative, not adopted. Date 2026-12-14.

## Setup

- Code: branch `test/anchor-training` (base `70085ac`); the run is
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
- Data terms: BLINK's training data is Wikipedia text (CC BY-SA); ReFinED's `qcode_to_wiki.lmdb`
  and `pem.lmdb` are derived from Wikipedia (CC BY-SA) and Wikidata (CC0), and the ReFinED data
  licence was not confirmed (`docs/spikes/2026-12-08-aida-prior-ranker.md`). Nothing is
  redistributed: the corpora stay in ignored `.tmp/`.
- Prior: the KB's `pem` table holds probabilities p(e|m) from ReFinED's `pem.lmdb`, not counts
  ("No raw counts exist in the source", `scripts/build_pem.py`; loaded by `load_pem` in
  `src/lince/kb/ingest.py`). ReFinED's `src/refined/offline_data_generation/generate_pem.py`
  (`build_pem_lookup`) adds 1 per occurrence from Wikidata labels and aliases, Wikipedia
  hyperlinks (`hyperlinks_clean` of its aligned Wikipedia dump), page titles, redirects and AIDA
  means (1 per dictionary pair), then normalises per surface form. The BLINK rows are Wikipedia
  links too, from another dump, so each anchor row's own link is probably counted in its prior.
  Not checked row by row. Whether AIDA's news mentions are counted was unverified when this was
  written. #159 could not settle it: the AIDA-means file is no longer downloadable, and `pem`
  keeps only the top 30 candidates per key. On uncapped keys every AIDA gold is a candidate,
  which fits either answer (`docs/decisions.md`, 2026-12-15).
- Protocol and selection rule posted on the issue before the run
  (https://github.com/dnasc/lince/issues/4#issuecomment-7717512549): a variant replaces the base
  only if its mean testa is at least 0.30 points above the base's; testb, KORE50 and Reuters-128
  are scored once per configuration and not used to choose.

## Results

Extraction (log of the run): AIDA train 158,911 rows (18,151 in-KB mentions); anchors 18k
87,847 rows (17,760 mentions with the gold among the candidates, 98.7%), 39 s; anchors 180k
842,707 rows (177,282, 98.5%), 355 s. Whole run 702 s, peak RSS 5.3 GB.

After the run, `results.md` and `results.json` were rewritten from the run cache at commit
`183735d` so they name the commit holding the code: their `created`, `seconds` (0.5) and
`cache` (8 hits) fields describe that rewrite, not the run. The per-run fields (accuracy,
`best_iteration`, `seconds`, `train_rows`) are the original run's, read back from the cache.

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
4. Ten times more anchors cost 9x the extraction of the 1x corpus (355 s against 39 s, run log)
   and 4.6 to 12.7x the base's fit time (`seconds` per run in `results.json`: base 10.2 and
   16.9 s, anchors_180k 129.8 and 78.1 s), and change testa by +0.04 over the 1x corpus.
5. The prior is far more often right on the anchor rows. Computed from the cached feature tables
   of the run, no KB and no new extraction:

   ```
   .venv/bin/python -I scripts/anchor_prior_stats.py \
       train=.tmp/featcache/train_9adc1a97d6462428.pkl \
       testa=.tmp/featcache/testa_e413b66c679a20de.pkl \
       testb=.tmp/featcache/testb_edc14a790d7942fc.pkl \
       anchors_18k=.tmp/featcache/anchors_18000.jsonl_9d53578b7db59d18.pkl \
       anchors_180k=.tmp/featcache/anchors_180000.jsonl_6e33555b53569461.pkl
   ```

   "Gold among candidates": the mention has a row with label 1. "Top prior": that row has the
   highest `prior` column of the mention (first row on ties). The denominator is the mentions
   with the gold among the candidates. Among them, the gold is the top-prior candidate in 75.1%
   of AIDA train (13,462 of 17,927), 70.7% of testa (3,282 of 4,643), 70.4% of testb (3,046 of
   4,325), but 90.7% of the 18k anchors (16,103 of 17,760) and 90.2% of the 180k (159,976 of
   177,282). The anchor rows reward trusting the prior more than AIDA's rows do. The gap may
   come from the domain (Wikipedia links favour an entity's dominant sense, and the
   capitalised-only filter keeps head entities) and/or from the probably in-sample prior; the
   two are not separated here.
6. Entity overlap with the test golds (same script, golds of mentions that have candidates): of
   testa's 1,638 gold entities, 440 (26.9%) are also gold in the 18k anchors and 831 (50.7%) in
   the 180k; of testb's 1,534, 438 (28.6%) and 862 (56.2%). For reference, AIDA train covers
   950 (58.0%) of testa's and 653 (42.6%) of testb's. The anchors share entities, not text, with
   the test splits.

## Guessed (not measured)

- The anchors are one-mention documents, so the 14 columns of the `graph` group (coherence, HITS,
  PageRank, PPR, GNN and KGE coherence) carry no signal on their rows, while that group is what
  config D gains most from (-4.8 testb without the graph group, `experiments/ablation_d`). The
  extra rows push the trees toward local features that AIDA's own rows already cover.
- Part of the loss comes from the prior gap (item 5): with an out-of-sample prior, or anchors
  sampled toward ambiguous mentions, the rows would carry more hard cases. Not separated here.
- The KORE50 gain matches KORE50's design (ambiguous short sentences, little context), the
  setting the anchor rows resemble; with 141 mentions it is a hypothesis, not a result.

## Decisions asked

Recorded in `docs/decisions.md`, 2026-12-14, "Wikipedia anchor mentions are not added to the
ranker's training data". The `extra_train` key stays for a future corpus with whole documents.

## Follow-up issues

- #156: re-test the MLP and attention scorers with anchor training data (the other half of #4,
  not run here).
