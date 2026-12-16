# Experiment gated_rerank

Gated cross-encoder second stage over config D (#7). Answer: not adopted. Chosen on testa by the
rule posted before the run (https://github.com/dnasc/lince/issues/7#issuecomment-7768381321),
the gate (lowest 10% of testa by D's top score, `w` 0.5) gains +0.22 pt on testa, below the
+0.30 bar, loses 0.39 pt on KORE50 + Reuters-128 pooled, and cuts testb throughput from 45.6 to
5.3 docs/s. Status: done, 2026-12-16, no training (the cross-encoder is the existing
`data/kb/rerank/minilm6b`).

## Setup

- First stage: config D seeds 0 and 1 (`data/kb/ranker_combo_D_s0.cbm`, `_s1.cbm`), unchanged.
- Second stage: `data/kb/rerank/minilm6b`, through the served `RerankingDisambiguator`: for a
  mention with more than one candidate whose top score is below `t`, the top 3 get
  `ranker + w * CE logit`. Inputs: `mention_text` window 300 with the document title,
  `candidate_text` (shortest main label and description, 300 chars), 160 tokens, MPS.
- How `minilm6b` was trained, as far as it is on record. The exact command is **not recorded**:
  no script or shell history in the repo or `.tmp/` names it, and nothing about it is
  committed. What is recorded:
  - its model card's `base_model` is `cross-encoder/ms-marco-MiniLM-L-6-v2`;
  - its training log (`.tmp/rerank/train_minilm6b.log`, ignored, 2026-12-08 23:05) shows
    8000 train groups, 1 epoch of 1000 steps on MPS, and testa CE-alone top-1 0.9014;
  - the script of that day (`git show 70552c8:bench/train_cross_encoder.py`, committed 18
    minutes after the model files) reads training groups only from `load_cache("aida:train")`
    and uses testa only for its per-epoch check;
  - that version has no `--teacher` option (distillation arrived in `01dc62e`, 2026-12-09), and
    the log has no "teacher logits" line, so no teacher was used.

  Consistent with that log: `train --name minilm6b --epochs 1 --max-train 8000`, with the
  defaults of the day (`k` 5, window 300, 300 candidate chars, 160 tokens). That command is
  inferred, not recorded. The training candidates come from the `team_yeti` first pass
  (`.tmp/rerank/aida_train.pkl`, dumped 22:07 the same day), not from config D. So: trained on
  AIDA train by the code of the day, with no evidence of testa or testb in training beyond the
  epoch check on testa; the run itself is not reproducible from the repo.
- Grid fixed in the rule: gate share 5, 10, 15, 20, 30, 40, 50% of testa mentions by top score
  (`t` = that quantile of each seed's testa top scores, strict `<`, then used on every corpus),
  `w` in 0.1, 0.2, 0.3, 0.5, 1, 2. Choice: best mean testa gain over the seeds.
- Adopt only if the mean testa gain is >= +0.30 pt and the pooled KORE50 + Reuters-128 gain is
  >= 0. testb is reported once at the chosen point and never used to decide.

Run order: all four dumps, testb included, were collected before `choose` ran; `choose` picks
from testa rows only and then reports the other corpora at the chosen point.

```
LINCE_DATA_ROOT=<main checkout> HF_HUB_OFFLINE=1 uv run python bench/gated_rerank.py collect \
    --models data/kb/ranker_combo_D_s0.cbm,data/kb/ranker_combo_D_s1.cbm \
    --ce data/kb/rerank/minilm6b --corpora testa --out .tmp/w11-7/dump   # then kore50, reuters128, testb
LINCE_DATA_ROOT=<main checkout> uv run python bench/gated_rerank.py choose .tmp/w11-7/dump \
    --json experiments/gated_rerank/results.json
LINCE_DATA_ROOT=<main checkout> HF_HUB_OFFLINE=1 uv run python bench/gated_rerank.py speed .tmp/w11-7/dump \
    --choice experiments/gated_rerank/results.json --uri-descriptions .tmp/w11-7/descriptions_uri.parquet \
    --json experiments/gated_rerank/speed.json
```

Sanity: the ungated accuracies replayed from the dump equal `bench/results/combo/eval.json` for
D@0 and D@1 (testa 91.86 / 92.27, KORE50 58.87 / 56.74, Reuters-128 79.64 / 80.29) and the testb
figure of `bench/results/combo/summary.md` for seed 0 (89.86). Collect cost under the KB lock:
testa 10 s of `run` and 22 s of CE for 13,918 pairs; one corpus per run, the lock released in
between.

## Results

Mean testa gain over the two seeds, in points, per gate share and weight (`results.json`,
`grid`):

| share | w 0.1 | w 0.2 | w 0.3 | w 0.5 | w 1.0 | w 2.0 |
|---|---|---|---|---|---|---|
| 5% | +0.01 | +0.03 | +0.03 | +0.05 | +0.00 | -0.02 |
| 10% | +0.03 | +0.16 | +0.19 | **+0.22** | +0.18 | +0.14 |
| 15% | +0.06 | +0.14 | +0.14 | +0.14 | +0.05 | -0.03 |
| 20% | +0.10 | +0.17 | +0.13 | +0.02 | +0.01 | -0.11 |
| 30% | +0.06 | +0.12 | +0.06 | -0.09 | -0.14 | -0.38 |
| 40% | +0.05 | +0.10 | +0.05 | -0.12 | -0.21 | -0.60 |
| 50% | +0.06 | +0.12 | +0.09 | -0.10 | -0.22 | -0.63 |

At the chosen point (share 10%, `w` 0.5; `t` 3.29 for seed 0 and 3.54 for seed 1), in-KB
accuracy, base -> gated, and the share of mentions the gate sends to the cross-encoder:

| corpus | seed 0 | seed 1 | mean gain | gated (s0 / s1) |
|---|---|---|---|---|
| testa (select) | 91.86 -> 92.10 | 92.27 -> 92.48 | +0.22 | 8.7% / 8.7% |
| testb (report) | 89.86 -> 90.14 | 90.36 -> 90.45 | +0.19 | 8.9% / 9.2% |
| KORE50 (report) | 58.87 -> 60.99 | 56.74 -> 60.28 | +2.83 | 68.1% / 71.5% |
| Reuters-128 (report) | 79.64 -> 78.68 | 80.29 -> 79.00 | -1.13 | 15.0% / 15.8% |
| KORE50 + Reuters-128 pooled | | | -0.39 | |

The gated share is over all mentions, including those out of the KB and those with one
candidate, so it sits under the nominal 10% on testa.

Throughput on AIDA testb (231 documents, seed 0, `speed.json`): `Disambiguator.run` 45.6 docs/s,
`RerankingDisambiguator.run` 5.25 docs/s, from the fastest of 3 interleaved passes. The machine
was shared: the passes took 5.1 / 13.4 / 155.5 s without the gate and 72.0 / 92.5 / 44.0 s with
it, so the ratio (about 8.7x) is the figure to keep, not the absolute numbers. The served
reranker agreed with the replay on 5611 of 5614 testb mentions.

## Measured against the ceiling

#213 (`docs/reviews/2026-12-16-config-d-errors/report.md`) puts 132 rerankable testa errors
(+2.81 pt) under the 10% cut for seed 0. The cross-encoder recovers +0.22 pt of that, under a
tenth, and on Reuters-128 it breaks more than it fixes.

## Guessed

- Most of the gated path's cost is `RerankingDisambiguator._texts`, which reads the 4.8M-row
  descriptions Parquet with DuckDB once per document, not the cross-encoder (testa's 13,918
  pairs took 22 s in one batch). This is not profiled here.
- The three replay disagreements are near-ties whose CE logits differ between batch shapes on
  MPS. Not checked mention by mention.
