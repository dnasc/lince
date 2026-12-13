# Train and serve with the same adaptive candidate budget

Does retuning Config D for adaptive pruning recover its AIDA accuracy at fixed-10 candidate cost?
The matched ranker scores 90.06% on AIDA testb and 61.94% on KORE50. Fixed-10 leads on AIDA testa.
Status: measured, 2026-12-13, #103.

## Setup

The run starts from Config D on Wikidata5M at base `8863441`. The fixed variant keeps 10 per mention.
The adaptive variant reserves up to 5 per mention, then distributes the same document-wide budget
by distance to each mention's highest stage-1 score. It caps each mention at 30 and uses mention
order and original candidate order for ties. Candidate retrieval and the stage-1 model are shared.

Rankers are fitted on their own policy's feature rows from AIDA train (30% tag dropout), with
YetiRank early stopping on testa. Seeds are 0, 1 and 2. The two configurations were declared before
running the held-out corpora. The same policy in the sidecar serves each ranker. Rankings and latency
come from actual Python inference. The seed-0 timing uses three interleaved document passes.

```sh
LINCE_PREDICT_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  uv run python -u bench/adaptive_prune.py --lock .tmp/kb.lock --out .tmp/adaptive-prune/results.json
```

## Measured

Counts before the final ranker are independent of its seed. Accuracy cells are the mean percentages
across the three seeds, with the linked entity as the denominator.

| Corpus | Fixed retained | Adaptive retained | Fixed accuracy | Adaptive accuracy |
|---|---:|---:|---:|---:|
| AIDA testa | 4,643/4,695 | 4,638/4,695 | 91.97% | 91.70% |
| AIDA testb | 4,325/4,420 | 4,329/4,420 | 90.01% | 90.06% |
| KORE50 | 117/141 | 120/141 | 57.92% | 61.94% |
| Reuters128 | 553/619 | 551/619 | 79.32% | 79.54% |

Both policies pass 38,752 candidate pairs across AIDA testb. The benchmark asserts exact equality
per document. At seed 0, fixed-10 took 13.53 ms/doc mean and 34.71 ms p95. Adaptive took 13.89 ms
mean and 35.06 ms p95. See [counts and all timings](../../experiments/adaptive_prune/results.json).

## Interpretation

KORE50 gains 4.02 percentage points while the primary selection split favors fixed-10 by 0.27 points.
These results support exposing the matched policy as an option. The existing default uses fixed-10.

## Claim check

| Claim | Reported | Checked | Status | Source |
|---|---|---|---|---|
| Matched testb budget | 38,752 candidates each | Per-document assertion and both totals | Confirmed | Testb pair totals |
| KORE50 accuracy | 57.92% vs 61.94% | Fixed correct: 83/80/82, adaptive: 87/87/88 | Confirmed | KORE50, all seeds |
| Testb latency | 13.53/34.71 vs 13.89/35.06 mean/p95 ms | Same rounded numbers | Confirmed | Testb, seed 0 |
