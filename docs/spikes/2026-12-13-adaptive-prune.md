# Train and serve with the same adaptive candidate budget

Does retuning Config D for adaptive pruning recover its AIDA accuracy at fixed-10 candidate cost?
No. By the accuracy protocol (choose on testa), applied after the fact in the 2026-12-14 correction because the original report led with testb and KORE50, fixed-10 wins in all three seeds (testa correct
4313/4332/4309 against 4298/4313/4305), so adaptive is not chosen. The KORE50 gain is about 5.7 of
141 mentions per seed, and testb +0.05 points (+3, -10, +14 mentions) is noise.
Status: measured, 2026-12-13, #103; corrected 2026-12-14, #132.

## Setup

The run starts from Config D on Wikidata5M at base `8863441`. The fixed variant keeps 10 per mention.
The adaptive variant reserves up to 5 per mention, then distributes the same document-wide budget
by distance to each mention's highest stage-1 score. It caps each mention at 30 and uses mention
order and original candidate order for ties. Candidate retrieval and the stage-1 model are shared.

Rankers are fitted on their own policy's feature rows from AIDA train (30% tag dropout), with
YetiRank early stopping on testa. Seeds are 0, 1 and 2. The adaptive bounds (min 5, max 30) come
from the #103 pilot, which had already scored AIDA testb and KORE50, so they were not chosen blind to
the held-out corpora and the adaptive numbers on testb and KORE50 are not clean held-out results.
The same policy in the sidecar serves each ranker. Rankings and latency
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

Correct mentions per seed (0/1/2) and the spread of the accuracy across seeds (sample sd, points),
from the same file:

| Corpus | Fixed correct | Adaptive correct | Adaptive − fixed | Fixed sd | Adaptive sd |
|---|---|---|---|---:|---:|
| AIDA testa | 4313/4332/4309 | 4298/4313/4305 | −15/−19/−4 | 0.26 | 0.16 |
| AIDA testb | 3972/3993/3970 | 3975/3983/3984 | +3/−10/+14 | 0.29 | 0.11 |
| KORE50 | 83/80/82 | 87/87/88 | +4/+7/+6 | 1.08 | 0.41 |
| Reuters128 | 493/493/487 | 488/496/493 | −5/+3/+6 | 0.56 | 0.65 |

The fixed-10 control reproduces config D in `bench/results/combo/eval.json` (`D@0`–`D@2`): seeds 0
and 2 match on all four corpora, and seed 1 matches on testa and KORE50 but differs by one testb
mention (3993 against 3994) and four Reuters128 mentions (493 against 497).

Both policies pass 38,752 candidate pairs across AIDA testb. The benchmark asserts exact equality
per document. At seed 0, fixed-10 took 13.53 ms/doc mean and 34.71 ms p95. Adaptive took 13.89 ms
mean and 35.06 ms p95. See [counts and all timings](../../experiments/adaptive_prune/results.json).

## Interpretation

The selection split favors fixed-10 by 0.27 points, in every seed, so the protocol keeps fixed-10.
The matched policy stays an opt-in option and the default uses fixed-10. KORE50 gains 4.02 points,
4 to 7 of 141 mentions per seed; testb moves by +0.05 points, inside its seed spread.

## Guessed

- The KORE50 gain comes from short, ambiguous names whose gold fixed-10 prunes (adaptive retains
  120 of 141 golds against 117). Not checked mention by mention.
- With bounds chosen before seeing testb and KORE50, the KORE50 gain might be smaller.

## Follow-up

No follow-up issue is open.

## Claim check

| Claim | Reported | Checked | Status | Source |
|---|---|---|---|---|
| Matched testb budget | 38,752 candidates each | Per-document assertion and both totals | Confirmed | Testb pair totals |
| KORE50 accuracy | 57.92% vs 61.94% | Fixed correct: 83/80/82, adaptive: 87/87/88 | Confirmed | KORE50, all seeds |
| Testb latency | 13.53/34.71 vs 13.89/35.06 mean/p95 ms | Same rounded numbers | Confirmed | Testb, seed 0 |
| Configuration declared before the held-out corpora | Yes (original text) | The min 5 / max 30 bounds came from the #103 pilot, which reported testb and KORE50 | Wrong, corrected | #103 issue body |
| Fixed-10 leads on testa | 91.97% vs 91.70% | Fixed ahead in each seed: 4313/4332/4309 vs 4298/4313/4305 | Confirmed | testa, all seeds |
| Testb difference | +0.05 points | +3/−10/+14 mentions, inside seed sd 0.29 | Noise | testb, all seeds |
| Control equals config D | Not claimed before | Equal except seed 1 testb (1) and Reuters128 (4) | Partial | `bench/results/combo/eval.json` |
