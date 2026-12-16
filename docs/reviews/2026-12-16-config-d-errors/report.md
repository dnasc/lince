# Error categories and confidence of config D: AIDA testa, KORE50, Reuters-128

Question (#213): which errors does config D make, and how many points would fixing each kind buy?
Answer: on testa, place-vs-team metonymy is still the largest category (157 of 382 errors for
seed 0, max +3.29 pt mean over two seeds), then popular wrong readings (+1.80) and missing
candidates (+0.89). Out of domain the mix changes: on Reuters-128 almost half the errors have no
candidate (+9.37 pt), on KORE50 recall misses are 24 of 58. The lowest-scoring 10% of testa
mentions hold 45% of the errors, 132 of them with the gold among the scored candidates.
Status: done, no training, 2026-12-16. Supersedes
[2026-12-09-aida-testb-errors](../2026-12-09-aida-testb-errors/report.md) for config D.

## Verdict on the open accuracy issues

- **#7 (gated second stage): supported.** The errors are concentrated at low confidence: below
  the 10% top-score cut of testa sit 44.8% (seed 0) and 43.8% (seed 1) of the errors, and 132 /
  123 of them have the gold among the scored candidates, a ceiling of +2.81 / +2.62 pt for a
  second stage that reranks the same list. A margin gate (top minus second < 1) takes 8.1% of
  the mentions and 45.8% of the errors (145 rerankable, +3.09 pt). D's top scores run from 0.52
  to 7.81 on testa, so the 2026-12-09 cut "score below 0" holds no testa mention: the gate of #7
  has to be chosen on testa as a share or a score, not carried over.
- **#214 (same-line feature for results tables): metonymy is still large, the subset a line
  feature can see is small.** Metonymy is 41.5% of testa errors (mean of the seeds), so #214's
  stop condition ("if metonymy is no longer a large share, close") does not fire. But AIDA texts
  carry no line breaks; the stand-in used here (a neighbouring mention with a short run holding a
  digit between, as in "Leeds 2 Chelsea 1") marks 798 testa mentions, linked at 91.2% against
  91.9% overall, and only 39 of the 157 metonymy errors and 7 of the 14 team-vs-team errors
  (seed 0). Those rows are no worse than the rest, and they cap the gain near +1.0 pt (46
  errors). Most metonymy errors are country or city names in headlines and prose ("FRANCE",
  "United States" for the national teams). Before building the feature, #214 should check with
  its own line signal that it reaches more errors than these 46.
- **#216 (OOD transfer): supported, but half of it is recall, which no ranker change touches.**
  Reuters-128: 58 of 126 errors (seed 0) have no candidate, all 58 missing from the anchor prior
  and 38 of them aliases. KORE50: 14 no candidate and 10 pruned out of 58; the rest are spread
  over type mismatch, popular and other readings, mostly first names and surnames, with
  metonymy at 2. The ranking share that feature-group changes can reach is 34 errors on KORE50
  (24.1 pt) and 60 on Reuters-128 (9.7 pt). OOD errors are less concentrated by score: on KORE50
  the lowest 40% hold 69% of the errors, so a gate there sends most mentions to a second stage.

## Setup

- Models: config D seeds 0 and 1, `data/kb/ranker_combo_D_s0.cbm` and `_s1.cbm` (settings as in
  [2026-12-09-kore50-errors](../2026-12-09-kore50-errors/report.md): stage-1
  `data/kb/prune_potion.cbm`, `prune_k` 10, `prior_k` 30, `dense_k` 10, graph mode `fast`).
- Corpora: AIDA testa (4695 in-KB mentions, the selection split), KORE50 (141), Reuters-128
  (619). Not testb: this analysis chooses what to work on next.
- Code: `bench/error_split.py` at the head of the #213 PR (base `9b37f73`); the categories and
  the confidence tables are tested on synthetic rows in `tests/test_error_split.py`.

```
LINCE_DATA_ROOT=<main checkout> uv run python bench/error_split.py collect \
    --corpora testa,kore50,reuters128 \
    --models data/kb/ranker_combo_D_s0.cbm,data/kb/ranker_combo_D_s1.cbm \
    --eval bench/results/combo/eval.json --eval-keys D@0,D@1 --out .tmp/w11-213/dump
LINCE_DATA_ROOT=<main checkout> uv run python bench/error_split.py report .tmp/w11-213/dump \
    --corpora testa,kore50,reuters128
```

Checks `collect` asserts: both models' argmax equals `Disambiguator.run` on every mention
(mismatches [0, 0]), and the correct counts equal `bench/results/combo/eval.json` for D@0 and
D@1 (testa 4313 / 4332, KORE50 83 / 80, Reuters-128 493 / 497). The collect run took under 10
minutes under the KB lock. The script takes that lock itself (`--lock`); a wrapper holding it
too would wait forever.

## Category definitions

First match wins, in this order (`category` in `bench/error_split.py`):

| category | rule |
|---|---|
| no_candidate | the gold is not in the candidate pool |
| pruned | in the pool, cut by the stage-1 pruner (`prune_k` 10) |
| coref | an earlier mention whose tokens strictly contain this one's was linked to this gold |
| team_vs_team | gold and prediction are both teams or clubs |
| metonymy | one of gold and prediction is a team or club, the other a place (coarse type LOC) |
| type_mismatch | gold and prediction have different known coarse types |
| popular | the prediction has at least twice the gold's prior, or a log PageRank at least 1 higher |
| other | the rest |

"Team or club": the description matches `team`, `club`, `squad` or `F.C.` and the entity is not a
person. The 2026-12-09 report counted any LOC-vs-ORG pair as metonymy; here a team must be on one
side, so place-vs-company errors land in type_mismatch. Pruned golds are often metonymy too (the
Fed Cup teams of Germany, Spain, the Netherlands and Belgium); they count as pruned.

Hand check, `unverified` (a judgement on an ad hoc sample that no committed command prints):
five random testa errors per category (seed 0, `random.Random(0)`): metonymy 5
of 5 national teams predicted as the country; team_vs_team 5 of 5 same-name clubs;
type_mismatch 5 of 5 (Wall Street for the NYSE, "Kurdish" for Kurdistan); popular 4 of 5 (the
fifth is the Riverside Ground predicted as its town); coref 2 of 3 (two baseball teams named by
their city; "Dow" linked to Dow Chemical); other is mixed (Roman Empire vs Rome, Persian Gulf vs
Gulf of Mexico, a wife predicted as her husband). The heuristics rank the categories; they do
not count them to the unit.

## Measured: categories

Errors per model, mean share of the errors and mean points fixing them would buy over the two
seeds, and for seed 0 how many have a top-two margin below 1 and a results-row neighbour.

### testa (accuracy 91.86 / 92.27, mean 92.06, sd 0.29)

| category | errors s0 | errors s1 | % of errors | max gain pt | margin < 1 | results row |
|---|---|---|---|---|---|---|
| no_candidate | 42 | 42 | 11.3% | +0.89 | 28 | 10 |
| pruned | 10 | 10 | 2.7% | +0.21 | 2 | 1 |
| coref | 3 | 3 | 0.8% | +0.06 | 2 | 0 |
| team_vs_team | 14 | 11 | 3.3% | +0.27 | 6 | 7 |
| metonymy | 157 | 152 | 41.5% | +3.29 | 81 | 39 |
| type_mismatch | 35 | 30 | 8.7% | +0.69 | 13 | 1 |
| popular | 87 | 82 | 22.7% | +1.80 | 29 | 9 |
| other | 34 | 33 | 9.0% | +0.71 | 14 | 3 |
| total | 382 | 363 | 100.0% | +7.93 | 175 | 70 |

### KORE50 (accuracy 58.87 / 56.74, mean 57.80, sd 1.51; one mention is 0.71 pt)

| category | errors s0 | errors s1 | % of errors | max gain pt | margin < 1 | results row |
|---|---|---|---|---|---|---|
| no_candidate | 14 | 14 | 23.5% | +9.93 | 8 | 0 |
| pruned | 10 | 10 | 16.8% | +7.09 | 6 | 0 |
| coref | 0 | 0 | 0.0% | +0.00 | 0 | 0 |
| team_vs_team | 0 | 0 | 0.0% | +0.00 | 0 | 0 |
| metonymy | 2 | 2 | 3.4% | +1.42 | 0 | 0 |
| type_mismatch | 11 | 10 | 17.7% | +7.45 | 6 | 0 |
| popular | 13 | 15 | 23.5% | +9.93 | 6 | 0 |
| other | 8 | 10 | 15.1% | +6.38 | 7 | 0 |
| total | 58 | 61 | 100.0% | +42.20 | 33 | 0 |

### Reuters-128 (accuracy 79.64 / 80.29, mean 79.97, sd 0.46)

| category | errors s0 | errors s1 | % of errors | max gain pt | margin < 1 | results row |
|---|---|---|---|---|---|---|
| no_candidate | 58 | 58 | 46.8% | +9.37 | 5 | 1 |
| pruned | 8 | 8 | 6.5% | +1.29 | 5 | 0 |
| coref | 14 | 11 | 10.1% | +2.02 | 9 | 0 |
| team_vs_team | 0 | 0 | 0.0% | +0.00 | 0 | 0 |
| metonymy | 2 | 2 | 1.6% | +0.32 | 1 | 0 |
| type_mismatch | 8 | 6 | 5.6% | +1.13 | 6 | 0 |
| popular | 29 | 29 | 23.4% | +4.68 | 9 | 1 |
| other | 7 | 8 | 6.1% | +1.21 | 6 | 1 |
| total | 126 | 122 | 100.0% | +20.03 | 41 | 3 |

Reuters-128 no-candidate probes (seed 0): all 58 are missing from the anchor prior, 3 have an
exact label match, 2 have a label holding every mention token, 15 end in "s"; by mention kind
38 of the 58 are aliases. 40 Reuters-128 mentions have no candidate at all and are left out of
the confidence tables.

## Measured: confidence

"Rerankable" errors have the gold among the scored candidates: the only ones a second stage over
the same list can fix. "max gain pt" is rerankable errors over in-KB mentions.

### testa, top-score deciles (seed 0)

| decile | top score | n | accuracy | errors | rerankable |
|---|---|---|---|---|---|
| 1 | [0.52, 3.81] | 470 | 0.636 | 171 | 132 |
| 2 | [3.81, 4.54] | 470 | 0.794 | 97 | 96 |
| 3 | [4.54, 5.07] | 470 | 0.874 | 59 | 56 |
| 4 | [5.07, 5.48] | 470 | 0.945 | 26 | 20 |
| 5 | [5.48, 5.86] | 470 | 0.968 | 15 | 12 |
| 6 | [5.86, 6.15] | 469 | 0.996 | 2 | 2 |
| 7 | [6.15, 6.45] | 469 | 0.991 | 4 | 4 |
| 8 | [6.45, 6.74] | 469 | 0.989 | 5 | 5 |
| 9 | [6.74, 7.01] | 469 | 0.998 | 1 | 1 |
| 10 | [7.01, 7.81] | 469 | 0.996 | 2 | 2 |

### Gate on the top score, cut at a share of each corpus's mentions

| corpus, seed | share (cut) | errors below | % of errors | rerankable | max gain pt | acc of the rest |
|---|---|---|---|---|---|---|
| testa s0 | 5% (3.24) | 97 | 25.4% | 67 | +1.43 | 0.936 |
| testa s0 | 10% (3.81) | 171 | 44.8% | 132 | +2.81 | 0.950 |
| testa s0 | 20% (4.54) | 268 | 70.2% | 228 | +4.86 | 0.970 |
| testa s1 | 10% (4.18) | 159 | 43.8% | 123 | +2.62 | 0.952 |
| testa s1 | 20% (5.00) | 262 | 72.2% | 222 | +4.73 | 0.973 |
| KORE50 s0 | 10% (0.60) | 12 | 20.7% | 4 | +2.84 | 0.638 |
| KORE50 s0 | 40% (2.19) | 40 | 69.0% | 19 | +13.48 | 0.788 |
| Reuters-128 s0 | 10% (2.19) | 35 | 27.8% | 15 | +2.42 | 0.838 |
| Reuters-128 s0 | 40% (4.25) | 73 | 57.9% | 49 | +7.92 | 0.863 |

The cuts are each corpus's own quantiles. The testa cut of seed 0 (3.81) falls in KORE50's
eighth decile and Reuters-128's third: a gate chosen on testa sends about three quarters of
KORE50 and over a fifth of Reuters-128 to the second stage.

### Gate on the margin (top minus second), seed 0

| corpus | margin < | % mentions | % of errors | rerankable | max gain pt |
|---|---|---|---|---|---|
| testa | 0.5 | 4.1% | 25.7% | 79 | +1.68 |
| testa | 1.0 | 8.1% | 45.8% | 145 | +3.09 |
| testa | 2.0 | 16.8% | 74.3% | 246 | +5.24 |
| KORE50 | 1.0 | 31.9% | 56.9% | 19 | +13.48 |
| Reuters-128 | 1.0 | 13.6% | 32.5% | 31 | +5.01 |

## Exploratory (not a result)

The rule simulations of `report` (lexical, PageRank and coherence re-ranks without retraining),
chosen on testa by the rule of the 2026-12-09 KORE50 review, pick lexical with gap 0.5: testa
+0.21, KORE50 +0.71, Reuters-128 +1.37 (mean of two seeds). Below the testa seed sd (0.29); not
pursued here.

## Guessed

- The results-row stand-in misses rows whose numbers are not next to a mention (standings
  tables, scorers between the team names); a line-aware reader could mark more than 798.
- KORE50's popular and other errors fall mostly on first names (11 of 31 linked) and surnames
  (20 of 38, both from the "by mention kind" table of `report`); a context signal, not a prior,
  would have to move them.
