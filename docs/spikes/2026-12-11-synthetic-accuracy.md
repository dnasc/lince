# Synthetic ambiguity, skew, coherence and NIL

Question (#91). Which synthetic conditions reproduce KORE50's bare-name errors, and when do collective features recover them?
At twenty entities per name, bare names and a stronger wrong prior create ranking misses resembling KORE50. At five entities per name, collective features recover more as direct-neighbour sampling rises; in the KORE-like setting their effect is small (1.1, 3.2 and 5.3 points pooled), larger at 100% than at 0% in each of the three paired seeds, and three seeds do not establish a monotone trend. Golds lost in pruning stay lost.
Status: exploratory probe, 2026-12-11; corrected 2026-12-14, #132. Each condition has three independent generator and model seeds.

## Setup

- Base code `bbae384` and the #90 generator. Seeds 11, 17 and 23, 480 entities in 12 topics, and 240 documents per split with four mentions each. The base has five entities per name, 70% bare names, popularity exponent 1, rare-anchor probability 20%, direct-neighbour sampling probability 70% and 5% NIL.
- Config D uses the settings in [the KORE50 error split](../reviews/2026-12-09-kore50-errors/report.md). It keeps the same two-stage retrieval and ranker structure, including pruning to 10, dense retrieval at 10, FastRP64, fine types, relational SIGN and global and personalised PageRank. Every run fits the CatBoost models, SIGN context tower and mention typer on the synthetic split. SIGN uses two graph hops, contrastive context training and auxiliary type supervision on this graph. The generator has no sports teams, so team flags are zero and the team group serves as a control. All mention tags are removed because the generator supplies their gold types.
- Every third train document contributes to the mention prior and auxiliary encoders. The rest fit the prune model and rankers. Dev controls CatBoost early stopping. Test is used once for reporting the predeclared conditions. When a training stage sees one target value, it assigns a constant score and preserves the serving tie order. A paired ablation retrains the ranker after removing a named feature group and shares the full model's retrieval and pruning.
- The baseline takes the top candidate directly from the train-plus-alias prior, with a maximum of 30 candidates and no pruning. A linked mention is counted as correct, absent from the candidate pool, pruned or misranked using `bench/error_split.py`. NIL is correct when no entity is returned. Prior disagreements include ties resolved against the gold. The higher-prior subgroup requires a wrong top reading whose prior exceeds the gold's strictly, with the gold present in the same prior pool.
- The raw evidence is [per-seed counts and settings](../../experiments/synthetic_accuracy/results.json). The online pipeline's config D predictions are checked against the probe scores for the first three test documents of every run. Potion-base-8M cache revision `bf8b056651a2c21b8d2565580b8569da283cab23`, CatBoost 1.2.10 and Torch 2.15.0.

```sh
mkdir -p .tmp
HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
    uv run python -u bench/synth_accuracy.py \
    --lock .tmp/kb.lock --scratch .tmp --json .tmp/synth-accuracy.json
```

The command uses a local cache of `minishlab/potion-base-8M`. The same command can populate a missing cache when run online.

## Measured

The table pools counts across the three seeds. Accuracy, pre-prune candidate recall, prune loss and ranking misses are percentages of linked test mentions. The NIL column gives correct abstentions and the number of NIL mentions.

| Condition | Model | Linked | Accuracy % | Candidate recall % | Prune loss % | Ranking misses % | NIL correct |
|---|---|---:|---:|---:|---:|---:|---:|
| base | D | 2741 | 90.3 | 100.0 | 0.0 | 9.7 | 139/139 |
| base | prior | 2741 | 51.2 | 100.0 | 0.0 | 48.8 | 139/139 |
| aliases-1 | D | 2708 | 99.8 | 100.0 | 0.0 | 0.2 | 172/172 |
| aliases-1 | prior | 2708 | 100.0 | 100.0 | 0.0 | 0.0 | 172/172 |
| aliases-2 | D | 2728 | 91.0 | 100.0 | 0.0 | 9.0 | 152/152 |
| aliases-2 | prior | 2728 | 68.0 | 100.0 | 0.0 | 32.0 | 152/152 |
| aliases-20 | D | 2726 | 58.9 | 100.0 | 21.8 | 19.3 | 154/154 |
| aliases-20 | prior | 2726 | 38.3 | 100.0 | 0.0 | 61.7 | 154/154 |
| bare-0 | D | 2751 | 100.0 | 100.0 | 0.0 | 0.0 | 129/129 |
| bare-0 | prior | 2751 | 100.0 | 100.0 | 0.0 | 0.0 | 129/129 |
| bare-100 | D | 2737 | 71.3 | 100.0 | 0.0 | 28.7 | 143/143 |
| bare-100 | prior | 2737 | 26.6 | 100.0 | 0.0 | 73.4 | 143/143 |
| uniform | D | 2732 | 90.8 | 100.0 | 0.0 | 9.2 | 148/148 |
| uniform | prior | 2732 | 48.4 | 100.0 | 0.0 | 51.6 | 148/148 |
| skew | D | 2750 | 92.1 | 100.0 | 0.0 | 7.9 | 130/130 |
| skew | prior | 2750 | 63.5 | 100.0 | 0.0 | 36.5 | 130/130 |
| skew-rare | D | 2743 | 93.7 | 100.0 | 0.0 | 6.3 | 137/137 |
| skew-rare | prior | 2743 | 62.5 | 100.0 | 0.0 | 37.5 | 137/137 |
| coherence-0 | D | 2727 | 81.1 | 100.0 | 0.0 | 18.9 | 153/153 |
| coherence-0 | prior | 2727 | 46.6 | 100.0 | 0.0 | 53.4 | 153/153 |
| coherence-100 | D | 2731 | 94.9 | 100.0 | 0.0 | 5.1 | 149/149 |
| coherence-100 | prior | 2731 | 50.8 | 100.0 | 0.0 | 49.2 | 149/149 |
| nil-0 | D | 2880 | 91.3 | 100.0 | 0.0 | 8.7 | — |
| nil-0 | prior | 2880 | 48.8 | 100.0 | 0.0 | 51.2 | — |
| nil-30 | D | 1987 | 84.8 | 100.0 | 0.0 | 15.2 | 893/893 |
| nil-30 | prior | 1987 | 51.1 | 100.0 | 0.0 | 48.9 | 893/893 |
| kore-like | D | 2744 | 54.9 | 100.0 | 13.5 | 31.6 | 136/136 |
| kore-like | prior | 2744 | 39.9 | 100.0 | 0.0 | 60.1 | 136/136 |
| kore-like-coherence-0 | D | 2716 | 58.4 | 100.0 | 9.6 | 32.0 | 164/164 |
| kore-like-coherence-0 | prior | 2716 | 32.0 | 100.0 | 0.0 | 68.0 | 164/164 |
| kore-like-coherence-100 | D | 2750 | 61.7 | 100.0 | 10.9 | 27.3 | 130/130 |
| kore-like-coherence-100 | prior | 2750 | 48.7 | 100.0 | 0.0 | 51.3 | 130/130 |

The popularity sweep changes the entity sampling exponent from 0 in `uniform` to 1.8 in `skew`. In `skew-rare`, half of anchor draws are redirected to the last entity of the alias group. That raises the number of linked tests with a strictly stronger wrong prior from 976 to 1,008 at five candidates per name. The wider twenty-candidate regime leaves many more of those mentions unresolved.

| Condition | Linked mentions with a stronger wrong prior | D accuracy on that subgroup % |
|---|---:|---:|
| base | 1292 | 83.4 |
| aliases-20 | 1673 | 37.9 |
| skew | 976 | 83.5 |
| skew-rare | 1008 | 85.9 |
| kore-like-coherence-0 | 1844 | 42.1 |
| kore-like | 1636 | 31.8 |
| kore-like-coherence-100 | 1407 | 31.3 |

### KORE50 comparison

The `kore-like` condition uses 20 entities per name, all bare names, popularity exponent 1.8, rare-anchor probability 50% and direct-neighbour sampling probability 70%. D gets 1,507 of 2,744 linked mentions right. Of 1,237 misses, 866 reach the final ranker, and 746 of those ranking misses have a strictly stronger wrong reading in the prior. D gets 31.8% right when the prior prefers another reading. In [KORE50's audited seed 0](../reviews/2026-12-09-kore50-errors/report.md), D gets 83 of 141 right. Bare names account for 38 of the 58 errors, and 21 of the 34 ranking misses select an entity with a higher prior than the gold. The synthetic subgroup asks whether any higher-prior reading leads the prior. The KORE50 count compares the ranker's actual prediction with the gold.

The mixed `aliases-20` variant reproduces the error concentration by mention kind. All 1,120 errors are on its 1,961 bare mentions. All 765 full names resolve. KORE50 also loses 14 golds before pruning. Every linked synthetic gold in the sweep is available to both retrieval paths, so the experiment exposes ranking and pruning effects when the aliases are present. Generated NILs are out-of-vocabulary strings, and all 893 in the 30% condition abstain. The NIL result applies to those easily rejected surfaces.

### Paired ranker ablations

These are linked accuracies in percent. The first three columns use five entities per name and the last three use the KORE-like settings. The probabilities refer to drawing a direct neighbour of the document's anchor. Even at 0% the generator draws in the same topic, and the non-anchor mentions can still share edges. Ablations keep the same candidate retrieval and pruning.

| Variant | Base 0% | Base 70% | Base 100% | KORE-like 0% | KORE-like 70% | KORE-like 100% |
|---|---:|---:|---:|---:|---:|---:|
| D | 81.1 | 90.3 | 94.9 | 58.4 | 54.9 | 61.7 |
| drop-graph | 59.0 | 57.5 | 61.6 | 57.2 | 51.7 | 56.4 |
| drop-gnn | 81.2 | 90.3 | 94.8 | 58.4 | 53.4 | 61.6 |
| drop-gnn_coh | 81.9 | 90.0 | 95.2 | 57.8 | 55.0 | 61.8 |
| drop-csr_coherence | 81.4 | 90.3 | 94.3 | 58.9 | 54.8 | 61.9 |
| drop-ppr | 81.0 | 90.1 | 95.8 | 57.5 | 52.3 | 60.9 |
| drop-types | 81.6 | 90.5 | 95.1 | 55.1 | 53.6 | 60.9 |
| drop-team | 81.6 | 90.2 | 95.0 | 59.2 | 53.8 | 62.6 |
| drop-dense | 81.6 | 90.0 | 95.6 | 54.9 | 54.0 | 60.3 |
| drop-kge | 78.1 | 90.0 | 94.1 | 58.7 | 53.1 | 60.6 |

Removing all graph columns costs 22.1, 32.8 and 33.3 percentage points at five candidates as direct-neighbour sampling increases. The 0% column is not a no-coherence control: the generator still draws the other mentions from the anchor's topic (`bench/synth.py`, `related`) and the document text names that topic, and the graph columns still recover 18.4 to 26.0 points per seed there, so part of the base effect is topic leakage rather than direct-neighbour coherence. At twenty candidates in the KORE-like condition, it costs 1.1, 3.2 and 5.3 points pooled; per seed (11/17/23) the cost is 0.0/0.0/3.4, −0.1/4.3/5.5 and 4.4/5.4/6.1 points. At 100% it is positive in every seed and exceeds the 0% cost in all three paired seeds (4.4 > 0.0, 5.4 > 0.0, 6.1 > 3.4), but the 70% seed 11 (−0.1) breaks the order, so three seeds do not establish a monotone trend. Full D itself is not monotonic in that condition: 58.4, 54.9 and 61.7% at 0, 70 and 100%. At 100% in that harder condition, individual drops of dense, FastRP, PPR and fine types cost about 0.8–1.4 points. Each single drop is smaller than the full graph drop. The graph group overlaps with the other variants and the ranker can retrain with substitute signals. The hard condition varies by seed, with full D at 52.2–68.6% at 100% neighbour sampling.

## Interpretation

The top-10 prune cap limits the benefit that any final-ranker feature can deliver under high ambiguity. The joint effect of collective features is larger than that of any single tested ablation at five entities per name; at twenty the collective effect is small (at most 6.1 points in any seed). The strongest condition here is an explicit synthetic relation between document mentions. Its gains should be read in light of the generator's fixed topic text, exact aliases and small KG. The probe selects no serving default.

## Claim check

| Claim | Reported | Checked | Status | Source |
|---|---|---|---|---|
| Coverage of the sweep | 16 conditions × 3 seeds | 48 runs, 240 docs per test split | Confirmed | Linked results JSON, `runs.*.splits` |
| Width-20 errors | 1,120, all on bare mentions | 595 prune + 525 ranking, 0 full-name errors | Confirmed | `aliases-20/*` grouped error counts |
| KORE-like ranking misses | 866, with 746 in the higher-prior subgroup | 267 + 328 + 271 ranking misses, subgroup sum 746 | Confirmed | `kore-like/*` error counts |
| Real KORE50 seed 0 | 83/141, 14 miss before pruning, 21/34 ranking misses choose a higher-prior reading | Same counts in the audit | Confirmed | [KORE50 audit](../reviews/2026-12-09-kore50-errors/report.md) |
| Collective features at strong direct-neighbour sampling | 33.3 points in base, 5.3 in KORE-like | 94.9 − 61.6, 61.7 − 56.4 | Confirmed | `coherence-100/*` and `kore-like-coherence-100/*` |
| Collective features recover more with direct-neighbour sampling | Headline, all settings (original text) | Base: 22.1/32.8/33.3 pooled. KORE-like: 1.1/3.2/5.3 pooled ((1585 − 1554)/2716 at 0%); per seed 0.0/0.0/3.4, −0.1/4.3/5.5, 4.4/5.4/6.1; 100% exceeds 0% in all three paired seeds (4.4 > 0.0, 5.4 > 0.0, 6.1 > 3.4); monotone trend not established | Partial, corrected: clear in base, small in KORE-like | `{coherence-0,base,coherence-100,kore-like-coherence-0,kore-like,kore-like-coherence-100}/*`, D and drop-graph `all` counts |
| D accuracy rises with direct-neighbour sampling, KORE-like | Implied by the trend | 58.4, 54.9, 61.7%; per seed 55.1–60.9, 51.3–58.1, 52.2–68.6 | Wrong: non-monotonic | `kore-like*/*` D counts |
| The 0% setting removes coherence | "Coherence 0%" label | Same-topic draws remain; graph columns still recover 18.4/26.0/22.1 points per seed | Wrong: topic leakage | `coherence-0/*`, generator `coherence` parameter |
| NIL at the high-rate setting | 893/893 | 286 + 300 + 307 correct out of 893 | Confirmed | `nil-30/*` |
