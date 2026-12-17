# Combined stage-2 ranker: selection and reranker

All rankers: YetiRank, depth 6, lr 0.05, trained on AIDA train, early-stopped on testa (tag dropout 0.3), CatBoost seeds 0,1,2, prune model data/kb/prune_potion.cbm. Features for all six configs come from one cached build (gnn+types+doc+all graph groups) with the unused columns dropped (`bench/train_ranker.py --all-groups --use ... --seeds 0,1,2`). Accuracy = in-KB accuracy of the full pipeline (`bench/combo_eval.py acc`, raw per-run numbers in `eval.json`). Cells: mean ± sample sd over 3 seeds, in points. Config A seed 0 reproduces team_yeti exactly (0.9188 / 0.5461 / 0.7706), so the shared-cache path is faithful.

AIDA numbers use ReFinED's `pem` prior, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../../docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

## Selection rule (fixed before reading testb)

Primary: mean testa. Among configs within 0.3 pt of the best testa mean, pick the best mean out-of-domain accuracy (KORE50 + Reuters128 pooled by mentions: 141 + 619), then fewer features. testb was kept out of the console log until the choice was written down.

## Results

| cfg | features | #feat | testa | OOD pooled | KORE50 | Reuters128 | testb |
|---|---|---|---|---|---|---|---|
| A | team (baseline) | 34 | 91.81 ± 0.07 | 72.72 ± 0.20 | 54.14 ± 1.48 | 76.95 ± 0.18 | 88.20 ± 0.01 |
| B | team+gnn | 40 | 91.59 ± 0.21 | 74.25 ± 1.06 | 58.87 ± 2.45 | 77.76 ± 0.89 | 90.19 ± 0.25 |
| C | team+gnn+pr+ppr | 44 | 92.13 ± 0.22 | 74.61 ± 0.13 | 59.81 ± 1.47 | 77.98 ± 0.33 | 90.13 ± 0.18 |
| D | C+types | 52 | 91.97 ± 0.26 | 75.53 ± 0.57 | 57.92 ± 1.08 | 79.54 ± 0.81 | 90.01 ± 0.30 |
| E | C+mw | 47 | 92.04 ± 0.10 | 75.44 ± 0.42 | 60.28 ± 1.42 | 78.89 ± 0.24 | 90.35 ± 0.18 |
| F | C+doc_context | 46 | 91.96 ± 0.20 | 74.04 ± 0.90 | 60.04 ± 0.41 | 77.22 ± 1.01 | 90.07 ± 0.20 |

Within 0.3 pt of the best testa mean (C, 92.13): C, D (91.97), E (92.04), F (91.96); A (91.81) and B (91.59) are out. Best OOD among them: D 75.53 vs E 75.44 vs C 74.61 vs F 74.04. **Chosen: D = team + gnn + pr + ppr + types** (D and E are a statistical tie on OOD, 0.09 pt; D follows the rule; latency is the same, see below).

Chosen model: seed 0 of D, copied to `data/kb/ranker_best.cbm` (+ `.json` card). Serve with: `--team data/kb/team --gnn data/kb/gnn/sign1 --types data/kb/types --graph-extra pr,ppr` plus the usual dense/kge/prune flags (the card carries the full Settings; `bench/combo_eval.py settings_of` rebuilds them). D seed 0: testa 91.86, testb 89.86, KORE50 58.87, Reuters128 79.64.

## Cheap reranker on top of D (seed 0)

CE top-3, window 160, candidate 140 chars, 96 tokens, scores for every in-KB mention; (t, w) tuned on testa only (`bench/combo_rerank.py`, archived in git history by issue #21; dump with `train_cross_encoder.py dump --ranker`). Gate: rerank only when the ranker top score < t, score = ranker + w * CE logit.

| CE | device | t | w | gated testa | testa | testb | KORE50 | Reuters128 |
|---|---|---|---|---|---|---|---|---|
| none (D seed 0) | - | - | - | - | 91.86 | 89.86 | 58.87 | 79.64 |
| minilm4d | cpu | 3.245 | 0.5 | 5.0% | 91.97 | 90.14 | 61.70 | 78.84 |
| minilm6b | mps | 3.81 | 0.2 | 10.0% | 92.18 | 90.25 | 62.41 | 78.35 |

For reference the same reranker on team_yeti (bench/results/rerank_speed.json, minilm6b, 96 tokens, k3, T fixed at 5.533) gave testb 88.21 -> 89.89 (+1.7); on D it gives +0.39 (6b) / +0.28 (4d). The better ranker leaves little for the CE, and Reuters128 gets worse with both CEs (79.64 -> 78.35 / 78.84).

## Latency (Python `Disambiguator.run`, AIDA testb, 231 docs, warm, per-doc min of 5 repeats, p50)

Machine was loaded by other processes (load average ~10), so absolute numbers are noisy; relative ordering is stable (team_yeti was measured twice: 4.3 / 4.8 ms).

| model | p50 ms | mean ms | p90 ms |
|---|---|---|---|
| team_yeti | 4.3 | 5.9 | 10.7 |
| A team | 4.4 | 6.0 | 10.6 |
| B +gnn | 5.1 | 6.8 | 12.3 |
| C +pr+ppr | 7.3 | 10.3 | 18.6 |
| D +types (chosen) | 9.3 | 12.8 | 23.6 |
| E +mw | 8.9 | 13.1 | 23.7 |
| F +doc | 7.4 | 10.3 | 19.0 |
| team_yeti (repeat) | 4.8 | 6.5 | 11.6 |
| D (repeat) | 9.6 | 13.1 | 24.2 |

The CE adds on top of this (not re-measured here; see bench/results/rerank_speed.json for the per-gated-document cost).

## Observations

- gnn is the big lever on testb (+1.99 pt, 88.20 -> 90.19) and on KORE50 (+5 pt) but costs 0.2 pt on testa (91.81 -> 91.59, within noise).
- pr+ppr on top of gnn recover testa (+0.54) but not more testb; testb of C (90.13) is statistically equal to B (90.19).
- types on top of C: testa -0.16, testb -0.12 (both noise), Reuters128 +1.4 pt (it helps the news domain, KORE50 -1). Stops early (314 iterations vs 561): it learns faster and overfits sooner.
- mw gives the best testb mean (90.35) at the same latency as D; E is statistically tied with C/D on testb and with D on OOD.
- doc_context on top of C: no gain in-domain and hurts Reuters128 (-0.8) and OOD pooled (-0.6): overlaps with gnn context similarity.
- Differences between C, D, E, F on testa/testb (0.1-0.4 pt) are comparable to the seed sd (0.1-0.3 pt): the optional features are largely interchangeable once gnn is in.
- Seed noise: team (A) testb sd is 0.01 pt, gnn configs 0.2-0.3 pt; KORE50 (141 mentions) seed sd is 1-2 pt, so OOD differences between configs are weak evidence.
- Reranker gain shrinks from +1.7 to +0.4 pt testb when the first pass includes gnn+types; gnn and the CE both inject description/context semantics, so they overlap.
- Per-feature importance in D: gnn_coh_gap and gnn_sim lead; types features rank mid (type_n 3.0, type_match 2.9); ppr_gap 3.7.
- Latency: D is about 2x team_yeti (p50 9.3 vs 4.3 ms per document, pure Python run(), no CE); gnn is +0.7 ms, pr+ppr +2.2, types +2.0.
