# Experiment norm_ablation

Issue #271, step 1: what each inherited mention-normalisation step contributes to config D. Each variant switches one step off and retrains: heuristic_expansion (a mention contained in a longer earlier mention takes that mention's label), affix_clean (strip a fixed list of English corporate suffixes), label_preprocess (re-case, drop "#,.", "_"/"-" to space, camelCase split, on the mention and on candidate labels before the exact/fuzzy comparison), the fuzzy pass (threshold above 1, so only exact label matches count) and all three steps at once. Select-only: no variant is chosen here; the table feeds the design of our own normalisation. All variants run without the stage-1 prune model.

commit `9ac7a74` (dirty) | config `2da1553a2d80bb11` | 2026-12-21T22:40:35-0300 | seeds [0, 1] | 1192s | feature cache {'hit': 0, 'extract': 18, 'sliced': 0}

Train: `train` (tag dropout 0.3). **Select**: `testa` (early stopping and model choice; scored here with the tags as given). **Report**: skipped (--select-only) (scored once after the configuration is fixed, never used to choose).
CatBoost {"iterations": 1500, "depth": 6, "learning_rate": 0.05, "loss": "YetiRank", "od_wait": 100, "threads": 8}. Cells: in-KB accuracy in points, mean ± sample sd over 2 seeds, (Δ vs base).

| variant | #feat | testa (select) |
|---|---|---|
| base | 52 | 91.70 ± 0.17 |
| no_expansion | 52 | 91.22 ± 0.12 (-0.48) |
| no_affix | 52 | 91.77 ± 0.41 (+0.06) |
| no_preprocess | 52 | 91.63 ± 0.12 (-0.07) |
| no_fuzzy | 52 | 91.73 ± 0.20 (+0.02) |
| none | 52 | 91.05 ± 0.09 (-0.65) |

Candidate recall (in-KB mentions whose gold is among the candidates the ranker scores, after the stage-1 cut when there is one), in points:

| variant | testa |
|---|---|
| base | 99.11 |
| no_expansion | 98.57 |
| no_affix | 99.11 |
| no_preprocess | 99.11 |
| no_fuzzy | 99.11 |
| none | 98.59 |

AIDA numbers here use the KB's prior `pem`; on the shared Wikidata5M KB that is ReFinED's, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

Columns removed relative to base:
- no_expansion: -0
- no_affix: -0
- no_preprocess: -0
- no_fuzzy: -0
- none: -0
