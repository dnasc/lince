# Experiment norm_lince_testb

Issue #271: the accuracy-protocol report for lince's own mention normalisation, chosen on testa (experiments/norm_lince). base is config D with coref as #274 shipped it (the AGDISTIS steps, pair model t = 0.35, prune_potion_coref.cbm); lince is the same under mention_norm lince with a stage-1 prune model refitted for its candidates (scripts/refit_prune.py). Run before the AGDISTIS code is deleted, so both variants run in one run. Rule, fixed before the run: testb confirms lince when its mean in-KB accuracy over seeds 0 and 1 is at least base - 0.20. KORE50, Reuters-128 and OOD pooled are reported, not part of the rule.

commit `0708e5f` (dirty) | config `639cec73d21efb75` | 2026-12-22T13:09:31-0300 | seeds [0, 1] | 666s | feature cache {'hit': 6, 'extract': 6, 'sliced': 0}

Train: `train` (tag dropout 0.3). **Select**: `testa` (early stopping and model choice; scored here with the tags as given). **Report**: `testb`, `kore50`, `reuters128` (scored once after the configuration is fixed, never used to choose).
CatBoost {"iterations": 1500, "depth": 6, "learning_rate": 0.05, "loss": "YetiRank", "od_wait": 100, "threads": 8}. Cells: in-KB accuracy in points, mean ± sample sd over 2 seeds, (Δ vs base).

| variant | #feat | testa (select) | testb (report) | kore50 (report) | reuters128 (report) | OOD pooled (report) |
|---|---|---|---|---|---|---|
| base | 59 | 92.41 ± 0.26 | 90.55 ± 0.27 | 60.64 ± 1.50 | 77.79 ± 1.03 | 74.61 ± 1.12 |
| lince | 59 | 91.67 ± 0.03 (-0.73) | 90.05 ± 0.13 (-0.51) | 60.64 ± 0.50 (+0.00) | 71.97 ± 0.11 (-5.82) | 69.87 ± 0.19 (-4.74) |

Candidate recall (in-KB mentions whose gold is among the candidates the ranker scores, after the stage-1 cut when there is one), in points:

| variant | testa | testb | kore50 | reuters128 |
|---|---|---|---|---|
| base | 98.83 | 97.96 | 85.11 | 86.43 |
| lince | 98.85 | 97.87 | 84.40 | 81.58 |

AIDA numbers here use the KB's prior `pem`; on the shared Wikidata5M KB that is ReFinED's, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

Columns removed relative to base:
- lince: -0
