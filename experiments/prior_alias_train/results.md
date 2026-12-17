# Experiment prior_alias_train

Issue #8: config D without ReFinED's prior. KB copy whose pem is the alias term plus AIDA train's linked mentions, not cross-fitted (scripts/prepare_prior_kb.py alias+train). Variants: base = config D's settings and prune model (data/kb/prune_potion.cbm, fitted with ReFinED's prior); noprune = no stage-1 cut; gate_off = noprune plus dense retrieval for every mention (added after the first runs; their testb had been computed but not read, which cannot be audited; issue #8 comment 7734627697). The rule chosen before the run: per scenario, the variant with the higher mean testa; testb and the OOD corpora are reported for that one only.

commit `8d5277b` (dirty) | config `d0024c702c8bb62b` | 2026-12-15T09:46:48-0300 | seeds [0, 1] | 0s | feature cache {'hit': 18, 'extract': 0, 'sliced': 0}

Train: `train` (tag dropout 0.3). **Select**: `testa` (early stopping and model choice; scored here with the tags as given). **Report**: `testb`, `kore50`, `reuters128` (scored once after the configuration is fixed, never used to choose).
CatBoost {"iterations": 1500, "depth": 6, "learning_rate": 0.05, "loss": "YetiRank", "od_wait": 100, "threads": 8}. Cells: in-KB accuracy in points, mean ± sample sd over 2 seeds, (Δ vs base).

| variant | #feat | testa (select) | testb (report) | kore50 (report) | reuters128 (report) | OOD pooled (report) |
|---|---|---|---|---|---|---|
| base | 52 | 89.72 ± 0.11 | 81.04 ± 0.03 | 37.59 ± 0.00 | 73.91 ± 0.11 | 67.17 ± 0.09 |
| noprune | 52 | 89.78 ± 0.21 (+0.05) | 80.90 ± 0.03 (-0.14) | 38.30 ± 0.00 (+0.71) | 73.67 ± 0.23 (-0.24) | 67.11 ± 0.19 (-0.07) |
| gate_off | 52 | 89.81 ± 0.26 (+0.09) | 80.72 ± 0.22 (-0.32) | 38.30 ± 0.00 (+0.71) | 73.67 ± 0.69 (-0.24) | 67.11 ± 0.56 (-0.07) |

AIDA numbers here use the KB's prior `pem`; on the shared Wikidata5M KB that is ReFinED's, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

Columns removed relative to base:
- noprune: -0
- gate_off: -0
