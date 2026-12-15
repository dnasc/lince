# Experiment prior_none

Issue #8: config D without ReFinED's prior. KB copy without a pem table (scripts/prepare_prior_kb.py none). Variants: base = config D's settings and prune model (data/kb/prune_potion.cbm, fitted with ReFinED's prior); noprune = no stage-1 cut. The rule chosen before the run: per scenario, the variant with the higher mean testa; testb and the OOD corpora are reported for that one only.

commit `9a19a01` (dirty) | config `fcc5ddd746ba66d1` | 2026-12-15T09:04:13-0300 | seeds [0, 1] | 385s | feature cache {'hit': 0, 'extract': 12, 'sliced': 0}

Train: `train` (tag dropout 0.3). **Select**: `testa` (early stopping and model choice; scored here with the tags as given). **Report**: `testb`, `kore50`, `reuters128` (scored once after the configuration is fixed, never used to choose).
CatBoost {"iterations": 1500, "depth": 6, "learning_rate": 0.05, "loss": "YetiRank", "od_wait": 100, "threads": 8}. Cells: in-KB accuracy in points, mean ± sample sd over 2 seeds, (Δ vs base).

| variant | #feat | testa (select) | testb (report) | kore50 (report) | reuters128 (report) | OOD pooled (report) |
|---|---|---|---|---|---|---|
| base | 52 | 78.31 ± 0.08 | 78.86 ± 0.05 | 54.96 ± 1.50 | 74.64 ± 0.23 | 70.99 ± 0.09 |
| noprune | 52 | 78.25 ± 0.00 (-0.05) | 79.05 ± 0.10 (+0.19) | 56.03 ± 1.00 (+1.06) | 75.12 ± 0.23 (+0.48) | 71.58 ± 0.37 (+0.59) |

Columns removed relative to base:
- noprune: -0
