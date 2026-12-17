# Experiment prune_s1_oof

prune_s1 (#85) with out-of-fold stage-1 for the training rows (issue #87). The train table of each "oof" variant is built document by document from the extraction with the fold prune model that held the document out (data/kb/prune_potion_oof, scripts/train_prune_oof.py: 5 document folds over AIDA train, the shipped prune model's recipe with its tree count, no early stopping). That model gives both the prune_k cut and the stage1 columns, as the shipped model does for an unseen document at serving time. Early-stopping (testa) and report tables use the shipped model, data/kb/prune_potion.cbm. Choice rule, fixed before the run: best mean testa over seeds; among the variants whose mean testa is within one seed sd (sample sd of the best variant) of the best, choose the simplest, in this order: base (prune_k 10, 52 columns, shipped cut) < prune_k=10 oof < prune_k=10 oof +stage1 < prune_k=30 oof < prune_k=30 oof +stage1. A stage1 variant that is chosen is reported; the shipped default changes only by the owner's decision.

commit `9816f2e` | config `de5d26d037ddc77f` | 2026-12-10T12:32:52-0300 | seeds [0, 1, 2] | 910s | feature cache {'hit': 0, 'extract': 26, 'sliced': 0}

Train: `train` (tag dropout 0.3). **Select**: `testa` (early stopping and model choice; scored here with the tags as given). **Report**: `testb`, `kore50`, `reuters128` (scored once after the configuration is fixed, never used to choose).
CatBoost {"iterations": 1500, "depth": 6, "learning_rate": 0.05, "loss": "YetiRank", "od_wait": 100, "threads": 8}. Cells: in-KB accuracy in points, mean ± sample sd over 3 seeds, (Δ vs base).

| variant | #feat | testa (select) | testb (report) | kore50 (report) | reuters128 (report) | OOD pooled (report) |
|---|---|---|---|---|---|---|
| base | 52 | 91.97 ± 0.26 | 90.02 ± 0.30 | 57.92 ± 1.08 | 79.54 ± 0.81 | 75.53 ± 0.57 |
| prune_k=10 oof | 52 | 92.03 ± 0.18 (+0.06) | 90.18 ± 0.22 (+0.17) | 59.34 ± 0.41 (+1.42) | 79.05 ± 0.25 (-0.48) | 75.39 ± 0.23 (-0.13) |
| prune_k=10 oof +stage1 | 54 | 92.38 ± 0.10 (+0.41) | 89.10 ± 0.27 (-0.92) | 58.63 ± 1.08 (+0.71) | 78.89 ± 0.57 (-0.65) | 75.13 ± 0.26 (-0.39) |
| prune_k=30 oof | 52 | 91.65 ± 0.13 (-0.32) | 90.30 ± 0.18 (+0.29) | 62.88 ± 0.41 (+4.96) | 79.91 ± 0.34 (+0.38) | 76.75 ± 0.33 (+1.23) |
| prune_k=30 oof +stage1 | 54 | 91.97 ± 0.44 (+0.00) | 88.90 ± 0.24 (-1.12) | 59.81 ± 1.78 (+1.89) | 78.73 ± 0.09 (-0.81) | 75.22 ± 0.40 (-0.31) |

AIDA numbers here use the KB's prior `pem`; on the shared Wikidata5M KB that is ReFinED's, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

Columns removed relative to base:
- prune_k=10 oof: -0
- prune_k=10 oof +stage1: -0, +2 (stage1_gap, stage1_score)
- prune_k=30 oof: -0
- prune_k=30 oof +stage1: -0, +2 (stage1_gap, stage1_score)
