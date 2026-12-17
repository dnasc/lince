# Experiment prune_width

Stage-1 prune width for config D (issue #81). The KORE50 error split (docs/reviews/2026-12-09-kore50-errors) found 10 golds cut by the prune at stage-1 ranks 12-24. Each variant re-extracts the tables with a wider prune_k (it changes the rows, so it is not a slice) and retrains D's ranker on the wider lists. Choice rule, fixed before the run: best mean testa over seeds; prefer the smaller prune_k when its mean is within one seed sd of the best.

commit `7036ab3` | config `43ad52668b2e4479` | 2026-12-10T00:44:42-0300 | seeds [0, 1, 2] | 0s | feature cache {'hit': 18, 'extract': 0, 'sliced': 0}

Train: `train` (tag dropout 0.3). **Select**: `testa` (early stopping and model choice; scored here with the tags as given). **Report**: `testb`, `kore50`, `reuters128` (scored once after the configuration is fixed, never used to choose).
CatBoost {"iterations": 1500, "depth": 6, "learning_rate": 0.05, "loss": "YetiRank", "od_wait": 100, "threads": 8}. Cells: in-KB accuracy in points, mean ± sample sd over 3 seeds, (Δ vs base).

| variant | #feat | testa (select) | testb (report) | kore50 (report) | reuters128 (report) | OOD pooled (report) |
|---|---|---|---|---|---|---|
| base | 52 | 91.97 ± 0.26 | 90.02 ± 0.30 | 57.92 ± 1.08 | 79.54 ± 0.81 | 75.53 ± 0.57 |
| prune_k=20 | 52 | 91.77 ± 0.17 (-0.20) | 90.37 ± 0.18 (+0.35) | 61.70 ± 1.23 (+3.78) | 79.05 ± 0.57 (-0.48) | 75.83 ± 0.68 (+0.31) |
| prune_k=30 | 52 | 91.58 ± 0.11 (-0.39) | 90.21 ± 0.12 (+0.20) | 63.12 ± 0.71 (+5.20) | 79.59 ± 0.80 (+0.05) | 76.54 ± 0.76 (+1.01) |

AIDA numbers here use the KB's prior `pem`; on the shared Wikidata5M KB that is ReFinED's, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

Columns removed relative to base:
- prune_k=20: -0
- prune_k=30: -0
