# Experiment prior_wiki

Issue #215: config D with a mention prior built from the anchor links of the English Wikipedia dump of 2026-12-01 (scripts/build_wiki_prior.py; no AIDA, YAGO or ReFinED file in the pipeline), loaded into a KB copy by scripts/prepare_prior_kb.py file. Variants as in #8: base = config D's settings and prune model (data/kb/prune_potion.cbm, fitted with ReFinED's prior); noprune = no stage-1 cut. Rule fixed before the run: report-only, no variant is chosen; both are reported next to experiments/prior_refined.

commit `a5919cf` | config `87b8f6b00341babc` | 2026-12-17T10:38:48-0300 | seeds [0, 1] | 1336s | feature cache {'hit': 0, 'extract': 12, 'sliced': 0}

Train: `train` (tag dropout 0.3). **Select**: `testa` (early stopping and model choice; scored here with the tags as given). **Report**: `testb`, `kore50`, `reuters128` (scored once after the configuration is fixed, never used to choose).
CatBoost {"iterations": 1500, "depth": 6, "learning_rate": 0.05, "loss": "YetiRank", "od_wait": 100, "threads": 8}. Cells: in-KB accuracy in points, mean ± sample sd over 2 seeds, (Δ vs base).

| variant | #feat | testa (select) | testb (report) | kore50 (report) | reuters128 (report) | OOD pooled (report) |
|---|---|---|---|---|---|---|
| base | 52 | 91.16 ± 0.06 | 89.89 ± 0.00 | 63.83 ± 1.00 | 80.21 ± 0.34 | 77.17 ± 0.09 |
| noprune | 52 | 91.06 ± 0.02 (-0.10) | 89.65 ± 0.05 (-0.24) | 63.83 ± 2.01 (+0.00) | 81.50 ± 1.26 (+1.29) | 78.22 ± 0.65 (+1.05) |

AIDA numbers here use the KB's prior `pem`; on the shared Wikidata5M KB that is ReFinED's, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)).

Columns removed relative to base:
- noprune: -0
