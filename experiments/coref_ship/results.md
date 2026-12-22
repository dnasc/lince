# Experiment coref_ship

Issue #274: the accuracy-protocol report for name expansion by the pairwise coreference model (#272 chose it on testa). Full config D (base: the AGDISTIS rewrite, the shipped prune model) against D with the model's links in place of the rewrite, the pair model refitted with numeric tags (data/kb/coref_pair.cbm, threshold 0.35, the testa F1 maximum) and the prune model refitted for those candidates (scripts/refit_prune.py). Rule, fixed before the run: testb confirms the model when its mean in-KB accuracy over seeds 0 and 1 is at least the base's, both from this run. KORE50 and Reuters-128 are reported, not part of the rule.

commit `f6fca75` | config `b3c1472c06f3f046` | 2026-12-22T11:24:03-0300 | seeds [0, 1] | 334s | feature cache {'hit': 0, 'extract': 6, 'sliced': 6}

Train: `train` (tag dropout 0.3). **Select**: `testa` (early stopping and model choice; scored here with the tags as given). **Report**: `testb`, `kore50`, `reuters128` (scored once after the configuration is fixed, never used to choose).
CatBoost {"iterations": 1500, "depth": 6, "learning_rate": 0.05, "loss": "YetiRank", "od_wait": 100, "threads": 8}. Cells: in-KB accuracy in points, mean ± sample sd over 2 seeds, (Δ vs base).

| variant | #feat | testa (select) | testb (report) | kore50 (report) | reuters128 (report) | OOD pooled (report) |
|---|---|---|---|---|---|---|
| base | 52 | 92.07 ± 0.29 | 90.11 ± 0.35 | 57.80 ± 1.50 | 79.97 ± 0.46 | 75.86 ± 0.09 |
| model | 59 | 92.41 ± 0.26 (+0.34) | 90.55 ± 0.27 (+0.44) | 60.64 ± 1.50 (+2.84) | 77.79 ± 1.03 (-2.18) | 74.61 ± 1.12 (-1.25) |

Candidate recall (in-KB mentions whose gold is among the candidates the ranker scores, after the stage-1 cut when there is one), in points:

| variant | testa | testb | kore50 | reuters128 |
|---|---|---|---|---|
| base | 98.89 | 97.85 | 82.98 | 89.34 |
| model | 98.83 | 97.96 | 85.11 | 86.43 |

AIDA numbers here use the KB's prior `pem`; on the shared Wikidata5M KB that is ReFinED's, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

Columns removed relative to base:
- model: -0, +7 (coref_added, coref_cand, coref_has, coref_p, coref_prior, coref_rank, coref_tokens)
