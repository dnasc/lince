# Experiment coref_spike

Issue #272: end-to-end testa of name expansion by rule rewrite, by mention links from a token rule and from a pairwise coreference model (docs/spikes/2026-12-21-mention-coreference.md, decision rule fixed there before this run). Config D without the stage-1 prune model; select-only.

commit `96c13f4` (dirty) | config `e2741776358dce12` | 2026-12-21T23:50:54-0300 | seeds [0, 1] | 775s | feature cache {'hit': 0, 'extract': 15, 'sliced': 0}

Train: `train` (tag dropout 0.3). **Select**: `testa` (early stopping and model choice; scored here with the tags as given). **Report**: skipped (--select-only) (scored once after the configuration is fixed, never used to choose).
CatBoost {"iterations": 1500, "depth": 6, "learning_rate": 0.05, "loss": "YetiRank", "od_wait": 100, "threads": 8}. Cells: in-KB accuracy in points, mean ± sample sd over 2 seeds, (Δ vs base).

| variant | #feat | testa (select) |
|---|---|---|
| base | 52 | 91.70 ± 0.17 |
| none | 52 | 91.22 ± 0.12 (-0.48) |
| tokens | 58 | 91.63 ± 0.00 (-0.07) |
| model | 59 | 91.96 ± 0.05 (+0.26) |
| base_model | 59 | 91.52 ± 0.24 (-0.18) |

Candidate recall (in-KB mentions whose gold is among the candidates the ranker scores, after the stage-1 cut when there is one), in points:

| variant | testa |
|---|---|
| base | 99.11 |
| none | 98.57 |
| tokens | 99.02 |
| model | 99.11 |
| base_model | 99.11 |

AIDA numbers here use the KB's prior `pem`; on the shared Wikidata5M KB that is ReFinED's, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

Columns removed relative to base:
- none: -0
- tokens: -0, +6 (coref_added, coref_cand, coref_has, coref_prior, coref_rank, coref_tokens)
- model: -0, +7 (coref_added, coref_cand, coref_has, coref_p, coref_prior, coref_rank, coref_tokens)
- base_model: -0, +7 (coref_added, coref_cand, coref_has, coref_p, coref_prior, coref_rank, coref_tokens)
