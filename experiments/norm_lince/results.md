# Experiment norm_lince

Issue #271, step 2: lince's own mention normalisation (mention_norm lince, src/lince/core/mention.py: NFKC labels, exact matches on the folded key, Kondrak's n-gram similarity over folded forms, a possessive retry; no corporate-affix strip, no re-casing) against the inherited AGDISTIS steps, on config D with the pairwise coreference model (#274), which now does name expansion. The stage-1 prune model is bound to the normalisation, so the choice is made without it: base_noprune against lince. base is config D with coref as shipped, with its prune model, for reference. Rule, fixed before the run (owner, 2026-12-21): lince becomes the default if its mean testa over seeds 0 and 1 is at least base_noprune - 0.10 and its candidate recall at least base_noprune recall - 0.05; it is called an improvement only at +0.20 or more. Select-only.

commit `dd53876` | config `ebed9dc1d1297dea` | 2026-12-22T12:53:55-0300 | seeds [0, 1] | 852s | feature cache {'hit': 3, 'extract': 6, 'sliced': 0}

Train: `train` (tag dropout 0.3). **Select**: `testa` (early stopping and model choice; scored here with the tags as given). **Report**: skipped (--select-only) (scored once after the configuration is fixed, never used to choose).
CatBoost {"iterations": 1500, "depth": 6, "learning_rate": 0.05, "loss": "YetiRank", "od_wait": 100, "threads": 8}. Cells: in-KB accuracy in points, mean ± sample sd over 2 seeds, (Δ vs base).

| variant | #feat | testa (select) |
|---|---|---|
| base | 59 | 92.41 ± 0.26 |
| base_noprune | 59 | 91.81 ± 0.23 (-0.60) |
| lince | 59 | 91.88 ± 0.15 (-0.52) |

Candidate recall (in-KB mentions whose gold is among the candidates the ranker scores, after the stage-1 cut when there is one), in points:

| variant | testa |
|---|---|
| base | 98.83 |
| base_noprune | 99.11 |
| lince | 99.11 |

AIDA numbers here use the KB's prior `pem`; on the shared Wikidata5M KB that is ReFinED's, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

Columns removed relative to base:
- base_noprune: -0
- lince: -0
