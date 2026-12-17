# Experiment gate175_alias_train

Issue #175: does dense_gate depend on the prior's source? KB copy whose pem is the alias term plus AIDA train's linked mentions, not cross-fitted (scripts/prepare_prior_kb.py alias+train). No stage-1 cut in any variant. base = G0, config D's dense_gate 0.9; gate_off = G1, dense retrieval for every mention; count_gate = G2, the gate closes only when a pem entry with p >= 0.9 has count >= 1. Chosen on testa by the rule posted before the runs (issue #175 comment 7737433258); no report split is computed here.

commit `901d4e1` (dirty) | config `ec2cb6c9bd639e10` | 2026-12-15T11:12:57-0300 | seeds [0, 1] | 188s | feature cache {'hit': 0, 'extract': 9, 'sliced': 0}

Train: `train` (tag dropout 0.3). **Select**: `testa` (early stopping and model choice; scored here with the tags as given). **Report**: skipped (--select-only) (scored once after the configuration is fixed, never used to choose).
CatBoost {"iterations": 1500, "depth": 6, "learning_rate": 0.05, "loss": "YetiRank", "od_wait": 100, "threads": 8}. Cells: in-KB accuracy in points, mean ± sample sd over 2 seeds, (Δ vs base).

| variant | #feat | testa (select) |
|---|---|---|
| base | 52 | 89.78 ± 0.21 |
| gate_off | 52 | 89.81 ± 0.26 (+0.03) |
| count_gate | 52 | 89.56 ± 0.06 (-0.21) |

AIDA numbers here use the KB's prior `pem`; on the shared Wikidata5M KB that is ReFinED's, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

Columns removed relative to base:
- gate_off: -0
- count_gate: -0
