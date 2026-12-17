# Experiment anchor_training

Issue #4: does adding Wikipedia anchor mentions (BLINK pretraining rows, one mention per document, no NER tag, named-entity mentions only, at most 50 per entity) to AIDA train improve config D's ranker? 18k anchors (about 1x the AIDA train mentions) and 180k (about 10x), appended to the train rows only; candidates, columns, early stopping and scoring as in the base. The corpora are built by scripts/prepare_anchor_corpus.py (command in docs/spikes/2026-12-14-anchor-training.md).

commit `183735d` | config `b311e4bbc0d7fa8d` | 2026-12-14T20:50:30-0300 | seeds [0, 1] | 0s | feature cache {'hit': 8, 'extract': 0, 'sliced': 0}

Train: `train` (tag dropout 0.3). **Select**: `testa` (early stopping and model choice; scored here with the tags as given). **Report**: `testb`, `kore50`, `reuters128` (scored once after the configuration is fixed, never used to choose).
CatBoost {"iterations": 1500, "depth": 6, "learning_rate": 0.05, "loss": "YetiRank", "od_wait": 100, "threads": 8}. Cells: in-KB accuracy in points, mean ± sample sd over 2 seeds, (Δ vs base).

| variant | #feat | testa (select) | testb (report) | kore50 (report) | reuters128 (report) | OOD pooled (report) |
|---|---|---|---|---|---|---|
| base | 52 | 92.07 ± 0.29 | 90.11 ± 0.35 | 57.80 ± 1.50 | 79.97 ± 0.46 | 75.86 ± 0.09 |
| anchors_18k | 52 | 91.51 ± 0.14 (-0.55) | 89.75 ± 0.19 (-0.36) | 60.28 ± 1.00 (+2.48) | 79.24 ± 0.57 (-0.73) | 75.72 ± 0.28 (-0.13) |
| anchors_180k | 52 | 91.55 ± 0.08 (-0.51) | 89.79 ± 0.02 (-0.33) | 62.06 ± 0.50 (+4.26) | 79.97 ± 0.46 (+0.00) | 76.64 ± 0.47 (+0.79) |

AIDA numbers here use the KB's prior `pem`; on the shared Wikidata5M KB that is ReFinED's, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

Columns removed relative to base:
- anchors_18k: -0
- anchors_180k: -0
