# Claim check: report.md

Each claim against the output of `bench/error_split.py report .tmp/w11-213/dump --corpora
testa,kore50,reuters128` (the commands in report.md), rerun on 2026-12-16.

| claim | reported | found | status | source |
|---|---|---|---|---|
| testa metonymy errors, seed 0 | 157 of 382 | 157 of 382 | confirmed | testa category table |
| testa metonymy max gain, mean of seeds | +3.29 | +3.29 | confirmed | testa category table |
| lowest 10% of testa (s0) hold the errors | 44.8%, 132 rerankable | 44.8%, 132 | confirmed | testa gate table, model 0 |
| margin < 1 on testa (s0) | 8.1% of mentions, 45.8% of errors | 8.1%, 45.8% | confirmed | testa margin table |
| no testa mention scores below 0 (s0) | min 0.52 | decile 1 starts at 0.52 | confirmed | testa deciles |
| results-row mentions on testa, accuracy | 798, 91.2% | 798, 0.912 | confirmed | testa "results-row mentions" line of `report` |
| metonymy / team errors on results rows (s0) | 39 / 7 | 39 / 7 | confirmed | testa category table |
| Reuters-128 no-candidate errors (s0) | 58 of 126, all missing from the prior | 58 of 126, 58 | confirmed | Reuters category table and probes |
| KORE50 recall misses (s0) | 24 of 58 | 14 + 10 of 58 | confirmed | KORE50 bucket table |
| KORE50 lowest 40% hold the errors | 69% | 69.0% | confirmed | KORE50 gate table, model 0 |
| collect checks | mismatches [0, 0]; counts equal eval.json | same | confirmed | collect log |
| hand check of categories | 5 per category | not printed by `report` | unverified | an ad hoc sample; judgement, not a count |
| KORE50 first names / surnames linked | 11 of 31 / 20 of 38 | 11 of 31 / 20 of 38 | confirmed | KORE50 "by mention kind" table |
