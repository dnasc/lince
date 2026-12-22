# Claim check: report.md

Each claim in report.md was checked against the raw output of the audit harnesses on
2026-12-21. Those files are local evidence in the audit checkout under
`.tmp/audit-hour-20261218/` and are not in the repo. The table names the file each value comes
from. The claim table in Discussion #255 copied each reported value into its "found" column and
was not an independent check, so this table replaces it.

| claim | reported | found | status | source |
|---|---|---|---|---|
| gate | exit 0, 1,015 passed, 1 skipped, 96% | returncode 0; "1015 passed, 1 skipped"; total 96.24% | confirmed | `gate.json`, `gate.log` |
| skip reason | `torch_geometric` missing | `gate.log` does not name the skipped test; `tests/test_gnn.py:130` skips for `torch_geometric.nn` in the separate run | partial | `gnn-availability.log` |
| dependency audit | no vulnerabilities; cargo-deny ok with warnings | "No known vulnerabilities found"; "advisories ok, bans ok, licenses ok, sources ok"; duplicate and no-license-field warnings | confirmed | `dependency-audit.log` |
| CLI smoke | five commands exit 0 | build, prior, train, evaluate, disambiguate: returncode 0 | confirmed | `cli-results.json` |
| stateful run | 779 seeds, 27,251 steps, 35,037 comparisons, 0 failures | same; seeds 1000 to 1778 | confirmed | `stateful-summary.json`, `stateful_fuzz.py` |
| Python/Rust candidates | 784,900 documents, 8,255,716 mentions, 23,547 deltas, 0 failures | same; seeds 5000 to 12848 | confirmed | `rust-differential-summary.json` |
| parser | 4,012,800 triples, 20,064 comparisons, 0 failures | same; 10,032 seeds | confirmed | `parser-summary.json` |
| Python soak | 6 phases, 170,136 requests, 757,604 results, all errors 0 | sums of the 6 rows: 170,136 / 757,604; 2,250 deltas committed; every error column 0 | confirmed | `soak-results.jsonl` |
| Rust soak | 4 phases, 228,943 requests, 1,034,013 results, all errors 0 | the second 4-row run sums to 228,943 / 1,034,013; an earlier 4-row run (1,912 requests) is not counted | confirmed | `rust-soak-results.jsonl` |
| Rust 128-document batches | 1,289,472 results, no mismatch | 702,976 + 586,496 = 1,289,472; 0 mismatches | confirmed | `rust-wide-results.jsonl` |
| A1 | failures at submissions 1, 4, 14; control 39 deltas; 3 recoveries | phases 0 to 2: committed 0, 3, 13 before the failure (targets 1, 4, 14); control committed 39 of 39; 3 trials with retry and follow-up `done` | confirmed | `stats-race-results.jsonl`, `stats_recovery.log` |
| A1 cause | DuckDB connection busy | every failed job: `ResourceInUseException ... connection is busy with another call` | confirmed | `stats_recovery.log` |
| A2 | cached index keeps 0.9/0.1 after the swap | asserted `[(5, 0.9), (4, 0.1)]`, got `[(4, 0.9), (5, 0.1)]` | confirmed | `regressions.log` |
| A3 | fold prior (one row at 1.0) left instead of two rows at 0.5 | got `[(5, 1.0)]`, expected `[(4, 0.5), (5, 0.5)]` | confirmed | `regressions.log` |
| A3, after reopening | same after reopening the database | the scratch test reads the same connection; no harness or log reopens the database | not found: marked unverified in the report | `test_regressions.py` |
| A4 crash | exit 73; durable 1, follower 0; duplicate retry does not heal; later delta does | exit 73, durable 1, follower 0, retry `duplicate: true`, after retry 0; after an unrelated delta version 2 with the label | confirmed | `crash_recovery.log` |
| A4 controls | inside the transaction: rollback; after publication: follower advances | `inside_transaction`: durable 0, follower 0; `after_publication`: both 1 | confirmed | `crash_matrix.log` |
| A4 ENOSPC | job `failed` while committed | `job_status: failed`, `durable_version: 1`, label present | confirmed | `failure_contracts.log` |
| A5 | three KGE columns change under mmap; RAM unchanged; winners unchanged | `mmap: true`: `kge_coh`, `kge_coh_w`, `kge_gap`, max 4.089; `mmap: false`: none; same winning URIs | confirmed | `rust_snapshot.log`, `rust_snapshot_sensitive.log` |
| A5 sensitive ranker | scores change | Barack Obama -3.038 to -0.221; every score becomes -0.221 | confirmed | `rust_snapshot_sensitive.log` |
| A6 | 100% on 8 holdout mentions, two seeds; 0 candidates without their labels; overlap disables cross-fitting | seeds 0 and 1: accuracy 1.0, recall 1.0, `dev_mentions` 8; 8 of 8 with 0 candidates; `overlapping_subset_crossfit_enabled: false` | confirmed | `ml_holdout.log` |
| A7 interleaving | label from version 1, `kb_version` 0 | uri Berlin, `Trace(kb_version=0)` | confirmed | `regressions.log` |
| A7 load | 4,608 of 298,112 (1 worker); 0 of 459,904 (3 workers) | same | confirmed | `wide-batch-results.jsonl` |
| A8 | 502 accepted, the running record gone, 500 left | `accepted_jobs` 502, `first_running_record` null, `records_on_disk` 500 | confirmed | `default_retention.log` |
| A9 | three bodies return 500; ops-form errors return 400 | `added: null`, `added: true`, `removed: 1`: 500; the six ops-form and non-object bodies: 400 | confirmed | `input_contracts.log` |
| A10 | failure after the pruner: inference raises; failure before: model works | `ranker` boundary: "stage-1 pruning model differs...", pruner changed; `prune` boundary: same prediction, no error | confirmed | `retrain_failure.log` |
| scratch regressions | 9 failing cases, 1 passing control | "9 failed, 1 passed"; seed 4260678103 | confirmed | `regressions.log` |
| corpus offsets | 0.9/2.9 to 0/2; booleans coerced | also `["0", "2"]` accepted as `[0, 2]` | partial: the report now lists all three | `input_contracts.log` |
| lone surrogate | 500 inside annotated text | `<entity>\ud800</entity>`: 500; `\ud800` alone: 200 | confirmed | `input_contracts.log` |
| hits setting | (Discussion: not stated) | `changed_setting_accepted` is a constant in the harness | unverified | `input_contracts.py:29` |
| running job after a crash | stays `running` | `before` and `after_recreate`: `["running", "queued"]` | confirmed | `crash_recovery.log` |
| card check, higher KB version | passes with a warning, accepted | no audit log; the rule is in `docs/decisions.md` (model card entry) | not reproduced, documented | `docs/decisions.md` |
| `delete_entity` prior | prior row kept | `remaining_prior_rows: 1`; same winner before and after | confirmed | `failure_contracts.log` |
| cleanup | 23 ports, nothing left | `audited_ports` 23, empty listener and driver lists, empty worktree status | confirmed | `cleanup.json` |
