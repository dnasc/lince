# Execution audit of 2fd0b29: failures, concurrent writes and varied inputs

Question: do the correctness contracts of lince hold under injected failures, concurrent writes
and varied inputs?
Answer: the gate passes, but targeted runs reproduced ten defects (A1 to A10) in persistence,
consistency and input validation. Seven are rated high. The parity, parser and normal-load
checks found no failures.
Status: done, 2026-12-18 23:23:19 to 2026-12-19 00:23:19 UTC on
`2fd0b296d8056c1218f24449114bc5391f4dd8bb`. No fix was made during the audit. The fixes are the
issues in the table below. Claims checked in [claims.md](claims.md).

## Verdict

| ID | Severity | Defect | Issue |
|---|---|---|---|
| A1 | high | `/kb/stats` and a delta job share one DuckDB connection, and the job fails | [#244](https://github.com/dnasc/lince/issues/244) |
| A2 | high | replacing prior weights reuses the old cached index | [#245](https://github.com/dnasc/lince/issues/245) |
| A3 | high | a failure during cross-fitting leaves the fold prior in the KB | [#246](https://github.com/dnasc/lince/issues/246) |
| A4 | high | a delta committed but not published is never published | [#247](https://github.com/dnasc/lince/issues/247) |
| A5 | high | a memory-mapped Rust snapshot changes when its artefact file is rewritten | [#248](https://github.com/dnasc/lince/issues/248) |
| A6 | high | the automatic holdout leaks through the full mention prior | [#249](https://github.com/dnasc/lince/issues/249) |
| A7 | high | Python inference can report an older KB version than the labels it used | [#250](https://github.com/dnasc/lince/issues/250) |
| A8 | medium | job retention deletes running job records | [#251](https://github.com/dnasc/lince/issues/251) |
| A9 | medium | malformed path fields in a delta body return 500, not 400 | [#252](https://github.com/dnasc/lince/issues/252) |
| A10 | high | a failed retraining breaks the previous model bundle | [#253](https://github.com/dnasc/lince/issues/253) |

Severity rates the defect. Wave membership is set by the milestone. Each fix PR must add its
own synthetic regression test under `tests/` and show it failing on 2fd0b29 before the fix. This
review does not copy those tests. The decision entry is `docs/decisions.md`, 2026-12-18, "The execution audit
of 2fd0b29...".

## Setup

- Revision `2fd0b29`, the gate environment (`make sync`), macOS on the development machine.
- All injected failures, training runs and HTTP loads used synthetic KBs in temporary
  directories, or the toy project built from `examples/toy_kg/`. The real Wikidata5M KB was
  used only by the gate's own tests, under the KB lock.
- The scratch harnesses and their logs stay in the audit checkout, under
  `.tmp/audit-hour-20261218/`. They are local evidence, not in the repo. The procedure and key
  raw output for each defect are copied into its issue, and the cross-cutting summary is in
  [Discussion #255](https://github.com/dnasc/lince/discussions/255).

## Measured

### The gate and the checks that passed

| Check | Command (scratch harness) | Result |
|---|---|---|
| gate | `make check` under the KB lock (`run_gate.py`) | exit 0; 1,015 passed, 1 skipped; coverage 96.24% |
| skipped test | `pytest tests/test_gnn.py` | 7 passed, 1 skipped: `torch_geometric` not installed. `gate.log` does not name the gate's skipped test; this reason is inferred from the separate availability run |
| dependencies | `make audit` | pip-audit: no known vulnerabilities; cargo-deny: advisories, bans, licenses, sources ok; warnings for duplicate crates and the missing license field of `model2vec-rs` |
| CLI on the toy | `cli_smoke.py`: `build`, `prior`, `train`, `evaluate`, `disambiguate` | all five exit 0 |
| stateful deltas vs SQL | `stateful_fuzz.py`, seeds 1000 to 1778, 1,200 s | 779 seeds, 27,251 mutation steps, 35,037 SQL/index comparisons, 0 failures |
| Python vs Rust candidates | `rust_differential.py`, seeds 5000 to 12848, 900 s | 784,900 documents, 8,255,716 mentions, 23,547 deltas, 0 failures |
| N-Triples parser | `parser_fuzz.py`, 300 s | 10,032 seeds, 4,012,800 triples, 20,064 comparisons, 0 failures |

The Python-Rust run compares candidates, priors and metadata. It does not compare the
predictions of every trained model. The parser run covers Unicode, JSON-style escapes, plain and
gzip input, language tags and chunk sizes.

### Load without failures

Paced clients against a server on a synthetic KB, with deltas committed during the load. These
are correctness soaks, not throughput benchmarks. The Rust rows use a scratch app factory that
wires the production API, `VersionedEngine` and `RustEngine` to synthetic offline model2vec
artefacts, and asserts that `/health` reports Rust.

| Load | Phases (workers) | Requests | Entity results checked | HTTP errors | Version mismatches | Deltas committed |
|---|---|---:|---:|---:|---:|---:|
| Python, single/batch/mixed (`http_soak.py`) | 6 (1 and 3) | 170,136 | 757,604 | 0 | 0 | 2,250 |
| Rust, mixed (`rust_http_soak.py`, second run) | 4 (1 and 3) | 228,943 | 1,034,013 | 0 | 0 | 2,953 |
| Rust, 128-document batches (`rust_wide_batch.py`) | 2 (1 and 3) | 10,074 | 1,289,472 | 0 | 0 | 1,755 |

None of the three rows had an exception or a delta error. The first Rust soak run was a
4-phase smoke test of the factory (1,912 requests, no errors). It is not counted.

### Reproduced defects

Each run was seen failing; a control shows the boundary of the defect.

- **A1** (`stats_race_minimal.py 30`, `stats_recovery.py`). With a stats client polling, the
  delta job fails with DuckDB `ResourceInUseException` ("connection is busy with another
  call"). This happened at submission 1, 4 and 14 of three reduced trials. A control with no
  stats client committed all 39 deltas. In three recovery trials, a retry with the same
  `batch_id` after stats stopped succeeded, and so did a further delta.
- **A2** (`test_regressions.py`). Swapping the prior weights of one key from 0.9/0.1 to 0.1/0.9
  and reopening the cached index still returns 0.9/0.1. A rebuild without the cache returns
  0.1/0.9.
- **A3** (`test_regressions.py`). An exception injected during feature extraction leaves the
  fold prior, one row at 1.0, where the full prior had two rows at 0.5, on the same
  connection. The Discussion adds that reopening the database shows the same rows; no harness
  or log shows a reopen, so that part is `unverified`.
- **A4** (`crash_recovery.py`, `crash_matrix.py`, `failure_contracts.py`). A writer killed with
  exit 73 after the commit and before `publish` leaves the committed version at 1 and the
  follower at 0. A retry with the same `batch_id` answers `duplicate: true` and the follower
  stays at 0. An unrelated later delta brings it to version 2 with the label. The controls: a
  crash inside the transaction rolls back (version 0 everywhere), and a crash after publication
  lets the follower advance. An `OSError(28)` injected into `publish` marks the job `failed`
  while version 1 is committed.
- **A5** (`rust_snapshot.py`, `rust_snapshot_sensitive.py`). An engine held at KB version 0
  with `mmap=True` sees `kge_coh`, `kge_coh_w` and `kge_gap` change (max difference 4.09) after
  `write_array` rewrites the backing file. With `mmap=False`, nothing changes. A ranker built to
  depend on those columns changes its scores (e.g. Barack Obama -3.04 to -0.22). No winning
  entity changed in these fixtures.
- **A6** (`ml_holdout.py`, seeds 0 and 1). The automatic dev split (8 mentions) scores 100%
  with candidate recall 1.0 under the full prior. With the holdout's labels removed from the
  prior, none of the 8 mentions has a candidate. When the holdout overlaps the training set,
  cross-fitting is turned off (`overlapping_subset_crossfit_enabled: false`).
- **A7** (`test_regressions.py`, `wide_batch.py`). In a controlled interleaving, a label added at
  version 1 after the graph is captured is used, and the result reports `kb_version` 0. With
  128-document batches, the one-worker Python phase had 4,608 version mismatches in 298,112
  entity results. The three-worker phase had none in 459,904. The smaller-batch soaks above
  had none either.
- **A8** (`test_regressions.py`, `default_retention.py`). With the default `KEEP_JOBS = 500`,
  502 submissions are accepted. The record of the first job, still running, is gone, and 500
  records remain. A reduced fixture shows the same.
- **A9** (`input_contracts.py`). `{"added": null}`, `{"added": true}` and `{"removed": 1}` return
  500. The documented contract is a 400 before any job exists. The malformed ops-form bodies
  tested (`ops: null`, `ops: [null]`, a list as `batch_id`, `refresh: "yes"`, a non-object
  body) all return 400.
- **A10** (`retrain_failure.py`). A failure injected after the new stage-1 pruner is saved
  leaves the old ranker and card next to the new pruner. Reopened inference then raises
  "stage-1 pruning model differs from the one used in training". A failure before the pruning
  stage leaves the previous model working.

`test_regressions.py` holds one scratch test per finding. On 2fd0b29 it fails 9 cases (A9
counts three) and passes one control, a valid annotation request (`pytest -p randomly` seed
4260678103). These are intentional regression failures. They are not part of the gate, and the
gate result above is not affected by them.

### Other observations, outside the count

- Corpus offsets: `[0.9, 2.9]` is accepted as `[0, 2]`, `[true, 3]` as `[1, 3]` and
  `["0", "2"]` as `[0, 2]`.
- A lone surrogate (`\ud800`) inside `<entity>` marks returns 500. The same character outside
  the marks returns 200 with a warning.
- Changing `hits_iterations` from 1 to 20 changed no feature column on the synthetic KB
  (`model_card_hits_iterations`: max difference 0.0). The log's `changed_setting_accepted: true`
  is a constant in the harness, so whether the card check accepts the change is `unverified`.

### Known behaviour, not new defects

- A job record left `running` by a killed process stays `running` after restart
  (`crash_recovery.py`, `job_restart`). This is already documented in `docs/own-kg.md`.
- A KB with a higher version than the model card passes the card check with a warning. This is
  already accepted in `docs/decisions.md`. The audit did not rerun it.
- `delete_entity` removes the triples but keeps the entity's prior row, so a prior-based linker
  can still return it (`failure_contracts.py`, `deleted_entity_prior`: 1 row left). Whether that
  is a defect needs a product decision: ids are append-only and the operation is documented as
  triple removal.

## Guessed

These are hypotheses for the fixes, not findings or adopted designs.

- A5 and A7 suggest that the graph, the index and the artefact generations should be owned
  together and captured as one state per request.
- A4 and A10 suggest that multi-file state changes (delta log, model bundle) should be
  recoverable or published atomically after a staged write.
- A6 shows leakage in the synthetic construction tested. It does not estimate any inflation of
  the published AIDA scores, which use the fixed AIDA splits.
- The crash boundaries are injected. How often they happen under real power loss or OOM kills
  was not estimated.
- In A5, the HTTP soaks change labels, not embeddings, so they do not show that a live
  embedding refresh is safe.

## Cleanup

After the audit, 23 recorded localhost ports had no listener or audit driver left, and the
worktree had no tracked change (`check_cleanup.py`).
