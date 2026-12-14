# Worker memory after a refresh

Does an incremental refresh exhaust host memory with four mapped Rust workers on Wikidata5M?
It did: each worker's private footprint grew from about 0.4 to 4.6–5.0 GiB, about 19 GiB for four
workers on a 16 GiB host; the 27% free reading came from compression, not headroom.
Status: corrected by `2026-12-14-worker-memory-after-refresh-config-d.md` (#127), which measures
config D with concurrent rebuilds and the fix. Measured 2026-12-13, #55.

## Setup

Measured on arm64 macOS 27.2.1 (16 GiB), Python 3.12.14, with serving code at `14424cc`
and the scratch-isolated harness at `5d300de`. The Wikidata5M snapshot held 4,818,311 entities
at version 0 (the shared index fingerprint). The memory sweep runs Config A with the native Rust batch backend. The worker counts run in order.
Each group reads one APFS scratch clone of Wikidata5M and its artefacts. Each worker listens on
its own loopback port so the harness can verify one native batch result per PID before and after
the refresh. The mutation adds an alias to an existing item and publishes its dense patch. The
report includes the actual row counts for dense and FastRP. FastRP may report zero changed rows
for an existing connected item. The first eight AIDA testb documents must produce the same URI
answers in both stages and across worker counts. The source data stays read-only.

Run from the main checkout on macOS. The source DuckDB must be checkpointed and closed to
writers, with matching index and graph snapshots. Keep the source artefacts quiescent for the
sweep. The scratch directory must be on the same APFS volume as the source data.

```sh
uv run --no-sync python bench/refresh_worker_memory.py \
  --kb data/kb/wd5m.duckdb --card data/kb/ranker_combo_A_s0.cbm.json \
  --descriptions data/kb/descriptions.parquet --model-dir data/raw/models/potion-base-8M \
  --scratch .tmp --lock .tmp/kb.lock --out .tmp/worker-refresh/results.json
```

The report stores RSS and macOS physical footprint separately for each worker at both stages.
RSS includes shared resident mappings. Compare the per-worker physical footprint and the minimum
host headroom as separate quantities. The memory guard starts after scratch preparation and
continues from worker startup through the refreshed batch. A group stops when a host memory sample
reads 20% available or lower, or when sampling fails. The report preserves completed measurements
and the reason a group stopped. The batch probes initialise and refresh workers sequentially.
The samples represent sequential rebuilds after one alias refresh and short batch probes on one
host.

## Measured

The table shows per-worker ranges in GiB. Host headroom is the minimum sample for each group.
[Raw results](../../bench/results/worker_memory_after_refresh.json) preserve the measurements by PID
and the answer digest.

| Workers | RSS before | RSS after | Footprint before | Footprint after | Lowest host headroom |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.76 | 0.96 | 0.40 | 5.05 | 28% |
| 2 | 4.48–4.51 | 0.02–1.18 | 0.36–0.39 | 4.82–5.02 | 28% |
| 4 | 3.74–3.78 | 0.01–0.98 | 0.36–0.39 | 4.58–4.79 | 27% |

Each group published one densely encoded row and zero FastRP row changes. All workers served
version 0 before the refresh and version 1 after it. All three groups returned the same URI
digest on both versions and retained the same worker processes throughout. The lowest host sample
was 7 percentage points above the 20% threshold for switching to versioned mmap; that
threshold read compressed memory as free (see the status line).

## Claim check

| Claim | Reported | Checked | Status | Source |
|---|---|---|---|---|
| All worker counts finished | 1, 2 and 4 | All three groups have two complete PID samples | Confirmed | Raw results, `workers`, `before`, `after` |
| After-refresh row changes | Dense 1, FastRP 0 | Same nested counts for all groups | Confirmed | Raw results, `refresh.refresh` |
| URI parity across stages and counts | One digest | Each round checks before vs. after; the three digests agree | Confirmed | Raw results, `answers_sha256` |
