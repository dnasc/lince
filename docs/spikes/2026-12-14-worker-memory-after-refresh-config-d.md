# Worker memory after a refresh, config D, concurrent rebuilds

How much private memory does each mapped Rust worker hold after a refresh delta with the shipped
config D, when every worker rebuilds at once? Before the fix 6.2 to 6.6 GiB per worker, 13.1 GiB
for two (four were not run: about 26 GiB on a 16 GiB host). After it 0.9 to 2.5 GiB, 6.0 GiB peak
for four workers. Corrects `2026-12-13-worker-memory-after-refresh.md`.
Status: measured, 2026-12-14, #127.

## Setup

arm64 macOS 27.2.1, 16 GiB, Python 3.12.14. Base `a61e01d`; "before" adds only the bench changes
and the follower fingerprint fix below, "after" is this branch. Wikidata5M (4,818,311 entities),
`data/kb/ranker_combo_D_s0.cbm` (dense potion, FastRP, GNN, fine types, team flags, PageRank and
PPR), native Rust batch backend, `LINCE_MMAP=1`, one APFS scratch clone per group. The delta adds
an alias to Q42; the refresh rewrites its dense, FastRP, GNN, PageRank and team rows. Fine types
are left out of the refresh target: a one-entity refresh rewrites all 3,800,640 typed rows (#138).
After the refresh the harness sends the eight-document batch to all workers at once, so they
rebuild concurrently, and samples each worker's `phys_footprint` every 0.2 s.

```sh
uv run --no-sync python bench/refresh_worker_memory.py \
  --kb data/kb/wd5m.duckdb --card data/kb/ranker_combo_D_s0.cbm.json \
  --descriptions data/kb/descriptions.parquet --model-dir data/raw/models/potion-base-8M \
  --scratch .tmp --lock .tmp/kb.lock --out .tmp/worker-refresh/results.json --workers 1 2 3 4
```

## Measured

Physical footprint in GiB ([raw](../../bench/results/worker_memory_after_refresh_config_d.json)).
"Peak" is the highest sample during the concurrent rebuild; "total" the highest sum over workers.

| Code | Workers | Before refresh | After refresh | Peak per worker | Peak total | Lowest host free |
|---|---:|---:|---:|---:|---:|---:|
| before fix | 1 | 0.64 | 6.44 | 6.44 | 6.44 | 30% |
| before fix | 2 | 0.61–0.64 | 6.19–6.55 | 6.53–6.55 | 13.08 | 30% |
| after fix | 1 | 0.65 | 2.53 | 2.53 | 2.53 | 34% |
| after fix | 2 | 0.61–0.64 | 1.07–2.01 | 1.25–2.45 | 3.62 | 33% |
| after fix | 3 | 0.61–0.64 | 0.88–1.64 | 1.25–2.51 | 5.02 | 30% |
| after fix | 4 | 0.61–0.65 | 0.95–1.73 | 1.25–2.45 | 6.03 | 30% |

Before the fix each worker folded private copies of the dense index (2.47 GB), FastRP
(0.62 GB), GNN z (1.23 GB) and the label index with the delta's overlay (about 1.4 GB:
key, posting and label-text arrays). Two workers held 13.1 GiB private next to about 6.5 GB of
mapped artefacts, more than the host; the 30% free reading came from compression (RSS after the
refresh fell to 0.9–2.5 GiB while the footprint grew).

After the fix one worker per delta folds the index into `<kb>.deltas/folded/` and the others map
it; that worker peaks at 2.5 GiB, the others at 1.25 GiB. All groups returned the same URI digest
before and after the refresh, before and after the fix.

Four workers with config D fit on this host after the fix: 6.0 GiB private at peak plus about
7.7 GB of shared mapped files (base index 1.8, dense 2.5, GNN 1.2, FastRP 0.6, one folded index
1.4, graph files 0.2), with 30% free at the lowest sample. Before it, one worker was the safe count.

## Guessed

The 0.3–0.6 GiB that a follower keeps above its pre-refresh footprint is the second engine
during the swap plus the in-degree, PageRank and fine-type copies each rebuild makes; not
broken down. The builder's extra 0.7–1.3 GiB is the fold itself, partly kept by the allocator
after the arrays are freed; `malloc_zone_pressure_relief` released 0 bytes in one probe.

## Claim check

| Claim | Reported | Checked | Status | Source |
|---|---|---|---|---|
| Before fix, per worker after refresh | 6.19–6.55 GiB | `before_fix[*].after` | Confirmed | raw results |
| After fix, peak total at 4 workers | 6.03 GiB | `after_fix[3].peak_total_footprint_bytes` | Confirmed | raw results |
| Same answers across stages and counts | one digest | `answers_sha256`, `answers_after_sha256` | Confirmed | raw results |
