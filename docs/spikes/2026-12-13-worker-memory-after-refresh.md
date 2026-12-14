# Worker memory after a refresh

Does an incremental refresh exhaust host memory with four mapped Rust workers on Wikidata5M?
Status: protocol, 2026-12-13, #55.

## Setup

The memory sweep runs Config A with the native Rust batch backend. The worker counts run in order.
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
continues from worker startup through the refreshed batch. A group stops when the host reaches
20% available memory or when memory sampling fails. The report preserves completed measurements
and the reason a group stopped.
