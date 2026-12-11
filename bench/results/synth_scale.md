# Synthetic KG scale on a 16 GiB host

How large can a generated KG get on this host, and what drives the cost at fixed entity count?
The full pipeline ran at 5M. At 20M, the build reached the DuckDB spill budget.
Status: benchmark for #92, 2026-12-11. The results cover the project fast profile with lexical retrieval, coarse typing and a trained ranker.

## Setup and commands

- Host: arm64 macOS 27.2.1 with 16 GiB RAM. Lince base `bbae384`, DuckDB 2.0.1. Each phase ran in a fresh process under the same KB lock. Timings exclude waiting for that lock. RSS comes from the process high-water mark.
- Seed 17, 2,048 topics, five entities per shared first name and 120 documents in each train/dev/test split. Each document has four mentions, including the generator's NIL cases. N counts the named entities. The serving KB also contains eight type nodes.
- The build stages N-Triples, loads DuckDB, builds coarse types, forms an alias-only prior and materializes the lexical index and CSR. It excludes generator time and separately timed ranker training. The fast profile uses no dense or KGE artefacts, so the Rust backend can serve the same ranker as Python.
- Serving calls the FastAPI routes in process. Startup includes loading the project and warming the Python ranker. The mapped run also touches the mapped index and CSR, as the server does. The first Rust batch includes lazy engine construction. Warm Rust rates use batches of up to 32, one Rust thread, and the median of three complete passes. Single-document Rust latency uses the batch route with one document per request. There is no TCP transport in these measurements.
- The delta phase adds labels, types and edges for 10, 1,000 and 20,000 new entities in successive versions and removes one generated edge per addition. Apply time excludes the timed refresh callback. It includes committing the delta, patching the in-process state and publishing the version. The refresh recomputes coarse type rows. Engine pickup rebuilds the Rust engine for the published version.

```sh
mkdir -p .tmp/scale-results
n=1000000
variant=base
for phase in generate build train heap mmap delta; do
    uv run python bench/synth_scale.py "$phase" ".tmp/scale-$variant-$n" \
        --entities "$n" --variant "$variant" --lock .tmp/kb.lock \
        --json ".tmp/scale-results/$variant-$n-$phase.json"
done
```

Repeat with `--variant high-degree` and `--variant high-ambiguity` at 1M. The former changes the degree exponent from 2.1 to 1.3. The latter changes the shared first-name pool from 5 entities to 20. Hold the other generator parameters fixed. Use `--duckdb-memory 5GB --duckdb-threads 2 --duckdb-temp 15GB --max-rss-gib 8` for the 5M phases. The 1M builds used DuckDB defaults. Pass the same absolute lock path when working across checkouts.

## Measured

### Build

| Workload | Graph edges | Build s | Peak RSS GiB | DuckDB GiB | Index and CSR GiB |
|---|---:|---:|---:|---:|---:|
| 1M base | 3,378,645 | 20.0 | 3.54 | 0.55 | 0.25 |
| 1M high degree | 10,089,347 | 30.7 | 4.64 | 0.58 | 0.28 |
| 1M high ambiguity | 3,378,645 | 18.5 | 4.56 | 0.46 | 0.25 |
| 5M base | 16,920,438 | 197.9 | 5.32 | 2.80 | 1.27 |

A second clean build for cold service measurements took 20.5 s (4.49 GiB peak) at 1M and 192.6 s (6.12 GiB) at 5M. The 5M build used the configured DuckDB spill budget and two threads. Its wall time and RSS are conditional on those limits.

### Service

| Workload | Index | Startup s | Startup peak GiB | First Rust batch ms | Python single p50 / p95 ms | Rust single p50 / p95 ms | Rust batch docs/s |
|---|---|---:|---:|---:|---:|---:|---:|
| 1M base | heap | 0.250 | 0.57 | 6.3 | 1.76 / 2.16 | 0.66 / 0.74 | 21,575 |
| 1M base | mmap | 0.241 | 0.56 | 4.3 | 1.79 / 2.15 | 0.69 / 0.86 | 18,867 |
| 1M high degree | heap | 0.260 | 0.66 | 6.1 | 1.82 / 2.15 | 0.69 / 0.76 | 15,534 |
| 1M high degree | mmap | 0.271 | 0.66 | 6.2 | 1.92 / 2.30 | 0.69 / 0.88 | 13,999 |
| 1M high ambiguity | heap | 0.236 | 0.56 | 9.0 | 2.15 / 2.57 | 0.70 / 0.78 | 14,704 |
| 1M high ambiguity | mmap | 0.222 | 0.56 | 5.6 | 2.14 / 2.53 | 0.69 / 0.76 | 14,958 |
| 5M base | heap | 0.836 | 2.26 | 9.7 | 2.08 / 3.23 | 0.75 / 1.40 | 17,251 |
| 5M base | mmap | 0.679 | 2.26 | 4.7 | 2.14 / 2.64 | 0.71 / 1.00 | 17,733 |

### Updates

Each cell is apply / refresh / engine pickup in ms. These are three successive deltas against each build.

| Workload | +10 entities | +1,000 entities | +20,000 entities |
|---|---:|---:|---:|
| 1M base | 56 / 193 / 248 | 80 / 221 / 249 | 389 / 655 / 435 |
| 1M high degree | 76 / 209 / 326 | 108 / 240 / 319 | 449 / 1,183 / 523 |
| 1M high ambiguity | 51 / 190 / 217 | 79 / 215 / 223 | 403 / 648 / 402 |
| 5M base | 340 / 2,120 / 2,059 | 428 / 2,128 / 2,023 | 878 / 2,901 / 2,072 |

At 1M, lowering the degree exponent nearly tripled the stored graph edges and raised build time from 20.0 to 30.7 s. With the base graph size and four times as many entities per shared name, Python's single-document median rose from 1.76 to 2.15 ms and warm Rust batch throughput fell from 21.6k to 14.7k docs/s in heap mode. That condition also trained a prune model, whereas the five-entity condition stayed within the configured prune width. Its throughput therefore includes the cost of pruning. The different mention texts and candidates are part of the variant.

Mapped prewarm reduced startup time in both base sizes in these runs. It left startup peak RSS close to heap mode. A fresh process can still see files in the operating system's cache. Repeats within a process measure warm variability. All documents have four mentions, so they do not measure the many-mention per-document memory behavior in [#80](https://github.com/dnasc/lince/issues/80).

## Host limits

The 20M generator produced 19.69 GiB of N-Triples in 344.6 s at 0.06 GiB peak RSS. Its build uses two DuckDB threads, a 5 GB DuckDB memory limit and a 30 GB spill cap. The phase watchdog reserves 10 GiB of free space and stops at 8 GiB process peak RSS. These are workload bounds for this 16 GiB host.

The 20M build stopped after 430.3 s while inserting derived rows in DuckDB. DuckDB reported an `OutOfMemoryException` for a 64 KiB block it could no longer spill. The error identifies the full temporary spill budget, 27.9 GiB out of 27.9 GiB as DuckDB reports it. The process peaked at 4.34 GiB RSS, and the filesystem's lowest sampled free space was 10.95 GiB. The build reached the storage boundary before the RSS guard. Training, serving and delta phases require the built KB and did not run at that size.

The 50M run stopped at preflight. Ten times the 5M source and final project sizes is an estimated 93.4 GiB even before transient spill. The volume had 59.5 GiB available before the 20M attempt. This estimate uses the same uncompressed N-Triples input and stock project build.

[Raw stage timings, counters and stop record](synth_scale.json) include the replicate service runs and the 20M failure. All measurements apply to the stated input format, serving profile and resource budgets.

## Claim check

| Claim | Reported | Checked | Status | Source |
|---|---|---|---|---|
| 1M and 5M build peaks | 3.54 and 5.32 GiB | 3,799,285,760 and 5,713,166,336 bytes | Confirmed | `base-1m-build`, `base-5m-build` |
| 5M starts with both index modes | 0.836 s heap, 0.679 s mapped | Same rounded startup values, KB version zero | Confirmed | `replicate-5000000-heap`, `replicate-5000000-mmap` |
| Degree variation raises edge count | 3.38M to 10.09M | 3,378,645 to 10,089,347 | Confirmed | `base-1m-build`, `high-degree-1m-build` |
| 5M +20k delta | 878 / 2,901 / 2,072 ms | Apply / refresh / pickup, version 3 | Confirmed | `base-5m-delta` |
| 20M stops during build spill | 27.9 GiB spill, 4.34 GiB RSS | DuckDB error string and RSS | Confirmed | `base-20m-build.failed` |
| 50M estimate exceeds available storage | 93.4 GiB vs 59.5 GiB | 100,323,474,950 vs 63,897,600,000 bytes | Confirmed estimate | `50m_preflight` |
