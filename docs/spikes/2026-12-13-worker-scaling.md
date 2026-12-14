# Mapped serving at one, two and four workers

Can a single shared Wikidata5M index support four HTTP workers on the 16 GiB host?
All three worker counts ran. Four workers ranged from 115.7 to 153.6 docs/s at 16 clients.
Status: measured, 2026-12-13, #28.

## Setup

- arm64 macOS, 16 GiB RAM, Lince main at `8863441`, the Config D seed-0 card, Wikidata5M and AIDA testb (231 documents).
- Read-only serving and `--mmap` in all conditions, one numerical thread per worker and sequential worker groups under the same KB lock. The harness calls the existing HTTP load probe in `bench/load_test.py`.
- Two rounds in opposite orders. Each worker group warms on 32 requests and runs the full corpus with 1, 4 and 16 clients. The harness waits for every worker startup and verifies a common SHA-256 of predicted URIs across concurrency levels and worker counts.
- Pre-start one-minute load averages ranged from 1.95 to 4.49, compared with about 17 in the earlier spike. The runs used the same laptop under light background activity. The startup ramp from the preceding worker group can contribute to the load average.
- The harness samples the macOS `memory_pressure -Q` free percentage roughly once a second and stops the process group below 20%. This measures host headroom. RSS sums would double-count shared mapped pages.

For reruns, prepare current `data/kb/wd5m.duckdb.index/` and `data/kb/wd5m.duckdb.csr/` snapshots
under the same KB lock. The harness checks that both can be mapped before launching each group and
records an invalid trial if the memory monitor fails or reports free memory below the threshold.

```sh
uv run python bench/worker_scale.py --out .tmp/worker-scale/results.json --lock .tmp/kb.lock
```

## Measured

Throughput ranges across the two runs, in docs/s. The last two columns use all loads per worker count.

| Workers | 1 client | 4 clients | 16 clients | Startup s | Lowest host memory free |
|---:|---:|---:|---:|---:|---:|
| 1 | 45.4–48.0 | 111.4–111.9 | 96.3–96.5 | 3.12–3.56 | 47% |
| 2 | 27.1–44.0 | 105.1–162.1 | 128.5–130.7 | 4.37–4.59 | 41% |
| 4 | 19.2–26.2 | 79.9–109.0 | 115.7–153.6 | 7.51–9.54 | 35% |

With 16 clients, the median document latency ranges were 127.9–133.7 ms (one worker),
92.8–101.4 ms (two), and 66.2–96.8 ms (four). Four workers beat two in the reversed-order
round and trailed two in the first round. Two workers delivered the more repeatable result.
The four-worker run shows the shared-memory path can serve the workload at this size.
The two trials leave throughput beyond two workers sensitive to load or caching.

[Raw results](../../bench/results/worker_scale.json) include each round's startup, host load,
memory samples, response hash and HTTP latency percentiles.

## Claim check

| Claim | Reported | Checked | Status | Source |
|---|---|---|---|---|
| Four workers at 16 clients | 115.7–153.6 docs/s | 115.7 in round 1, 153.6 in round 2 | Confirmed | Raw results, worker 4 level 16 |
| Four-worker host memory minimum | 35% | 35% and 39% | Confirmed | Raw results, `min_memory_free_pct` |
| Same predicted URIs at each setting | 6 runs with one shared hash | One distinct hash, with concurrency parity checked in the harness | Confirmed | Raw results, `answers_sha256` |

## Post-refresh worker memory

The memory sweep runs Config A with the native Rust batch backend. The worker counts run in order.
Each group reads one APFS scratch clone of Wikidata5M and its artefacts. Each worker listens on
its own loopback port so the harness can verify one native batch result per PID before and after
the refresh. The mutation adds an alias to an existing item and refreshes its dense and FastRP
artefacts. The first eight AIDA testb documents must produce the same URI answers in both stages
and across worker counts. The production data stays read-only.

From the main checkout on macOS, with the KB snapshots and local potion encoder already present:

```sh
uv run --no-sync python bench/refresh_worker_memory.py \
  --kb data/kb/wd5m.duckdb --card data/kb/ranker_combo_A_s0.cbm.json \
  --descriptions data/kb/descriptions.parquet --model-dir data/raw/models/potion-base-8M \
  --scratch .tmp --lock .tmp/kb.lock --out .tmp/worker-refresh/results.json
```

The report stores RSS and macOS physical footprint separately for each worker at both stages.
RSS includes shared resident mappings. Compare the per-worker physical footprint and the minimum
host headroom as separate quantities. A group stops when the host reaches 20% available memory or
when memory sampling fails. If a group stops, the report preserves completed measurements and
the stop reason. The scratch directory must be on the same APFS volume as the source data.
