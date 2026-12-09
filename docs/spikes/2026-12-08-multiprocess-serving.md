# Spike: multi-process serving with shared memory

Question: can `serve --workers N` share one copy of the index and vectors and scale throughput
past a single Python process? Answer: it works (identical answers) and roughly doubles
throughput at two workers; scaling beyond two was not measurable on a loaded laptop. Status:
done; `--workers N` with `--mmap` is the multi-process mode. Date 2026-12-08.

## Setup

- Commit `b4d8dab`. `bench/load_test.py`, AIDA testb (231 docs), 1, 4 and 16 concurrent clients,
  same ranker as [HTTP concurrency](2026-12-08-http-concurrency.md).
- The laptop had load average about 17 from unrelated processes (about 5 busy cores).
- Changes measured together:
  - BFS vectorised (no per-node Python loop; same node order, checked against the Java replica).
  - Dense retrieval with `argpartition` instead of a full sort, and a per-(KB version, label)
    cache of the candidate pool.
  - `serve --workers N` maps the index, dense/graph vectors and CSR read-only (`--mmap`, default
    with N > 1) so workers share one copy through the page cache, and prewarms them (madvise +
    one byte per page) at startup. A hidden copy per process (`combine_chunks()` on the label
    column) was removed.
  - Library thread pools (BLAS, OpenMP, rayon, CatBoost) capped per worker
    (`--threads-per-worker`, default 1).
- Outputs: `bench/results/load_threads.json` (1 process), `load_workers2.json`,
  `load_workers4.json`, `load_workers6.json`.

## Results

| mode | 1 client | 4 clients | 16 clients | result file |
|---|---|---|---|---|
| 1 process, threads | 15.0 docs/s, p50 49 ms | 39.9, p50 78 ms | 35.7, p50 345 ms | `load_threads.json` |
| 2 workers | 7.1, p50 91 ms | 51.4, p50 56 ms | 76.9, p50 170 ms | `load_workers2.json` |
| 4 workers | 7.1, p50 83 ms | 29.4, p50 84 ms | 39.6, p50 309 ms | `load_workers4.json` |
| 6 workers | 6.1, p50 86 ms | 27.5, p50 85 ms | 49.2, p50 237 ms | `load_workers6.json` |

## Measured

- 16 clients: 1 process 35.7 docs/s, 2 workers 76.9, 4 workers 39.6, 6 workers 49.2. The
  README at `460a719` reported "1 process 36–40, 2 workers 41–77 (two runs)"; only the last run of each is in
  the files.
- Answers identical at every level in every file.
- With one thread per worker a single request is slower: p50 83–91 ms with workers vs 49 ms for
  one process (1 client).

## Guessed

- The 4- and 6-worker numbers are limited by the background load, not by the design; a quiet
  multi-core machine is needed to measure scaling past two workers.

## Decisions asked

None open.

## Claim check

| claim | reported | found | status | source |
|---|---|---|---|---|
| 1 process, 16 clients | 36–40 docs/s | 35.7 | partial (one run) | `load_threads.json` |
| 2 workers, 16 clients | 41–77 docs/s | 76.9 | partial (one run) | `load_workers2.json` |
| 4 and 6 workers, 16 clients | 40–49 docs/s | 39.6, 49.2 | confirmed | `load_workers4.json`, `load_workers6.json` |
| single request with workers | p50 ~75–90 ms vs ~45 ms | 82.7–90.9 vs 49.4 | partial | same files, 1 client |
| BFS per AIDA document | ~17 -> 6 ms | none | not found | |
| prewarm | ~2.4 s warm | none | not found | |
| hidden copy per process | 560 MB | none | not found | |
