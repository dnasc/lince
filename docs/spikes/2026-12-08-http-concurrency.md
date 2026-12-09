# Spike: HTTP concurrency of the Python server

Question: does removing the global request lock let one `lince serve` process handle concurrent
requests faster? Answer: answers stay identical, but throughput barely moves (19 -> 30 docs/s at
16 clients): the request path is CPU-bound Python. Status: done; the lock was removed, and the
scaling work continued in [multiprocess serving](2026-12-08-multiprocess-serving.md) and the
Rust engine. Date 2026-12-08.

## Setup

- Commit `980a7ae`. `bench/load_test.py` against `lince serve`, AIDA testb (231 docs), potion +
  FastRP ranker (see [context, types and FastRP](2026-12-08-context-types-fastrp.md)). 1, 4 and
  16 concurrent clients. Apple Silicon laptop, 16 GB.
- Outputs: `bench/results/load_serialized.json`; `load_threads.json` and `load_workers2.json` as
  committed in `980a7ae` (both files were overwritten by the multiprocess runs in `b4d8dab`; read
  them with `git show 980a7ae:bench/results/load_threads.json`).

## Results

| mode | 1 client | 4 clients | 16 clients |
|---|---|---|---|
| serialised (old global lock) | 19.3 docs/s, p50 41 ms | 26.8 docs/s, p50 132 ms | 22.8 docs/s, p50 508 ms |
| threads, no read lock | 19.5 docs/s, p50 39 ms | 30.7 docs/s, p50 103 ms | 30.4 docs/s, p50 451 ms |
| 2 worker processes | 15.7 docs/s, p50 43 ms | 25.3 docs/s, p50 93 ms | 21.4 docs/s, p50 563 ms |

## Measured

- Every level returns the same answers as the first (`same_answers_as_first_level` true in all
  three files).
- Read-path thread-safety was fixed on the way: per-request state had been stored on the shared
  `Disambiguator`, and the DuckDB hasher connection was shared across threads.
  `tests/test_concurrency.py` covers it.

## Guessed

- Throughput does not scale because the request path holds the GIL and the libraries' own thread
  pools (CatBoost, BLAS) compete; two processes holding about 5 GB each on a 16 GB laptop did not
  help either. Not profiled.

## Decisions asked

None open. The read lock is gone; writes still go through the delta job runner
(`docs/decisions.md`, 2026-12-09, delta replay).

## Claim check

| claim | reported | found | status | source |
|---|---|---|---|---|
| serialised, 1/4/16 clients | 19.3/41, 26.8/132, 22.8/508 | 19.3/40.5, 26.8/132.0, 22.8/507.6 | confirmed | `load_serialized.json` |
| threads, 1/4/16 clients | 19.5/39, 30.7/103, 30.4/451 | 19.5/38.6, 30.7/102.9, 30.4/451.2 | confirmed | `load_threads.json` at `980a7ae` |
| 2 workers, 1/4/16 clients | 15.7/43, 25.3/93, 21.4/563 | 15.7/42.7, 25.3/93.4, 21.4/562.8 | confirmed | `load_workers2.json` at `980a7ae` |
| identical answers | yes | true at every level | confirmed | same files |
