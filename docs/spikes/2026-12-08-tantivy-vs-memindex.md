# Spike: tantivy vs the numpy MemIndex for candidate lookup

Question: should candidate lookup use tantivy (through tantivy-py) instead of the numpy/Arrow
`MemIndex`? Answer: no, for this Python service: the numpy index is several times faster per
document; tantivy wins on footprint, open time and native incremental segments. Status: done,
MemIndex kept. Date 2026-12-08.

## Setup

- Commit `c777c67`, script `bench/tantivy_spike.py` at that commit, tantivy-py 0.27.
- Same 24M Wikidata5M labels; 1,024 mentions. Apple Silicon laptop.
- Output: `bench/results/tantivy_spike.json`.

## Results

| | tantivy (tantivy-py 0.27) | numpy MemIndex |
|---|---|---|
| build | 135 s (Python `add_document` loop; no bulk API) | 75 s |
| footprint | 994 MB on disk, mmap | 1.56 GB RAM |
| open | 0.01 s | 1.1 s from cache |
| lookup per document p50 / p90 | 8.6–14.9 / 28–66 ms | 2.0–2.2 / 9.7–12 ms |
| same results | exact 1024/1024, AND 1015/1024 | reference |

The ranges come from more than one run; the result file keeps only the last one (see the claim
check).

## Measured

- Last run: tantivy p50 14.85 ms, p90 65.78 ms; MemIndex p50 2.19 ms, p90 12.33 ms; exact
  lookups agree on 1024 of 1024 mentions, AND lookups on 1015 (`tantivy_spike.json`).

## Guessed

- Most of tantivy's time is Python-side stored-document reads, so a Rust service (or a Rust
  indexer fed from Parquet) would change the comparison. Not profiled.

## Decisions asked

None open. MemIndex stays; the Rust engine later reads the same flat arrays
(`rust/DESIGN.md`).

## Claim check

| claim | reported | found | status | source |
|---|---|---|---|---|
| tantivy p50 | 8.6–14.9 ms | 14.85 ms | partial (lower bound not in the file) | `per_document_lookup_ms.tantivy.p50` |
| tantivy p90 | 28–66 ms | 65.78 ms | partial | `per_document_lookup_ms.tantivy.p90` |
| MemIndex p50 | 2.0–2.2 ms | 2.19 ms | partial | `per_document_lookup_ms.memindex.p50` |
| MemIndex p90 | 9.7–12 ms | 12.33 ms | partial (above the range) | `per_document_lookup_ms.memindex.p90` |
| agreement | 1024/1024, 1015/1024 | 1024, 1015 of 1024 | confirmed | `result_agreement` |
| tantivy open | 0.01 s | 0.01 s | confirmed | `tantivy_open_s` |
| MemIndex footprint | 1.56 GB | 1557 MB | confirmed | `memindex_mb` |
| MemIndex build | 75 s | 81.3 s | partial | `memindex_build_s` |
| tantivy build, 994 MB on disk | 135 s, 994 MB | none (file has `tantivy_rss_mb` 195) | not found | |
