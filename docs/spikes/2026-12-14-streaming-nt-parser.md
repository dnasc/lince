# A streaming Rust N-Triples reader in front of DuckDB ingest

Does parsing N-Triples in Rust and staging them to Parquet make DBpedia ingest fit in memory,
with the same KB? Yes, on the full 2016-10 dump (77.2 M triples): with 10 DuckDB threads under a
5 GB cap, today's ingest runs out of memory after 8.9 s and the Rust path finishes in 120 s
(peak RSS 4334 MB), with every KB table identical. At 4 threads both fit; the KB peak stays
about the same (3950 vs 3809 MB) because it is set by `SELECT DISTINCT` and the dictionary
joins, not the parse. The parse alone goes from 65.6 s / 2845 MB to 14.7 s / 523 MB. Status:
measured, 2026-12-14, #24. The Rust path is opt-in (`KnowledgeBase.ingest(parser="rust")`,
`lince ingest --nt-parser rust`).

## Setup

- Code: `7e17255` (`perf/streaming-nt`). Host: Apple arm64, 10 cores, 16 GB, macOS 27.2.1, loaded
  by other projects' processes (one-minute load 5.8–9.3 before the jobs; per-job values in the
  JSON). Every job ran in its own process under a blocking `flock` on `.tmp/kb.lock`, one at a
  time; `memory_pressure -Q` reported 56–64% free before each job and the disk 37.8–39.2 GB free.
- Data: the six `.nt.gz` files of `docs/spikes/2026-12-14-dbpedia-full-dump.md` (labels,
  redirects, disambiguations, instance types, transitive instance types, mapping-based objects),
  read-only from the main checkout. No altLabel union: this is `KnowledgeBase.ingest`, not that
  spike's driver.
- DuckDB `memory_limit = '5GB'`, `threads` 4 or 10, temp directory in the work folder.
- `stage` job: N-Triples to Parquet only, `COPY (PARSE_NT) TO ... (FORMAT parquet)` against
  `nt_stream.write_parquet`. `kb` job: `KnowledgeBase.ingest(files, parser=...)` into a new file.
- Identity: per output, row count and the sum of DuckDB `hash()` over all rows, per table, computed
  outside the measured process (`bench/nt_ingest.py`, `fingerprint`).

```sh
G=<checkout>/data/raw/dbpedia_2016-10/gz
for t in 4 10; do
  uv run python bench/nt_ingest.py --lock <checkout>/.tmp/kb.lock --work <scratch>/full \
    --threads $t --memory-limit 5GB --out bench/results/nt_ingest_dbpedia_full_t$t.json \
    $G/labels_en.nt.gz $G/redirects_en.nt.gz $G/disambiguations_en.nt.gz \
    $G/instance_types_en.nt.gz $G/instance_types_transitive_en.nt.gz $G/mappingbased_objects_en.nt.gz
done
```

## Results

Measured (`bench/results/nt_ingest_dbpedia_full_t4.json`, `..._t10.json`):

| threads | job | parser | seconds | peak RSS (MB) | output |
|---|---|---|---|---|---|
| 4 | stage | duckdb | 65.6 | 2845 | 77,232,784 rows |
| 4 | stage | rust | 14.7 | 523 | identical |
| 4 | kb | duckdb | 200.9 | 3950 | 77,232,751 distinct triples |
| 4 | kb | rust | 160.2 | 3809 | identical (8 tables) |
| 10 | stage | duckdb | 148.7 | 3449 | identical to the 4-thread rows |
| 10 | stage | rust | 15.7 | 536 | identical |
| 10 | kb | duckdb | failed after 8.9 s | 2450 | `OutOfMemoryException` (4.6 of 4.6 GiB) |
| 10 | kb | rust | 120.3 | 4334 | identical to the 4-thread KB |

In `nt_ingest_dbpedia_full_t10.json`, `identical.kb` is `null`: the DuckDB kb job failed, so
there was no pair to compare at 10 threads. The 10-thread Rust KB was checked against the
4-thread DuckDB KB instead: the fingerprints of all 8 tables are equal across the two files.

The staged Parquet for the full dump is 1,210,325,851 bytes (1.13 GiB, 77,232,784 rows,
written in 14.4 s; measured once at `7488b95` with `write_parquet` on the six files under the
lock, file deleted after, not kept as a result file). That is what a killed ingest leaves in
`.<kb name>.nt-stage-*` next to the KB until the next `parser="rust"` ingest of that KB
removes it.

The KB: 15,645,174 entities, 664 predicates, 12,845,247 labels, 36,780,615 label tokens,
7,699,476 redirects, 1,537,180 disambiguation rows, 36,404,675 types, 27,330,468 edges.

An earlier run at 4 threads on `80ecda9` (1 M rows per chunk, not kept as a result file) gave
kb 301.5 s / 5110 MB against 174.2 s / 4094 MB and stage 75.0 s / 3278 MB against
17.5 s / 2860 MB, also identical. Between the two 4-thread runs the DuckDB kb time moved by
100 s on the same input, so host load dominates single-run times; the ordering held in both.

Chunk size (rows per chunk = rows per Parquet row group), stage only, labels +
mapping-based objects (31.6 M triples), one process each under the lock, `ru_maxrss` of the
process, script below:

| chunk rows | seconds | peak RSS (MB) |
|---|---|---|
| 1,000,000 | 6.8 | 2229 |
| 250,000 | 7.0 | 930 |
| 100,000 | 7.2 | 467 |

```python
# stage_rss2.py <chunk_rows> <out.parquet> <files...>
import sys, resource, time
from lince.kb import nt_stream

rows, out, files = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
t = time.time()
n = nt_stream.write_parquet(files, out, chunk_rows=rows)
print(rows, n, round(time.time() - t, 1), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 20)
```

100,000 is the default.

### Rerun on the merged head

After #153 (shared predicate mapping, `kb_meta`) was merged into the branch and the reader's
end-of-stream handling changed, a slice was rerun at `7488b95`: the first 2 M lines of each of
the six files (1.54 M for disambiguations; 11,537,182 lines), same command with the slice files
and `--out bench/results/nt_ingest_dbpedia_slice2m_t4.json`, 4 threads, 5 GB cap. The KB
fingerprint now also covers `kb_meta` and `versions` without its timestamp.

| job | parser | seconds | peak RSS (MB) | output |
|---|---|---|---|---|
| stage | duckdb | 10.1 | 2358 | 11,537,175 rows |
| stage | rust | 3.0 | 525 | identical |
| kb | duckdb | 24.7 | 3577 | 11,537,164 distinct triples |
| kb | rust | 17.3 | 3880 | identical (10 tables) |

On this slice the Rust kb peak is 303 MB higher; at 4 threads the KB peak is not where the
reader helps (see the full-dump rows).

Equivalence beyond the full dump:

- `tests/test_nt_stream.py`: a synthetic fixture (escapes, surrogate pairs, `\u0000`, language
  tags with regions and invalid ones, datatypes, blank-node subjects, empty subjects, comments,
  BOM, LF, CRLF and CR files, multi-member gzip, malformed lines) gives the same rows as
  `PARSE_NT` and as `adapters.ntriples_with_lang`, at one chunk and at 3-row chunks; the KB of
  both parsers is the same table by table, `kb_meta` and `versions` included, with the default
  `Config` and with a `PredicateMap` that renames a label predicate, excludes one and sets a
  language; 15 inputs that make `PARSE_NT` raise (blank-node
  object, bad or 8-digit escapes, lone surrogates, raw control characters, an inner quote, the
  read_csv delimiter, mixed terminators) make the reader raise; 300 seeded random lines agree.
- The test fails when the reader's whitespace set includes vertical tab (RE2's `\s` does not):
  5 failures, checked before trusting it. `test_reader_thread_panic_is_an_error` (a panic
  injected in the reader thread) fails with "DID NOT RAISE" when `catch_unwind` and the explicit
  end message are taken out: the stream then ended as if the input had.
- Six seeded scratch differential runs, 25,000 random lines in single- and multi-line files,
  found no input where both produced rows and the rows differed. Every difference was the
  reader refusing a file DuckDB accepted; each one printed mixed a bare CR with LF or CRLF.
- First 1 M lines of each of the six files (6.0 M rows): `adapters.ntriples_with_lang` against
  `write_parquet(lang=True)`, `EXCEPT ALL` both ways empty; 999,999 language tags, 36,865
  literals with non-ASCII text.

## Guessed

- The KB peak at 4 threads is the `SELECT DISTINCT` into `raw` and the `entities` /
  `raw_ids` joins in `load_from_raw`, which both paths run; not profiled.
- The 10-thread failure is the regex/JSON pass of `PARSE_NT` holding per-thread buffers next to
  the `DISTINCT` hash table; the stage job at 10 threads (no `DISTINCT`) fits at 3449 MB.

## Decisions asked

None. The reader stays opt-in; making it the default is a separate change.
