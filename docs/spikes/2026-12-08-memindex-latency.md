# Spike: from SQL lookups to an in-memory index (Wikidata5M latency)

Question: can the Java-equivalent pipeline answer a document in a few milliseconds over all of
Wikidata5M? Answer: yes, once candidate lookup moves from DuckDB SQL to an in-memory numpy/Arrow
index (`MemIndex`). Status: done; the index is the default read path. Date 2026-12-08. Most
numbers below are unverified: only a few have a result file.

## Setup

- Commit `c777c67` (prototype). Apple Silicon laptop, 16 GB.
- KB: Wikidata5M transductive, ingested with `lince ingest --wd5m`. Every alias is a label (the
  alias order is not canonical), so the fuzzy pass reads the same aliases.
- Corpora: KORE50 (50 docs) and Reuters-128 (128 docs), gold DBpedia URIs mapped to Wikidata
  through enwiki (`data/corpus/gold_wikidata.tsv`).
- Settings: Java-equivalent (HITS, no partial names). In-process numbers come from
  `bench/evaluate.py`; HTTP numbers from a sequential client against a warm `lince serve`
  (the client was `bench/http_latency.py`; it wrote no result file).

## Results

KB size and start-up:

| what | value | source |
|---|---|---|
| KB | 4.82M entities, 24.0M aliases, 16.7M edges | unverified (edges: `dynamic_wd5m.json` `base_edges` = 16,686,993) |
| ingest | 44.6M source rows in 57 s, peak RSS 5.8 GB, DuckDB file 3.6 GB | unverified |
| start-up from caches | 1.6 s (CSR 0.5 s + index 1.1 s) | partial, see claim check |
| first index build | 75–80 s | partial, see claim check |
| serving memory | index 1.56 GB + CSR ~140 MB | index: `index_mb` 1557 in every `bench/results/*_mem.json`; CSR unverified |

HTTP latency (`POST /disambiguate`, warm server), unverified:

| corpus | p50 | p90 | p99 | max |
|---|---|---|---|---|
| KORE50 | 2.9–4.7 ms | 5–7 ms | 15–17 ms | 20 ms |
| Reuters-128 | 4.6–5.8 ms | 13–18 ms | 36–49 ms | 54 ms |

How it got there (same answers at every step), unverified unless the claim check says otherwise:

| change | KORE50 p50 | Reuters p50 |
|---|---|---|
| SQL lookups, token join over 69M postings | 443 ms (in-process) | ~144 ms |
| + normalised-key table with ART index for exact matches | 9.6 ms (in-process) | ~144 ms |
| + rarest-token posting list, length window from the 0.87 threshold | 39.5 ms (HTTP) | 32.4 ms |
| + one statement per document | 20.8 ms | 26.4 ms |
| + in-memory index (numpy/Arrow) instead of SQL | 2.9 ms | 4.6–5.8 ms |

## Measured

- In-process with the index, Java-equivalent HITS: KORE50 p50 1.3 ms
  (`bench/results/kore50_wd5m_hits_k0_mem.json`), Reuters-128 p50 5.7 ms
  (`bench/results/reuters128_wd5m_hits_k0_mem.json`). Same accuracy as the SQL path (0.2908 and
  0.6737, against `kore50_wd5m_hits_k0.json` and `reuters128_wd5m_hits_k0.json`).
- Memory-mapping the index made the cold tail about 1 s (page faults on random posting access),
  so `mmap=False` is the single-process default (unverified; no result file). Multi-worker
  serving maps it on purpose: [multiprocess serving](2026-12-08-multiprocess-serving.md).

## Guessed

- The HTTP numbers include about 1–3 ms of HTTP and JSON overhead over the in-process ones (the
  difference between the two tables; not measured separately).

## Decisions asked

None open. The index became the read path; SQL lookups stay as the reference implementation and
tests require identical answers from both.

## Claim check

| claim | reported | found | status | source |
|---|---|---|---|---|
| index footprint | 1.56 GB | 1557 MB | confirmed | `index_mb` in `kore50_wd5m_hits_k0_mem.json` |
| index read from cache | 1.1 s | 1.1 s | confirmed | `index_build_s` in `aida_testb_wd5m_ranker_p30.json` |
| CSR read from cache | 0.5 s | 0.16–1.16 s across files | partial | `csr_load_s` in `bench/results/aida_*.json` |
| first index build | 75–80 s | 64.0, 70.4, 78.6, 83.9, 101.9 s | partial | `index_build_s` in `kore50_wd5m_hits_k0_mem.json`, `aida_testb_wd5m_hits_k0.json`, `kore50_wd5m_pagerank_k0_mem.json`, `reuters128_wd5m_hits_k0_mem.json`, `aida_testb_wd5m_prior_p30.json` |
| edges | 16.7M | 16,686,993 | confirmed | `dynamic_wd5m.json` |
| gold mapped | 415/420 | 415 of 420 rows have a QID | confirmed | `data/corpus/gold_wikidata.tsv` |
| entities, aliases, ingest time, RSS, file size | 4.82M, 24.0M, 57 s, 5.8 GB, 3.6 GB | none | not found | no result file |
| step "normalised key", KORE50 | 9.6 ms | 9.6 ms (SQL path, step not recorded) | partial | `kore50_wd5m_hits.json` |
| step "rarest token", KORE50 | 39.5 ms HTTP | 39.4 ms in-process | partial | `kore50_wd5m_hits_k0.json` |
| final step, Reuters | 4.6–5.8 ms HTTP | 5.7 ms in-process | partial | `reuters128_wd5m_hits_k0_mem.json` |
| HTTP latency table, other steps, 443 ms, 144 ms | see tables | none | not found | no result file |
