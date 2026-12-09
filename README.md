# Lince

Fast entity linking over your own knowledge graph: a DuckDB build, a GIL-free Rust inference
engine, and a two-stage GBDT ranker with graph, type and GNN features, over a knowledge base
that can change over time. See [docs/architecture.md](docs/architecture.md).

Lince started as a rebuild of [AGDISTIS](https://github.com/dice-group/AGDISTIS) (graph-based
named entity disambiguation) and keeps its `classic` algorithm and form API as a profile.

Lince, like AGDISTIS, **disambiguates** mentions that are already marked
(`<entity>…</entity>` or NIF spans). It does not find them: put a NER or a dictionary spotter in front.

## Architecture

```
N-Triples / Wikidata5M / any (s,p,o) source
        │  adapters (SQL)            ← seam for a faster external parser (e.g. Rust → Parquet)
        ▼
DuckDB  entities · labels(key) · label_tokens · token_df · redirects · disamb · types · edges · versions
        │  source of truth, ETL, transactional deltas, version log
        ├──────────────────────────────┐
        ▼                              ▼
GraphVersion (CSR)                MemIndex (numpy + Arrow)
 base − tombstones + additions     key-hash → labels, token postings (CSR), facts arrays, URIs
 cached in <db>.csr/               base + overlay; cached in <db>.index/
        └──────────────┬───────────────┘
                       ▼
Disambiguator: candidates → BFS (CSR row slices) → HITS / PageRank / coherence → argmax
```

DuckDB is not on the request path: serving reads two immutable, derived snapshots (both
rebuilt on `compact()`), and deltas are applied as small overlays on top of them. The SQL
lookups remain as the reference implementation; tests require identical answers from both.

| AGDISTIS (Java) | lince |
|---|---|
| One Lucene index for everything; every BFS step, redirect and type check is an index query | DuckDB for labels and facts, CSR for the graph: BFS never touches storage |
| JUNG graph objects, per-node loops for HITS/PageRank | `scipy.sparse` mat-vecs (`a = Aᵀh`, `h = Aa`) |
| Static index; adding triples means rebuilding it | `apply_delta(added.nt, removed.nt)` → new version in one transaction; `compact()` folds the delta |
| Config in properties + env vars read in constructors | `Settings` / `Config` dataclasses |
| No tests against the algorithm's semantics | BFS and HITS tested against line-by-line replicas of the Java code; delta tested against rebuilds |

### Versioned graph

`A_eff = A_base − A_del + A_add`, with `A_del ⊆ A_base` and `A_add ∩ A_base = ∅` enforced on
write, so the effective matrix stays binary and the identity holds term by term. Entity ids
are append-only. Readers pin a `GraphVersion` for the whole document; writers publish a new
one. Global PageRank runs on `base − del + add` mat-vecs and can warm-start from the
previous version's vector.

## Fidelity to the Java code

Ported as written: label preprocessing (`PreprocessingNLP`), corporation-affix cleaning,
heuristic expansion, Lucene's `NGramDistance` (n=3), exact match for `rdfs:label` and
≥ 0.87 for surface forms, the "'s"/"s" retries, single-redirect following,
disambiguation-page and type-whitelist filters, BFS to `maxDepth` over `edgeType` edges, and
HITS (20 iterations, L1) and PageRank (0.85, 50 iterations, threshold 0.1).

Deliberate departures (each marked `DEPARTURE` in the code):
- `Word2num` and the Stanford-lemma + Lancaster-stem fallback are not ported.
- HITS on a graph without edges gives 0, not NaN; ties go to the candidate found first
  (Java's order depends on `HashSet` iteration).
- Exact label lookup goes through a normalised key (superset of what Java can accept), so
  there is no Lucene top-100 cut before the exact-match filter. When more than
  `search_limit` labels match, the most linked entities (in-degree) are kept, not an arbitrary 100.
- The BFS keeps a visited set. Java re-queues seen nodes; the edge set is the same (tested).
- Popularity, context and acronym search (off by default in AGDISTIS) are not ported.

Optional improvements, off by default: `partial_names_k` (add the k most linked entities whose
label contains every mention token, e.g. "Steve" → "Steve Jobs"), `algorithm="coherence"`
(count of other mentions reachable within 2 hops, computed as `(U + U²)` on candidates), and
`max_out_degree` (hub cap in BFS).

## Development

`make sync hooks` once per clone (needs [uv](https://docs.astral.sh/uv/) and cargo: `uv sync`
builds the Rust extension `lince_core`), then `make check` before every PR. Working agreement,
invariants and process: [AGENTS.md](AGENTS.md); why things are the way they are:
[docs/decisions.md](docs/decisions.md); open work: GitHub issues.

## Usage

```bash
uv sync --extra api
uv run lince --kb kb.duckdb ingest data/*.nt                    # DBpedia-style N-Triples
uv run lince --kb wd.duckdb --wikidata ingest --wd5m data/raw/wd5m
uv run lince --kb wd.duckdb --wikidata disambiguate \
    "<entity>Angela Merkel</entity> met <entity>Obama</entity> in <entity>Berlin</entity>."
uv run lince --kb kb.duckdb delta --add added.nt --remove removed.nt --note "weekly diff"
uv run lince --kb kb.duckdb compact
uv run lince --kb kb.duckdb serve --port 8080   # POST /disambiguate, POST /AGDISTIS (form, legacy)
uv run lince --kb kb.duckdb serve --writable    # also POST /kb/delta (async job), GET /kb/jobs/{id}, /kb/compact
uv run lince --kb kb.duckdb serve --workers 4 --writable   # every worker follows new versions
uv run lince --kb kb.duckdb --wikidata pem data/kb/pem.parquet     # load p(e|m)
uv run lince --kb kb.duckdb --wikidata serve --algorithm ranker --prior-k 30 \
    --max-out-degree 200 --model data/kb/ranker.cbm                     # best configuration
uv run pytest
```

## Your own knowledge graph

The accurate path is not tied to Wikidata, Wikipedia or English. A declarative project turns any
graph (N-Triples / Turtle / a SQL query) plus an optional annotated corpus into a servable setup:

```bash
lince build config.yaml                        # KB, descriptions, dense vectors, types, FastRP, manifest.json
lince prior build/kg train.jsonl               # p(e|m) from aliases + editorial links / tags
lince train build/kg train.jsonl --dev dev.jsonl
lince evaluate build/kg test.jsonl --profiles classic,fast
lince --project build/kg annotate docs.parquet out/   # bulk: pre-marked mentions in, partitioned Parquet out
lince serve --project build/kg --profile fast  # profiles: classic | fast | quality
make -C examples/toy_kg all                          # the whole thing on a Portuguese toy KG (~10 s)
```

Annotated corpora are JSONL or Parquet with the same schema (the reader picks by extension or directory;
`lince convert corpus in.jsonl out.parquet`). Use JSONL for small, hand-reviewed corpora and Parquet for
large inputs and all bulk output; `lince annotate` streams either into `part-NNNNN.parquet` files with the
Rust engine when the profile allows it and prints docs/s.

Profiles replace the flag soup: `classic` is AGDISTIS (no training), `fast` the trained two-stage ranker,
`quality` adds an optional cross-encoder; explicit flags still override them. Step-by-step guide, config
reference, artefacts, deltas and what changes without Wikipedia anchors: [docs/own-kg.md](docs/own-kg.md).

Ablations: `lince experiment experiments/ablation_d.yaml` switches feature groups on or off
(`-graph`, `+gnn`, ...), retrains from one cached feature table and writes one table with mean ± sd over
seeds and Δ vs base: [docs/experiments.md](docs/experiments.md).

Data helpers: `scripts/fetch_dbpedia_subset.py` (every triple AGDISTIS can touch for a corpus,
from the DBpedia SPARQL endpoint), `scripts/ingest_wd5m.py`, `scripts/map_gold_wikidata.py`.

## Results (2026-12-08, Apple Silicon laptop)

KB: Wikidata5M transductive (4.82M entities, 24.0M aliases, 16.7M edges). The Wikidata5M alias
order is not canonical, so every alias is a label and the fuzzy pass reads the same aliases.
Gold DBpedia URIs mapped to Wikidata through enwiki (415/420).

**Ingest:** 44.6M source rows in 57 s, peak RSS 5.8 GB, DuckDB file 3.6 GB.
**Startup:** 1.6 s (CSR 0.5 s + index 1.1 s read from the caches); first build of the index 75–80 s.
**Serving memory:** index 1.56 GB + CSR ~140 MB.

**HTTP latency** (`POST /disambiguate`, sequential client, warm server, Java-equivalent settings):

| corpus | p50 | p90 | p99 | max |
|---|---|---|---|---|
| KORE50 (50 docs) | 2.9–4.7 ms | 5–7 ms | 15–17 ms | 20 ms |
| Reuters-128 (128 docs) | 4.6–5.8 ms | 13–18 ms | 36–49 ms | 54 ms |

How it got there (same answers at every step):

| change | KORE50 p50 | Reuters p50 |
|---|---|---|
| SQL lookups, token join over 69M postings | 443 ms (in-process) | ~144 ms |
| + normalised-key table with ART index for exact matches | 9.6 ms (in-process) | ~144 ms |
| + rarest-token posting list, length window from the 0.87 threshold | 39.5 ms (HTTP) | 32.4 ms |
| + one statement per document | 20.8 ms | 26.4 ms |
| + in-memory index (numpy/Arrow) instead of SQL | **2.9 ms** | **4.6–5.8 ms** |

Memory-mapping the index instead of reading it into RAM made the cold tail ~1 s (page faults on
random posting access), so `mmap=False` is the default.

**tantivy spike** (`bench/tantivy_spike.py`, same 24M labels, 1,024 mentions):

| | tantivy (tantivy-py 0.27) | numpy MemIndex |
|---|---|---|
| build | 135 s (Python `add_document` loop; no bulk API) | 75 s |
| footprint | 994 MB on disk, mmap | 1.56 GB RAM |
| open | 0.01 s | 1.1 s from cache |
| lookup per document p50 / p90 | 8.6–14.9 / 28–66 ms | 2.0–2.2 / 9.7–12 ms |
| same results | exact 1024/1024, AND 1015/1024 | reference |

tantivy wins on footprint, startup and native incremental segments; the numpy index wins 4–7×
on latency here, where most of tantivy's time is Python-side stored-document reads. A Rust
service (or a Rust indexer fed from Parquet) would change that comparison.

**Accuracy**:

| KB | corpus | config | accuracy (in-KB) | accuracy (all mentions) | candidate recall |
|---|---|---|---|---|---|
| Wikidata5M | KORE50 | Java-equivalent (HITS) | 0.291 | 0.285 | 0.291 |
| Wikidata5M | KORE50 | partial names k=30 + coherence | 0.291 | | 0.667 |
| Wikidata5M | KORE50 | partial names k=10 + HITS | 0.199 | | 0.589 |
| Wikidata5M | Reuters-128 | Java-equivalent (HITS) | 0.674 | | 0.674 |
| Wikidata5M | Reuters-128 | partial names k=10 + HITS | 0.633 | | 0.800 |
| DBpedia (SPARQL subset) | KORE50 | Java-equivalent (HITS) | | 0.167 | |
| DBpedia (SPARQL subset) | KORE50 | Java-equivalent (PageRank) | | 0.201 | |

The DBpedia subset holds only what the candidate search and a depth-2 BFS reach, so only
"all mentions" is meaningful there. KORE50 is built from deliberately ambiguous first names
("Steve", "Bill", "Larry"); with exact candidates, the graph step picks the gold whenever it is a
candidate, so candidate generation is the bottleneck. Adding candidates raises recall but HITS
authority favours hubs; the coherence score recovers that loss on KORE50, not more. Wikidata5M is
sparse (3.5 edges per node), which limits any 2-hop signal.

### AIDA-CoNLL with an anchor prior and a learned ranker

AIDA-CoNLL (`cyanic-selkie/aida-conll-yago-wikidata` on Hugging Face, gold already Wikidata)
is the main benchmark from here on: train for fitting, testa for early stopping, testb for the
numbers below (4,420 mentions with gold in Wikidata5M). The prior p(e|m) comes from ReFinED's
public `pem.lmdb` (Wikipedia anchors keyed by QID; `scripts/build_pem.py`, then
`lince --kb … pem data/kb/pem.parquet`). In the KB, mentions are grouped by the
normalised key; per key only the raw anchor with most entities is kept (summing rare variants
such as "bill." diluted the distribution), giving 16.1M (key, entity) pairs over 13.5M keys.

| testb, Wikidata5M | accuracy (in-KB) | accuracy (all) | candidate recall | p50 / p90 per doc |
|---|---|---|---|---|
| Java-equivalent HITS | 0.590 | 0.582 | 0.594 | 10 / 28 ms |
| PageRank | 0.591 | | 0.594 | 12 / 31 ms |
| coherence | 0.592 | | 0.594 | 10 / 26 ms |
| CatBoost ranker, no prior | 0.593 | | 0.594 | 12 / 26 ms |
| + 30 prior candidates, rank by p(e\|m) | 0.688 | 0.679 | 0.978 | 30 / 76 ms |
| + hybrid: log p(e\|m) + 2·coherence | 0.722 | 0.712 | 0.978 | 29 / 91 ms |
| **+ CatBoost ranker (prior, string, graph features), hub cap 200** | **0.829** | **0.817** | 0.978 | **24 / 60 ms** |

Without the prior the ranker already picks the gold 99.9% of the time when it is a candidate:
string candidates alone cap accuracy at their recall. The prior lifts recall to 0.978; the
ranker then decides among ~20 candidates per mention, with in-degree, coherence (and the gap
to the best coherence for the same mention) and the prior as the most used features.
Latency: the larger candidate sets blew up the depth-2 BFS; capping out-degree at 200 halves it
with no accuracy loss, and removing a linear `list.index` from the final sort took p50 from 68
to 24 ms (stages p50: candidates 5 ms, BFS 9 ms, features + model 8 ms).

Reproduce:

```bash
uv run python bench/train_ranker.py data/kb/wd5m.duckdb --wikidata --prior-k 30 --max-out-degree 200 --out data/kb/ranker.cbm
uv run python bench/evaluate.py data/kb/wd5m.duckdb aida:testb --wikidata --memindex \
    --algorithm ranker --prior-k 30 --max-out-degree 200 --model data/kb/ranker.cbm
```

Out of domain (not used in training), same model and settings:

| corpus | Java-equivalent HITS | CatBoost ranker | candidate recall (before → after) | p50 |
|---|---|---|---|---|
| KORE50 (141 mentions in KB) | 0.291 | **0.454** | 0.291 → 0.830 | 39 → 11 ms |
| Reuters-128 (619 mentions in KB) | 0.674 | **0.738** | 0.674 → 0.879 | 28 → 11 ms |

On KORE50 the gap between recall (0.83) and accuracy (0.45) is the ranker: the features are
prior- and graph-driven, and KORE50 is built so the popular reading is wrong.

Remaining gap: a bare first name whose referent has a tiny prior ("Steve" in a sentence about
the iPhone) never reaches the top-30 prior candidates, so no ranker can pick it. That needs
context-aware retrieval (dense mention+context embeddings against entity descriptions).
Licence of the ReFinED prior data was not confirmed (code is Apache-2.0; data derived from
Wikipedia CC BY-SA and Wikidata CC0); it is not redistributed here.

### Context, types and graph embeddings (2026-12-08, evening)

Added to the ranker, each validated on AIDA testb (trained on train, early-stopped on testa):

| step | AIDA testb | KORE50 | Reuters-128 | p50 (AIDA, in-process) |
|---|---|---|---|---|
| ranker + prior (above) | 0.829 | 0.454 | 0.738 | 24 ms |
| + coarse entity type vs NER tag (`scripts/build_coarse_types.py`; tag dropout 0.3 in training) | 0.845 | | | 21 ms |
| + dense context, potion-base-8M (`scripts/build_dense.py`, 4.7M descriptions in 9 s) | 0.853 | | | |
| **+ FastRP graph-embedding coherence (`scripts/build_fastrp.py`, 36 s, no training)** | **0.861** | **0.574** | **0.769** | 31 ms |
| same with all-MiniLM-L6-v2 instead of potion (21 min on MPS, 64 tokens, fp16) | 0.865 | 0.567 | 0.771 | 95 ms |

- Dense retrieval is name-constrained: entities whose labels contain the mention tokens
  (`MemIndex.entities_with_tokens`, ids only) ranked by cosine(context, "label: description")
  + 0.05·log(1 + in-degree); skipped when the best prior is ≥ 0.9.
- GraphVite's pretrained Wikidata5M embeddings are no longer downloadable (404), hence FastRP:
  random projection propagated 3 steps over the undirected CSR; edges average cosine 0.50 vs
  0.01 for random pairs. It is inductive in spirit (a new entity = mean of its neighbours).
- MiniLM buys +0.4 points on AIDA for 3x the latency and loses on KORE50: potion is the default.
- Models ship with a card (`<model>.json`: features, bound settings, KB fingerprint, dense
  encoder, git commit, metrics, sha256); serving refuses a model whose card does not match.

### Concurrency (HTTP, `bench/load_test.py`, AIDA testb, potion + FastRP ranker)

| mode | 1 client | 4 clients | 16 clients |
|---|---|---|---|
| serialised (old global lock) | 19.3 docs/s, p50 41 ms | 26.8 docs/s, p50 132 ms | 22.8 docs/s, p50 508 ms |
| threads, no read lock | 19.5 docs/s, p50 39 ms | 30.7 docs/s, p50 103 ms | 30.4 docs/s, p50 451 ms |
| 2 worker processes | 15.7 docs/s, p50 43 ms | 25.3 docs/s, p50 93 ms | 21.4 docs/s, p50 563 ms |

Answers are identical at every level. Throughput does not scale yet: the request path is
CPU-bound Python (GIL) and the libraries' own thread pools (CatBoost, BLAS) compete; two
processes holding ~5 GB each on a 16 GB laptop did not help either. Read-path thread-safety
was fixed on the way (per-request state was stored on the shared Disambiguator, and the
DuckDB hasher connection was shared across threads); `tests/test_concurrency.py` covers it.

### Scaling the read path (multi-process, shared memory)

- BFS vectorised (no per-node Python loop; same node order, checked against the Java replica):
  ~17 → 6 ms per AIDA document.
- Dense retrieval: `argpartition` instead of a full sort; per-(KB version, label) cache of the
  candidate pool (mentions repeat across requests).
- `serve --workers N` maps the index, dense/graph vectors and CSR read-only (`--mmap`, default
  with N > 1) so workers share one copy through the page cache, and prewarms them (madvise +
  one byte per page) at startup (~2.4 s warm). Fixed a hidden 560 MB copy per process
  (`combine_chunks()` on the label column). Library thread pools (BLAS, OpenMP, rayon, CatBoost)
  are capped per worker (`--threads-per-worker`, default 1).

Load test, AIDA testb, 16 concurrent clients: 1 process 36–40 docs/s; 2 workers 41–77 docs/s
(two runs); 4 and 6 workers 40–49 docs/s. These were measured on a laptop with load average ~17
from unrelated processes (about 5 busy cores), so they only show that multi-process serving
works (identical answers at every level) and roughly doubles throughput; scaling beyond two
workers needs a quiet multi-core machine to measure. With one thread per worker a single
request is slower (p50 ~75–90 ms vs ~45 ms), the usual latency/throughput trade-off.

**Dynamic KB** (`bench/dynamic.py`, full Wikidata5M): a delta of 10k removed edges, 11k added
edges and 1k new labelled entities applies in 1.6 s as version 1. Graph stage per document:
1.02 ms (base) → 1.06 ms (with delta) → 1.09 ms (after compaction). Compaction: 17 s, equal to
base + delta. The old snapshot is unchanged. Global PageRank: 62 iterations cold, 31 warm-started.

## Known limits and next steps

- `serve --writable` takes inline N-Triples or JSON ops at `POST /kb/delta` (async job, idempotent
  `batch_id`); with `--workers N` the workers follow new versions through a delta log beside the
  KB. Requests are serialised per process (one lock); concurrency was not measured. See
  [docs/own-kg.md](docs/own-kg.md#delta-api).
- Index build (75–80 s on Wikidata5M) runs once per KB fingerprint; deltas do not rebuild it.
- `token_df` is approximate after deltas (it only chooses which posting list to read).
- Ingestion is DuckDB SQL over text. For multi-GB `.bz2`/Turtle dumps, a streaming Rust parser
  (`oxttl`) writing Parquet in front of the same adapter seam would remove the single-threaded
  decompression and the regex N-Triples parser.
- The DBpedia dump host refused connections during this work, so DBpedia runs use a SPARQL
  subset of exactly the triples a depth-2 BFS can reach.

License: AGPL-3.0, as AGDISTIS.
