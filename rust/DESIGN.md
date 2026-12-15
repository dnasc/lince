# Rust inference engine — design

Goal: the whole per-document inference path in Rust, inside one GIL-free call, so a single
process scales with threads, keeps one copy of the indexes, and can later be served directly
(axum) without Python. Python stays for ETL (DuckDB), training, evaluation and research, and
is the **oracle**: every Rust stage must reproduce the Python output on real data (AIDA testb)
before it replaces it.

## Data the engine reads (zero-copy)

All snapshots are already flat arrays, built by Python and cached on disk:

| source | arrays |
|---|---|
| `MemIndex` (`<db>.index/`) | `key_hash/key_lid` (exact), `tok_hash/tok_ptr/tok_lid` (token postings), `l_entity/l_kind/l_len`, `l_text` (Arrow utf8: offsets + bytes), `redirect_to/is_disamb/type_flag`, `uri` (Arrow utf8), `pem_hash/pem_entity/pem_p` |
| graph (`<db>.csr/`) | `indptr/indices` (int32 CSR) |
| `KnowledgeBase` | `in_degree` (int64), `coarse_types` (int8) |
| dense (`data/kb/dense/<model>/`) | `vectors` (f16 [n, d]), `has` (bool) + the model2vec model files |
| graph embeddings (`data/kb/kge/<name>/`) | `vectors` (f16 [n, d]) |
| optional groups (ranker card) | `team/flags.npy`; `graph/pagerank.npy`, `rev_indptr/rev_indices`; GNN `vectors`/`has` + `tower.npz`; `types/indptr/indices` + `typer/weights.npz` |
| models | stage-1 and stage-2 GBDT (format: see [research/gbdt-in-rust/notes.md](../research/gbdt-in-rust/notes.md)) |

Phase 1 passes numpy/Arrow buffers from Python into a `#[pyclass] Engine` that keeps borrowed
views (the Python objects are kept alive by the engine). Phase 5 (server) memory-maps the same
files directly from Rust: the `.npy` and Arrow IPC formats are simple enough to map without
Python.

Hashing/normalisation must match what built the index: DuckDB `hash()` over
`lower(strip_accents(...))` keys/tokens (see `text.rs`). If exact parity is impossible, the
index build switches to the Rust functions (one rebuild) and DuckDB is no longer in that loop.

## Request flow (mirrors `Disambiguator` with the best settings)

`algorithm=ranker, prior_k=30, dense_k=10, dense_pool=5000, dense_gate=0.9, prune_k=10,
graph_mode=fast, max_out_degree=200, kge=fastrp64`.

1. Labels per mention: longest first, `heuristic_expansion`, `clean_corporation_affix`, `preprocess`.
2. Exact pass (LABEL kind), then fuzzy pass (token AND + trigram ≥ 0.87, length window) for
   mentions still pending; `'s`/`s` fallbacks; redirect + disambiguation + type filters;
   in-degree cap to `search_limit`.
3. Prior: top-k by p(e|m) for expanded label and raw surface; filters; add top `prior_k`.
4. Dense: encode `context_window` of each mention (model2vec); for mentions whose best prior
   < gate, name-constrained pool (`postings_and`, capped by in-degree) ranked by
   cosine + 0.05·log1p(deg); add top `dense_k` after filters.
5. Stage-1 features (`CHEAP_FEATURES`) → GBDT → keep `prune_k` per mention.
6. Graph features: `candidate_coherence` (global CSR, hub cap), FastRP coherence (kge_coh,
   kge_coh_w, kge_gap), HITS/PageRank columns are zero in fast mode.
   Optional groups, each on when its arrays are passed (`extras.rs`): `pagerank`, `ppr` (walk on the
   candidates' neighbourhood, `graph_extra.rs`), `gnn_coh` (`coh.rs`, as kge), `gnn_sim` and `types`
   (`mention.rs`: window, surface and near words encoded with model2vec, then the float32 context tower
   or typer MLP; `context_cols.rs`). Sums of more than seven values that numpy reduces pairwise use the
   same order (`npsum.rs`); the MLPs and dot products differ from BLAS by float32 rounding (<= 2.5e-5).
   A registry group (`features/registry.py`) none of whose columns the ranker card lists is not computed:
   `-graph` skips the CSR coherence and FastRP walks, `-team` the flags, `-doc_context` the document
   encoding. `make_engine` passes the registry's groups and the engine refuses one that differs from its
   own column lists. `set_opts(skip_groups=False)` computes them all again (A/B in `bench/rust_perf.py --skip-ab`).
7. Stage-2 features (`FEATURES`) → GBDT → argmax per mention (ties: candidate insertion order).

Deltas: the engine reads flat arrays only. For a KB with a delta, Python folds the overlay into them
(`MemIndex.merged`: removed rows leave the key/posting arrays, new rows take the next label ids and are
inserted into the sorted key and posting arrays, fact/URI arrays grow to the new entity count;
`GraphVersion.csr_arrays`: base CSR with only the touched rows replaced) and builds a new `Engine` from them.
`engines.rust.VersionedEngine` keeps one engine per `(kb.graph, kb.index)` pair and swaps it by reference after
`kb.refresh()` publishes a new version; with nothing changed `get()` is an identity comparison. Static
per-entity arrays (dense, KGE, coarse types, team flags) are not extended by a delta: the engine reads missing
rows as zero (no description, no vector, unknown type) and `lince refresh` pads them. Rebuild beat a Rust-side
overlay (see `docs/decisions.md`, 2026-12-09, Rust engine and deltas).

## Phases and acceptance

| phase | content | acceptance |
|---|---|---|
| 0 | `text.rs` (normalisation, trigram, DuckDB hash), GBDT evaluator choice | parity on 200k labels; GBDT notes |
| 1 | `Engine` with stages 1–3 (string + prior candidates) | per-mention candidate lists identical to Python on AIDA testb |
| 2 | stage 4 (model2vec in Rust + dense pool) | identical candidates; cosine within 1e-6 |
| 3 | stages 5–7 (features + GBDT) | feature matrices equal (1e-9) and identical predictions/argmax; accuracy 0.869 |
| 4 | `Engine.run_batch(docs)` with a rayon pool; Python `Disambiguator` delegates when possible | throughput vs threads on AIDA testb |
| 5 | optional axum server reading the files directly | HTTP load test |

Performance record (per-stage profile, per-step speed-ups, parity of the fast paths, runtime
switches): [docs/spikes/2026-12-08-rust-engine-performance.md](../docs/spikes/2026-12-08-rust-engine-performance.md).
