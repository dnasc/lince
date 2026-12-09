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
| models | stage-1 and stage-2 GBDT (format: see `NOTES-gbdt.md`) |

Phase 1 passes numpy/Arrow buffers from Python into a `#[pyclass] Engine` that keeps borrowed
views (the Python objects are kept alive by the engine). Phase 5 (server) memory-maps the same
files directly from Rust: the `.npy` and Arrow IPC formats are simple enough to map without
Python.

Hashing/normalisation must match what built the index: DuckDB `hash()` over
`lower(strip_accents(...))` keys/tokens (see `text.rs`). If exact parity is impossible, the
index build switches to the Rust functions (one rebuild) and DuckDB is no longer in that loop.

## Feature groups (future plug-in point)

The engine takes the ranker's column list from the model card (`ranker_features`, `rust_engine.py`) and
resolves each name against hard-coded lists in `engine.rs` (`CHEAP`, `FULL`, `TEAM`, `DOC`, ... next to
`resolve`). The Python side now has a registry (`src/lince/features.py`, exported with
`lince features --out features.json`) that names every column's group (`prior`, `csr_coherence`, `hits`,
`kge`, `gnn_sim`, `mw`, ...), the `Settings` field that switches it on, its stage (`cheap`/`full`/`second`)
and the canonical column order. It would plug in at `resolve`: build `avail` and the defaults from
`features.json` instead of the const arrays, and group the columns so the engine can skip whole groups the card
does not list (an ablated `-graph` model then also skips the BFS / coherence work). No Rust change is made yet;
parity is unaffected because the column order of every existing card is unchanged.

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
7. Stage-2 features (`FEATURES`) → GBDT → argmax per mention (ties: candidate insertion order).

Deltas: the engine reads flat arrays only. For a KB with a delta, Python folds the overlay into them
(`MemIndex.merged`: removed rows leave the key/posting arrays, new rows take the next label ids and are
inserted into the sorted key and posting arrays, fact/URI arrays grow to the new entity count;
`GraphVersion.csr_arrays`: base CSR with only the touched rows replaced) and builds a new `Engine` from them.
`rust_engine.VersionedEngine` keeps one engine per `(kb.graph, kb.index)` pair and swaps it by reference after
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

## Performance

Measured on AIDA testb (231 docs, 5614 mentions), team_yeti ranker + prune_potion, dense `potion-base-8M`, KGE
fastrp64, `bench/rust_perf.py`. The machine was shared and loaded (load average 6-12 on 10 cores): absolute docs/s
move by +-20 % between two runs of the *same* binary, so every comparison below is either inside one process
(runtime switches, `--ab`) or back to back (A/B/A/B). Parity reference = the pre-change build
(`annotate_debug` traces of all testb docs, saved with `--save-ref`).

### Where the time went (before, 1 thread, CPU ms/doc, per-stage timers `profile_enable/profile_take`)

| stage | before | after (cold cache) | after (warm cache) |
|---|---:|---:|---:|
| context encode (windows) | 0.089 | 0.061 | 0.059 |
| labels | 0.012 | 0.011 | 0.011 |
| exact + fuzzy candidates | 0.213 | 0.099 | 0.005 |
| prior | 0.087 | 0.050 | 0.018 |
| dense pool (postings AND + degree cap) | 1.117 | 0.276 | 0.002 |
| dense score + top-k | 1.318 | 0.975 | 0.969 |
| stage-1 features | 0.087 | 0.063 | 0.062 |
| prune GBDT (1280 trees) | 1.654 | 0.669 | 0.665 |
| stage-2 features / coherence / KGE / other cols | 0.026 / 0.243 / 0.201 / 0.010 | 0.018 / 0.194 / 0.188 / 0.002 | same |
| stage-2 GBDT (777 trees) | 0.397 | 0.092 | 0.091 |
| total `annotate` | 5.49 | 2.73 | 2.31 |

(`before` = all fast-path switches off but with the `h2f` conversion, i.e. a slightly optimistic baseline.) The
two dense stages and the prune GBDT were 65 % of the time; the string candidates, prior and the encoder were
never the problem (the model2vec encoder is ~0.09 ms/doc, so the prefix-sum encoder is a correctness-neutral
nicety, not a speed-up).

### Per-step docs/s (`--ab`, cold caches except where noted; 1 / 4 / 8 threads, ThreadPoolExecutor over `annotate`)

| step | 1 | 4 | 8 |
|---|---:|---:|---:|
| original build (separate process, back to back with the new one) | 177-217 | 599-745 | 945-1103 |
| switches off (in-process legacy paths) | 206 | 673 | 1057 |
| + block GBDT (tree-major, u8 bins) | 266 | 994 | 1389 |
| + prune skip (groups <= prune_k are not scored) | 276 | 998 | 1409 |
| + prune early exit (off by default, see below) | 273 | 901 | 1383 |
| + prefix-sum context encoding | 291 | 946 | 1407 |
| + label cache, cold (first pass) | 384 | 1333 | 1840 |
| + label cache, warm (second pass) | 433 | 1500 | 2270 |
| final build vs original, cold (A/B/A/B) | 359 vs 197 (1.8x) | 1191 vs 672 (1.8x) | 1770 vs 1024 (1.7x) |
| final build vs original, warm | 437 vs 197 (2.2x) | 1507 vs 672 (2.2x) | 2294 vs 1024 (2.2x) |

### What each step does and what it bought

1. **Profiling**: `perf.rs` (relaxed-atomic per-stage nanosecond counters, off by default, one atomic load per
   stage when off). `lince_core.profile_enable(True)`, `profile_take()`. No `samply`/flamegraph was installed.
2. **Build / allocator**: the profile already had `lto = true` (= fat) and `codegen-units = 1`. `panic = "abort"`
   builds with PyO3 but turns any Rust panic into a process abort (no `PanicException`), `mimalloc`
   (`--features mimalloc`, optional, off by default) and `-C target-cpu=native` were each within the run-to-run
   noise (1 thread 427-466 docs/s for all of default/mimalloc/abort/native+mimalloc; the two runs of the default
   binary differ by 20 %). Nothing was adopted: no portable flags changed. Per-thread buffer reuse was not done: the
   profile shows no allocator-bound stage (the remaining hot spots are memory-bound dot products and the GBDT).
   One micro-optimisation that did matter: f16 -> f32 conversion in the dot products (`h2f`, exact for every
   finite value, verified exhaustively by `lince_core.h2f_selftest()`; the `half` crate's software conversion
   does not vectorise on stable aarch64). The dense pool cache also stores `dense_pop * ln_1p(degree)` per entity.
3. **Prefix-sum context encoding** (`encode` in `engine.rs`): the document is split at Python whitespace, every word is
   tokenised alone (the pre-tokenizer splits at whitespace, so this equals tokenising any word-aligned window),
   token vectors (read from `model.safetensors`; verified at load against `encode_single` on probe texts, else
   disabled) are summed in f64 prefix tables, and a window is `(P[j]-P[i])/(j-i)` then L2-normalised. A window
   falls back to the exact per-window path when its boundary falls inside a word, it is longer than 512 characters
   (the model truncates), or the mention offsets are out of range. On all AIDA splits: 0 fallbacks in 34 923 windows
   (testb 5614, testa 5916, train 23 393); max |diff| of the vectors vs the exact path 2.7e-7 / 3.3e-7 / 5.5e-7
   (< 1e-6, the existing tolerance); predictions unchanged. `doc_sim` still encodes the whole document exactly: the
   model cuts it at 512 tokens / `512 * median_token_length` characters in the middle of a word, which prefix sums
   cannot reproduce, and it is one call per document (not on the profile).
4. **GBDT** (`gbdt.rs`): `predict_cols` binarises every used feature once (u8 bins, feature-major, NaN -> 255 when the
   feature's splits treat NaN as Max), then walks the trees tree-major over blocks of 128 rows: the leaf index of all
   rows comes from vectorisable compare/shift/or over contiguous columns, leaf values are added per row in tree
   order, so scores are **bit-identical** to `predict_row` (checked: `predict_raw_block == predict_raw`, and zero
   difference in `scores` on testb). It also reads feature columns directly (no row-major matrix unless tracing).
   Prune stage: groups with at most `prune_k` candidates are never scored (they keep everything anyway; only 5 % of
   the rows). Early exit (`prune_early_exit`, evaluate trees in chunks of 64 and stop when the k-th partial sum
   beats the (k+1)-th by more than the largest possible remaining spread `sum(max leaf - min leaf)` plus a rounding
   margin; provably cannot change the kept set) is implemented but **never fires** on this model (the leaf spread of
   the remaining trees is always larger than the gap), so it is off by default.
5. **Label-level cache** (`perf.rs`): three caches (exact/fuzzy phase result per label, merged prior list per
   (label, surface), dense pool per label with its popularity bonus), keyed by (generation id, tag, normalised label)
   with the strings stored in the entry (no false hits), 64 mutex-protected shards, bounded (a full shard is
   cleared; 400k entries for the first two, 8k pools of <= 5000 entities for the third). `Engine.clear_cache()` bumps
   the generation, `Engine.cache_stats(reset)` gives hits/misses/entries, `set_opts(cache=False)` disables. Outputs are
   identical (cached values are the same deterministic functions of label and the immutable index). Hit rates,
   4 threads over testa + testb + train (1393 docs): first pass phase 70 % / prior 66 % / pool 70 %
   (29 954 / 23 068 / 11 295 hits), second pass 100 %. Throughput 1245 -> 1382 docs/s (4 threads) on that stream.
   Caching is a pure gain once labels repeat (testb cold 384 -> warm 433 docs/s at 1 thread).
6. **`Engine.annotate_batch(docs, threads=None)`**: a cached rayon pool inside a single GIL release; results equal
   `annotate` exactly. It is **not faster** than ThreadPoolExecutor on this machine (`--batch-check`, no cache / warm
   cache: 1 thread 253 / 404 vs 241 / 407, 4 threads 778 / 1310 vs 835 / 1336, 8 threads 1316 / 2007 vs 1341 / 2200):
   `annotate` already releases the GIL for the whole call, so the pool only saves per-call Python overhead
   (~50 us). Its value is API convenience and a single process that does not need Python threads (server).

### Parity

`annotate_debug` on all testb docs vs the pre-change build: identical `pairs1`/`kept`/`pairs2`/`best`;
`scores` max diff 0.0; stage-1 features max diff 1.0 only in `dense_rank` and stage-2 5.4e-7 only in dense
columns, both from the 1e-7 differences of the prefix-sum vectors (the existing tolerances are 1.0 for `dense_rank`
and 1e-6 for dense similarities); with `prefix_encode` off everything is exactly 0. `tests/test_rust_*.py`
(parity vs the Python oracle for base / team_yeti / teamdoc_yeti, plus the new `test_gbdt_block_matches_rows`,
`test_f16_conversion_exact`, `test_fast_paths_identical`) pass.

Runtime switches for A/B in one process: `lince_core.set_opts(prefix_encode, block_gbdt, prune_skip,
prune_early_exit, cache, cache_entries, pool_entries)`; `lince_core.counters()` gives prefix windows/fallbacks and
prune rows scored.
