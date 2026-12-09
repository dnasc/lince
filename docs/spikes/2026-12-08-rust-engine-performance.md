# Spike: Rust engine performance (block GBDT, label cache, prefix-sum encoding)

Question: where does the Rust engine spend its time per document, and which changes make it
faster without changing a prediction? Answer: the dense stages and the prune GBDT were 65% of
the time; block GBDT, prune skip, prefix-sum encoding and a label cache took one thread from
about 197 to 359 docs/s cold (1.8x) and 437 warm (2.2x), with identical predictions. Status:
done; all fast paths are on by default except `prune_early_exit`. Date 2026-12-09 (commit
`5badf63`; moved here from `rust/DESIGN.md`).

None of the numbers below has a result file: `bench/rust_perf.py` printed them and they were
copied by hand. Treat every number as unverified (see the claim check at the end).

## Setup

Measured on AIDA testb (231 docs, 5614 mentions), team_yeti ranker + prune_potion, dense `potion-base-8M`, KGE
fastrp64, `bench/rust_perf.py`. The machine was shared and loaded (load average 6-12 on 10 cores): absolute docs/s
move by +-20 % between two runs of the *same* binary, so every comparison below is either inside one process
(runtime switches, `--ab`) or back to back (A/B/A/B). Parity reference = the pre-change build
(`annotate_debug` traces of all testb docs, saved with `--save-ref`).

## Where the time went (before, 1 thread, CPU ms/doc, per-stage timers `profile_enable/profile_take`)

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

## Per-step docs/s (`--ab`, cold caches except where noted; 1 / 4 / 8 threads, ThreadPoolExecutor over `annotate`)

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

## What each step does and what it bought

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

## Parity

`annotate_debug` on all testb docs vs the pre-change build: identical `pairs1`/`kept`/`pairs2`/`best`;
`scores` max diff 0.0; stage-1 features max diff 1.0 only in `dense_rank` and stage-2 5.4e-7 only in dense
columns, both from the 1e-7 differences of the prefix-sum vectors (the existing tolerances are 1.0 for `dense_rank`
and 1e-6 for dense similarities); with `prefix_encode` off everything is exactly 0. `tests/test_rust_*.py`
(parity vs the Python oracle for base / team_yeti / teamdoc_yeti, plus the new `test_gbdt_block_matches_rows`,
`test_f16_conversion_exact`, `test_fast_paths_identical`) pass.

Runtime switches for A/B in one process: `lince_core.set_opts(prefix_encode, block_gbdt, prune_skip,
prune_early_exit, cache, cache_entries, pool_entries)`; `lince_core.counters()` gives prefix windows/fallbacks and
prune rows scored.

## Measured and guessed

Measured: every table above, by `bench/rust_perf.py` at `5badf63`, on a loaded machine (one run
per cell unless a range is given). Guessed: that the remaining hot spots are memory-bound dot
products and the GBDT (no sampling profiler was installed).

## Claim check

| claim | reported | found | status | source |
|---|---|---|---|---|
| per-stage ms/doc table | 5.49 -> 2.73 cold -> 2.31 warm | none | not found | no result file |
| per-step docs/s table | 197 -> 359 cold, 437 warm (1 thread) | none | not found | no result file |
| prefix-sum fallbacks | 0 of 34 923 windows | none | not found | no result file |
| `annotate_batch` vs ThreadPoolExecutor | see step 6 | none | not found | no result file |
| older Rust throughput, same model family | not in this doc | 106.1 docs/s, 1 thread, team_yeti, 0.8821 | context only (pre-`5badf63`) | `bench/results/lev/rust_team_yeti.json` |
