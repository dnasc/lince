# bench/results index

What each result file in this folder answers, when it was written and where it is written up.
These folders stay where they are (`docs/decisions.md`, 2026-12-09, "Existing result folders
stay where they are"); new experiments go through `lince experiment` into `experiments/<name>/`.
Dates and commits come from `git log --diff-filter=A -- bench/results`. Single files are named
`<corpus>_<kb>_<config>.json` and written by `bench/evaluate.py --json` unless noted.

Accuracy on AIDA testb in any file here is superseded by config D, 90.11 ± 0.35
(`experiments/ablation_d/results.md`).

AIDA numbers use ReFinED's `pem` prior, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](../../docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

## Folders

| folder | question | date (commit) | written up |
|---|---|---|---|
| `combo/` | which combination of feature groups is the stage-2 ranker (config D), and what a reranker adds on top | 2026-12-09 (`293368b`) | `combo/summary.md` |
| `graph/` | ablation of graph features (coherence, FastRP, in-degree) and the optional PageRank, PPR, Milne-Witten and type-coherence groups, per corpus | 2026-12-09 (`01dc62e`) | commit message `01dc62e` only |
| `gnn/` | relational-SIGN GNN features in the ranker (with, without, GNN only, seeds) | 2026-12-09 (`01dc62e`) | commit message `01dc62e` only |
| `lev/` | accuracy levers: team flags, YetiRank, document context, second pass, coref, fine types; two Rust throughput runs (`rust_*.json`) | 2026-12-08 (`cc7e30d`, `757e8ec`, `70552c8`) | commit messages only; superseded by `combo/summary.md` |
| `neural/` | neural scorer and collective attention vs the GBDT (`runs.jsonl`) | 2026-12-09 (`438a9e1`) | `docs/spikes/2026-12-09-neural-scorer.md` |

## Files

| file | question | date (commit) | written up |
|---|---|---|---|
| `ood_gerbil_wd5m_D.json` | config D (seeds 0-2): in-KB accuracy and GERBIL D2KB micro-F1 on KORE50, Reuters-128, MSNBC, AQUAINT, ACE2004, RSS-500 (`bench/combo_eval.py acc`) | 2026-12-14 | [GERBIL micro-F1 OOD](../../docs/spikes/2026-12-14-gerbil-micro-f1-ood.md) |
| `nt_ingest_dbpedia_slice2m_t4.json` | first 2 M lines of each DBpedia file: DuckDB vs Rust N-Triples reader on the merged head, KB fingerprint with `kb_meta` and `versions` (`bench/nt_ingest.py`) | 2026-12-14 (`7488b95`) | [Streaming N-Triples reader](../../docs/spikes/2026-12-14-streaming-nt-parser.md) |
| `nt_ingest_dbpedia_full_t4.json`, `nt_ingest_dbpedia_full_t10.json` | full DBpedia 2016-10 N-Triples: parse-to-Parquet and KB ingest, DuckDB `PARSE_NT` against the Rust reader, peak RSS, seconds and output fingerprints at 4 and 10 threads under a 5 GB cap (`bench/nt_ingest.py`) | 2026-12-14 (`7e17255`) | [Streaming N-Triples reader](../../docs/spikes/2026-12-14-streaming-nt-parser.md) |
| `rust_ablated_groups_nograph.json` | Rust engine, `-graph` card: unlisted groups skipped vs computed on AIDA testb, parity and docs/s (`bench/rust_perf.py --skip-ab`) | 2026-12-14 (#27) | [Rust ablated groups](../../docs/spikes/2026-12-14-rust-ablated-groups.md) |
| `rust_ablated_groups_config_d.json` | same A/B on config D, where every gated group is listed (control) | 2026-12-14 (#27) | same |
| `rust_ablated_groups_parity_nograph.json`, `rust_ablated_groups_parity_config_d.json` | the skip parity alone (`--skip-ab --parity-only`) on the PR's final code, with commit and KB fingerprint | 2026-12-14 (#27) | same |
| `worker_scale.json` | mapped Wikidata5M HTTP service at 1, 2 and 4 workers; superseded by `worker_scale_guarded.json` (no proof the workers mapped the shared index) | 2026-12-13 (`7a3d851`) | [Worker scaling](../../docs/spikes/2026-12-13-worker-scaling.md) |
| `worker_scale_guarded.json` | config D HTTP service at 1, 2 and 4 workers, each worker proven to map the shared index; commit, KB fingerprint, host and load recorded | 2026-12-14 (`6fb6554`) | [Worker scaling, guarded rerun](../../docs/spikes/2026-12-14-worker-scaling-guarded.md) |
| `annotate_cost.json` | `lince annotate` on config D, AIDA testb x100 and 200 000 synthetic documents, heap and mmap KB, two rounds: docs/s, time split (engine, `predictions_table`, Parquet write, other), peak RSS and footprint, URI digest per run (`bench/annotate_cost.py`) | 2026-12-15 (#188) | [decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-lince-annotate-stays-as-it-is-on-config-d-the-engine-takes-95-of-the-loop-table-and-parquet-3) |
| `worker_scale_single_rust.json`, `worker_scale_single_python.json` | config D `/disambiguate` on the Rust engine against Python, 1 and 4 workers, 1, 4 and 16 clients, two rounds, AIDA testb URI digest per run (`bench/worker_scale.py --engine`) | 2026-12-15 (#181) | [decisions.md, 2026-12-15](../../docs/decisions.md#2026-12-15-disambiguate-and-agdistis-run-on-the-batch-routes-rust-engine) |
| `worker_memory_after_refresh.json` | Rust worker RSS and footprint before and after a Wikidata5M refresh | 2026-12-13 (`5d300de`) | `docs/spikes/2026-12-13-worker-memory-after-refresh.md` |
| `worker_memory_after_refresh_config_d.json` | config D, concurrent rebuilds, footprint before and after the shared fold | 2026-12-14 (`a61e01d` + #127) | `docs/spikes/2026-12-14-worker-memory-after-refresh-config-d.md` |
| `type_build.json`, `type_build_bounded.json` | seconds and peak RSS of the fine-type build, tuple-based vs streaming, on synthetic `types` tables of 1.15M, 11.5M and 41.3M rows, with output digests; `_bounded` is the shipped 4GB bound at 41.3M rows (`bench/type_build.py`) | 2026-12-16 | [decisions.md, 2026-12-16](../../docs/decisions.md#2026-12-16-the-fine-type-index-is-built-by-streaming-a-duckdb-join-not-from-row-tuples) |
| `type_build_instance.json` | the fine-type build at 41.3M synthetic `types` rows on its own bounded DuckDB instance (`bench/type_build.py --builds new`) | 2026-12-16 | [decisions.md, 2026-12-16](../../docs/decisions.md#2026-12-16-bounded-duckdb-steps-run-on-an-instance-of-their-own-not-on-the-kb-connection) |
| `type_rows.json`, `type_rows_capped.json` | seconds and peak RSS of `fine_type_rows` with every row asked for, tuple-based vs streamed, at 11.5M and 41.3M synthetic `types` rows; `_capped` is the old path with DuckDB capped at 3GB (`bench/type_build.py --builds rows-old,rows-new`) | 2026-12-16 | [decisions.md, 2026-12-16](../../docs/decisions.md#2026-12-16-the-refresh-path-streams-fine_type_rows-on-the-bounded-instance-when-it-needs-every-row) |
| `type_ids_bounded.json` | `fine_type_rows` for five touched instances at 11.5M and 41.3M synthetic `types` rows: the old queries against a bounded instance fed by streams, a variant not shipped (`bench/type_build.py --builds ids-old,ids-new` at `d79b897`) | 2026-12-16 | [decisions.md, 2026-12-16](../../docs/decisions.md#2026-12-16-the-refresh-path-streams-fine_type_rows-on-the-bounded-instance-when-it-needs-every-row) |
| `type_ids.json` | `fine_type_rows` for five touched instances at 11.5M and 41.3M synthetic `types` rows, before #230 against the shipped code (`bench/type_build.py --builds ids-old,ids-new`) | 2026-12-17 | [decisions.md, 2026-12-16](../../docs/decisions.md#2026-12-16-the-refresh-path-streams-fine_type_rows-on-the-bounded-instance-when-it-needs-every-row) |
| `prior_instance.json` | `synth_scale.py prior` at 1M, main against the merge on its own bounded DuckDB instance, with the `bench/prior_parity.py` result | 2026-12-16 | [decisions.md, 2026-12-16](../../docs/decisions.md#2026-12-16-bounded-duckdb-steps-run-on-an-instance-of-their-own-not-on-the-kb-connection) |
| `pem_index.json` | seconds and peak RSS of DuckDB's ART index build on 3M, 12.5M and 24M synthetic `pem` keys, and whether a 100MB limit bounds or fails it (`bench/pem_index.py`) | 2026-12-16 | [decisions.md, 2026-12-16](../../docs/decisions.md#2026-12-16-bounded-duckdb-steps-run-on-an-instance-of-their-own-not-on-the-kb-connection) |
| `synth_scale.json` | seeded KG build, startup, Rust throughput and delta performance, including the 20M stop at the run's spill cap | 2026-12-11 | [Synthetic KG scale](synth_scale.md) |
| `aida_testb_wd5m_hits_k0.json` | Java-equivalent HITS on AIDA testb | 2026-12-08 (`bf1650a`) | `docs/spikes/2026-12-08-aida-prior-ranker.md` |
| `aida_testb_wd5m_pagerank_k0.json` | PageRank on AIDA testb | 2026-12-08 (`bf1650a`) | same |
| `aida_testb_wd5m_coherence_k0.json` | coherence on AIDA testb | 2026-12-08 (`bf1650a`) | same |
| `aida_testb_wd5m_prior_p30.json` | rank by prior p(e\|m), top 30 | 2026-12-08 (`bf1650a`) | same |
| `aida_testb_wd5m_hybrid_p30.json` | log prior + 2·coherence | 2026-12-08 (`bf1650a`) | same |
| `aida_testb_wd5m_ranker_p30.json` | CatBoost ranker with prior, hub cap 200 | 2026-12-08 (`bf1650a`) | same |
| `kore50_wd5m_ranker_p30.json` | that ranker out of domain, KORE50 | 2026-12-08 (`14f2e14`) | same |
| `reuters128_wd5m_ranker_p30.json` | that ranker out of domain, Reuters-128 | 2026-12-08 (`14f2e14`) | same |
| `aida_testb_wd5m_ranker_types.json` | + coarse type vs NER tag | 2026-12-08 (`980a7ae`) | `docs/spikes/2026-12-08-context-types-fastrp.md` |
| `aida_testb_wd5m_ranker_potion.json` | + dense context, potion-base-8M | 2026-12-08 (`980a7ae`) | same |
| `aida_testb_wd5m_ranker_potion_kge.json` | + FastRP coherence, AIDA testb | 2026-12-08 (`980a7ae`) | same |
| `kore50_wd5m_ranker_potion_kge.json` | same model, KORE50 | 2026-12-08 (`980a7ae`) | same |
| `reuters128_wd5m_ranker_potion_kge.json` | same model, Reuters-128 | 2026-12-08 (`980a7ae`) | same |
| `aida_testb_wd5m_ranker_minilm_kge.json` | all-MiniLM-L6-v2 instead of potion, AIDA testb | 2026-12-08 (`980a7ae`) | same |
| `kore50_wd5m_ranker_minilm_kge.json` | same, KORE50 | 2026-12-08 (`980a7ae`) | same |
| `reuters128_wd5m_ranker_minilm_kge.json` | same, Reuters-128 | 2026-12-08 (`980a7ae`) | same |
| `aida_testb_wd5m_ranker_p10_bfs.json` | two-stage ranking (prune to 10) with BFS coherence | 2026-12-08 (`2597ddf`) | commit message `2597ddf` only |
| `aida_testb_wd5m_ranker_p10_fast.json` | two-stage ranking with candidate-only coherence (no BFS) | 2026-12-08 (`2597ddf`) | `docs/reviews/2026-12-09-aida-testb-errors/report.md` (the model it analyses) |
| `embed_bench.json` | speed, memory and sample quality of candidate text encoders (`bench/embed_bench.py`) | 2026-12-08 (`980a7ae`) | not written up |
| `load_serialized.json` | HTTP load test with the old global lock (`bench/load_test.py`) | 2026-12-08 (`980a7ae`) | `docs/spikes/2026-12-08-http-concurrency.md` |
| `load_threads.json` | load test, one process with threads; overwritten in `b4d8dab` | 2026-12-08 (`980a7ae`, `b4d8dab`) | `docs/spikes/2026-12-08-http-concurrency.md` (version at `980a7ae`), `docs/spikes/2026-12-08-multiprocess-serving.md` (current) |
| `load_workers2.json` | load test, 2 workers; overwritten in `b4d8dab` | 2026-12-08 (`980a7ae`, `b4d8dab`) | same two spikes |
| `load_workers4.json` | load test, 4 workers, shared mmap | 2026-12-08 (`b4d8dab`) | `docs/spikes/2026-12-08-multiprocess-serving.md` |
| `batch_toy.json` | `/disambiguate/batch` vs N single requests, toy project (`bench/batch_throughput.py toy`) | 2026-12-10 (#70) | `docs/decisions.md`, 2026-12-10 batch route |
| `batch_toy_t1.json` | same, one batch thread (`--threads 1`) | 2026-12-10 (#70) | same |
| `batch_testb.json` | same, AIDA testb on wd5m with config D (`bench/batch_throughput.py testb`) | 2026-12-10 (#70) | same |
| `load_workers6.json` | load test, 6 workers, shared mmap | 2026-12-08 (`b4d8dab`) | same |
| `rust_spike.json` | Rust vs Python for BFS, posting-list AND and dense top-k (`bench/rust_spike.py`) | 2026-12-08 (`2597ddf`) | commit message `2597ddf` only |
| `compare_systems.json` | ReFinED (and DBpedia Spotlight, not run) against Lince on AIDA testb | 2026-12-08 (`5984679`) | commit message `5984679` only |
| `rerank_minilm6b.json` | gated cross-encoder reranker on AIDA (window, weight, threshold sweeps) | 2026-12-08 (`70552c8`) | commit message `70552c8` only |
| `rerank_speed.json` | reranker accuracy, latency and throughput after the speed work | 2026-12-09 (`01dc62e`) | cited by `combo/summary.md` |
| `tantivy_spike.json` | tantivy vs the numpy MemIndex for candidate lookup (`bench/tantivy_spike.py`) | 2026-12-08 (`c777c67`) | `docs/spikes/2026-12-08-tantivy-vs-memindex.md` |
| `dynamic_wd5m.json` | a delta on the full Wikidata5M KB (`bench/dynamic.py`) | 2026-12-08 (`c777c67`) | `docs/spikes/2026-12-08-dynamic-kb.md` |
| `kore50_wd5m_hits_k0_mem.json` | Java-equivalent HITS, KORE50, in-memory index | 2026-12-08 (`c777c67`) | `docs/spikes/2026-12-08-java-equivalent-accuracy.md`, `docs/spikes/2026-12-08-memindex-latency.md` |
| `kore50_wd5m_pagerank_k0_mem.json` | PageRank, KORE50, in-memory index | 2026-12-08 (`c777c67`) | `docs/spikes/2026-12-08-memindex-latency.md` |
| `reuters128_wd5m_hits_k0_mem.json` | Java-equivalent HITS, Reuters-128, in-memory index | 2026-12-08 (`c777c67`) | same |
| `kore50_wd5m_hits.json` | HITS, KORE50, SQL lookups (an early latency step) | 2026-12-08 (`c777c67`) | same |
| `kore50_wd5m_hits_k0.json` | HITS, KORE50, SQL lookups | 2026-12-08 (`c777c67`) | `docs/spikes/2026-12-08-aida-prior-ranker.md` (OOD baseline), latency spike |
| `kore50_wd5m_pagerank_k0.json` | PageRank, KORE50, SQL lookups | 2026-12-08 (`c777c67`) | not written up |
| `kore50_wd5m_coherence_k0.json` | coherence, KORE50 | 2026-12-08 (`c777c67`) | not written up |
| `kore50_wd5m_coherence_k10.json` | partial names k=10 + coherence, KORE50 | 2026-12-08 (`c777c67`) | not written up |
| `kore50_wd5m_coherence_k30.json` | partial names k=30 + coherence, KORE50 | 2026-12-08 (`c777c67`) | `docs/spikes/2026-12-08-java-equivalent-accuracy.md` |
| `kore50_wd5m_hits_k10.json` | partial names k=10 + HITS, KORE50 | 2026-12-08 (`c777c67`) | same |
| `kore50_wd5m_hits_partial10.json` | partial names k=10 + HITS, KORE50 (earlier run, same accuracy) | 2026-12-08 (`c777c67`) | not written up |
| `kore50_wd5m_hits_partial30.json` | partial names k=30 + HITS, KORE50 | 2026-12-08 (`c777c67`) | not written up |
| `reuters128_wd5m_hits_k0.json` | Java-equivalent HITS, Reuters-128, SQL lookups | 2026-12-08 (`c777c67`) | `docs/spikes/2026-12-08-java-equivalent-accuracy.md`, AIDA prior spike (OOD baseline) |
| `reuters128_wd5m_hits_k10.json` | partial names k=10 + HITS, Reuters-128 | 2026-12-08 (`c777c67`) | `docs/spikes/2026-12-08-java-equivalent-accuracy.md` |
| `reuters128_wd5m_pagerank_k0.json` | PageRank, Reuters-128 | 2026-12-08 (`c777c67`) | not written up |
| `reuters128_wd5m_coherence_k0.json` | coherence, Reuters-128 | 2026-12-08 (`c777c67`) | not written up |
| `reuters128_wd5m_coherence_k10.json` | partial names k=10 + coherence, Reuters-128 | 2026-12-08 (`c777c67`) | not written up |
| `reuters128_wd5m_coherence_k30.json` | partial names k=30 + coherence, Reuters-128 | 2026-12-08 (`c777c67`) | not written up |
| `kore50_dbpedia_hits_k0.json` | Java-equivalent HITS on the DBpedia SPARQL subset | 2026-12-08 (`c777c67`) | `docs/spikes/2026-12-08-java-equivalent-accuracy.md` |
| `kore50_dbpedia_pagerank_k0.json` | PageRank on the DBpedia subset | 2026-12-08 (`c777c67`) | same |
| `kore50_dbpedia_coherence_k0.json` | coherence on the DBpedia subset | 2026-12-08 (`c777c67`) | not written up |
| `kore50_dbpedia_full_hits_k0.json` | HITS on the full DBpedia 2016-10 dump, KORE50 | 2026-12-14 (base `1ef1eca`) | `docs/spikes/2026-12-14-dbpedia-full-dump.md` |
| `kore50_dbpedia_full_pagerank_k0.json` | PageRank on the full DBpedia 2016-10 dump, KORE50 | 2026-12-14 (base `1ef1eca`) | `docs/spikes/2026-12-14-dbpedia-full-dump.md` |
| `kore50_dbpedia_full_coherence_k0.json` | Coherence on the full DBpedia 2016-10 dump, KORE50 | 2026-12-14 (base `1ef1eca`) | `docs/spikes/2026-12-14-dbpedia-full-dump.md` |
| `kore50_dbpedia_full_notrans_hits_k0.json` | HITS on the full dump without transitive types (ablation), KORE50 | 2026-12-14 (base `1ef1eca`) | `docs/spikes/2026-12-14-dbpedia-full-dump.md` |
| `kore50_dbpedia_full_notrans_pagerank_k0.json` | PageRank on the full dump without transitive types (ablation), KORE50 | 2026-12-14 (base `1ef1eca`) | `docs/spikes/2026-12-14-dbpedia-full-dump.md` |
| `kore50_dbpedia_full_notrans_coherence_k0.json` | Coherence on the full dump without transitive types (ablation), KORE50 | 2026-12-14 (base `1ef1eca`) | `docs/spikes/2026-12-14-dbpedia-full-dump.md` |
| `kore50_dbpedia_full_noalt_notrans_hits_k0.json` | HITS on the full dump without derived altLabels or transitive types (ablation), KORE50 | 2026-12-14 (base `1ef1eca`) | `docs/spikes/2026-12-14-dbpedia-full-dump.md` |
| `reuters128_dbpedia_full_hits_k0.json` | HITS on the full DBpedia 2016-10 dump, Reuters-128 | 2026-12-14 (base `1ef1eca`) | `docs/spikes/2026-12-14-dbpedia-full-dump.md` |
| `reuters128_dbpedia_full_pagerank_k0.json` | PageRank on the full DBpedia 2016-10 dump, Reuters-128 | 2026-12-14 (base `1ef1eca`) | `docs/spikes/2026-12-14-dbpedia-full-dump.md` |
| `reuters128_dbpedia_full_coherence_k0.json` | Coherence on the full DBpedia 2016-10 dump, Reuters-128 | 2026-12-14 (base `1ef1eca`) | `docs/spikes/2026-12-14-dbpedia-full-dump.md` |
| `reuters128_dbpedia_full_notrans_hits_k0.json` | HITS on the full dump without transitive types (ablation), Reuters-128 | 2026-12-14 (base `1ef1eca`) | `docs/spikes/2026-12-14-dbpedia-full-dump.md` |
| `reuters128_dbpedia_full_notrans_pagerank_k0.json` | PageRank on the full dump without transitive types (ablation), Reuters-128 | 2026-12-14 (base `1ef1eca`) | `docs/spikes/2026-12-14-dbpedia-full-dump.md` |
| `reuters128_dbpedia_full_notrans_coherence_k0.json` | Coherence on the full dump without transitive types (ablation), Reuters-128 | 2026-12-14 (base `1ef1eca`) | `docs/spikes/2026-12-14-dbpedia-full-dump.md` |
| `reuters128_dbpedia_full_noalt_notrans_hits_k0.json` | HITS on the full dump without derived altLabels or transitive types (ablation), Reuters-128 | 2026-12-14 (base `1ef1eca`) | `docs/spikes/2026-12-14-dbpedia-full-dump.md` |
| `dbpedia_full_ingest.json` | Ingest stats (rows, time, peak RSS, lowest free memory and disk) of the final full-dump KB and of the two ablation KBs; table row counts and `du` sizes of the final KB; peak RSS of the six evaluation runs (not written by `evaluate.py`) | 2026-12-14 (base `1ef1eca`) | `docs/spikes/2026-12-14-dbpedia-full-dump.md` |
| `kore50_dbpedia_adapter_hits_k0.json` | HITS on the full DBpedia 2016-10 dump built by `lince ingest --dbpedia` (the adapter, #150), KORE50 | 2026-12-15 (base `786e29e`) | `docs/decisions.md`, 2026-12-15 |
| `dbpedia_adapter_ingest.json` | Ingest and evaluation of that KB: commands, row counts, seconds, peak RSS, Rust reader at 10 threads under a 5 GB cap (not written by `evaluate.py`) | 2026-12-15 (base `786e29e`) | `docs/decisions.md`, 2026-12-15 |
| `ood_shift/report.md` | Config D seeds 0 and 1 on testa, KORE50, Reuters-128 and testa without tags: error split, confidence of the errors, share of mean SHAP per feature group, groups that decide errors, gold-row feature shift (`bench/ood_shift.py report`) | 2026-12-16 (base `b0206b9`) | `docs/spikes/2026-12-16-config-d-ood-transfer.md` |
