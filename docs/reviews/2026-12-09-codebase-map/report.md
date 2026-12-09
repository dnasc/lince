# Codebase map: docs and code against docs/writing.md

Question: where does each doc and module live, where should it live, and in what order do we
get there (issue #19, input to #20 docs and #21 code)? Answer: the verdict below. Status: audit
only, nothing changed. Date 2026-12-09. Base commit `e4bb2cf`.

## Verdict

- The code is healthier than its layout: 29 flat modules, 10,888 lines in `src/lince`, no
  module-level import cycle. But 5 files hold 5,050 lines (46%), and `disambiguate.py` (1,222
  lines) mixes candidates, features, pruning, ranking and model-card checks. Two cycles exist
  only through function-level imports: `kb` <-> `build`, and `project` <-> `refresh` <->
  `training`.
- The README is 320 lines; 190 of them (lines 131-320) are results, spikes, concurrency notes
  and a roadmap. Its headline accuracy (0.861 testb) is superseded by
  `experiments/ablation_d/results.md` (base D 90.11). One "limit" contradicts a section above
  it. `docs/spikes/` does not exist yet.
- Biggest code problems: god-modules (`disambiguate`, `kb`, `project`); long functions
  (`cli._main` 361 lines, `training.train_project` 216); 23 functions above complexity 10 (13
  in `src/`); `experiment.py` carries 43 of the 142 basedpyright baseline entries; `bench/`,
  `scripts/` and `spike/` hold 45 files (6,327 lines), about 17 of them one-off or
  unreferenced.
- Cheap debt first: 25 `zip` strict and 9 lambda assignments in `src/`, a few clippy lints. A
  size gate (file and function limits) can be added at today's values with no risk, then
  ratcheted.
- Recommended order: docs first (#20, no code risk). Then code: gate and cheap debt, archive
  bench and scripts, split `disambiguate`, split `kb`, split `cli`/`api`, split
  `project`/`experiment`, then package moves. Anything touching `rust_engine.py`,
  `artefacts.py`, `annotate.make_rust_engine`, `refresh.py` or `rust/` waits for #18.
- Owner decision needed: #20 says "move results to `results/`", but the 2026-12-09 decision
  "Existing result folders stay where they are" is active. This plan keeps the folders and adds
  an index.
- Trap for any module move: `featcache.py:244,262` pickles `lince.featcache.Table`. Renaming it
  makes every cached feature table unreadable and forces re-extraction, which needs a KB load
  of about 5 GB.

## How it was measured

Worktree at `e4bb2cf` after `uv sync`. Helper scripts (`astmap.py`, `refs.py`) were throwaway
and are not committed.

| what | command |
|---|---|
| module lines | `wc -l src/lince/*.py` |
| defs and function lengths | an AST script over `src/lince` (function spans by `lineno`/`end_lineno`) |
| import edges and cycles | the same script listing `from .x import` edges, then Tarjan SCC |
| ruff debt with ignores off | `ruff check . --isolated --select E,W,F,I,N,UP,B,C4,SIM --ignore E501 --statistics` |
| complexity | `ruff check . --isolated --select C901 --config 'lint.mccabe.max-complexity=10' --output-format concise` |
| statements, args, branches | `ruff check src --isolated --select PLR0915` (also `PLR0913`, `PLR0912`) |
| basedpyright baseline | python over `.basedpyright/baseline.json`, grouped by file and rule |
| clippy | `cargo clippy --manifest-path rust/lince_core/Cargo.toml --release -- -W clippy::<each allowed lint>` |
| doc mentions | name-substring match over the repo (`nn.py`, `common.py` hits are partly false) |

Not run: `make check`, the test suite, basedpyright itself, coverage. `--isolated` also drops
`per-file-ignores`, so B023 and SIM115 show up in counts that `pyproject.toml` hides.

## 1. Docs inventory

### README.md (320 lines)

| lines | section | length | kind | target | status |
|---|---|---|---|---|---|
| 1-12 | intro | 12 | overview | README | keep; add "what it is not" in 2 lines |
| 13-42 | Architecture (ASCII + table vs Java) | 30 | overview + reference | one diagram in README, rest in `docs/architecture.md` | move; duplicates `docs/architecture.md` figure 1 |
| 43-50 | Versioned graph | 8 | reference | `docs/architecture.md` | move |
| 51-73 | Fidelity to the Java code | 23 | reference | `docs/architecture.md` or `docs/fidelity.md` | move; the "departures" list is a decision, record it in `docs/decisions.md` |
| 74-80 | Development | 7 | overview (gate) | README | keep |
| 81-99 | Usage | 19 | overview (how to run) | README, 6-8 commands | keep, trim; `serve` variants go to own-kg.md |
| 100-130 | Your own knowledge graph | 31 | overview + how-to | README keeps 5 lines; rest in `docs/own-kg.md` | merge; duplicates own-kg sections 2, 5, 6 |
| 131-193 | Results (ingest, latency, tantivy, accuracy) | 63 | experiment + spike | `docs/spikes/2026-12-08-*.md` (memindex latency, tantivy vs memindex, Java-equivalent accuracy) | move; partly stale |
| 194-245 | AIDA anchor prior and ranker | 52 | experiment | `docs/spikes/2026-12-08-aida-prior-ranker.md` | move; stale |
| 246-267 | Context, types, graph embeddings | 22 | experiment | `docs/spikes/2026-12-08-context-types-fastrp.md` | move; stale (superseded by `bench/results/combo/summary.md` and `experiments/*/results.md`) |
| 268-281 | Concurrency | 14 | spike | `docs/spikes/2026-12-08-http-concurrency.md` | move |
| 282-305 | Scaling the read path + Dynamic KB | 24 | spike | `docs/spikes/2026-12-08-multiprocess-serving.md`; Dynamic KB in its own spike | move; Dynamic KB sits under the wrong heading |
| 306-320 | Known limits and next steps | 15 | roadmap | issues; facts to own-kg or architecture | delete after issues exist; stale |

Stale in the README, each checked against a file:

- Lines 194-267 give 0.829 and 0.861 as best; `sed -n 12p experiments/ablation_d/results.md`
  shows base D at 90.11 ± 0.35 on testb.
- Lines 306-309 say requests are serialised per process and concurrency was not measured;
  lines 268-281 measure it and say the global lock was removed.
- Line 70 "popularity, context and acronym search not ported" is true of the `classic`
  profile only.
- Rust engine, profiles and `lince build` appear mid-file, after the results.
- No `agdistis-ng` or `--no-sync` left (`grep -rIn "agdistis-ng\|no-sync"` over README, docs,
  rust notes, bench, scripts, src, tests, examples, experiments, Makefile, spike). "AGDISTIS"
  stays as the origin of `classic` and `POST /AGDISTIS`, which is legitimate.
- Claim checks against `bench/results/*.json`: confirmed 0.829
  (`aida_testb_wd5m_ranker_p30.json`), 0.861 (`..._ranker_potion_kge.json`, 0.8606), 0.865
  (`..._ranker_minilm_kge.json`, 0.8647), 0.688 and 0.722 (`prior_p30`, `hybrid_p30`),
  serialised 19.3 docs/s (`load_serialized.json`). Partial: tantivy p50 "8.6-14.9"
  (`tantivy_spike.json` has 14.85; the lower bound is not in the file). Unverified, no result
  file: ingest 57 s, startup 1.6 s, the latency table, Dynamic KB 1.6 s.

### docs/

| file | lines | kind | status |
|---|---|---|---|
| `writing.md` | 58 | reference | keep |
| `decisions.md` | 184 | decision | keep; 8 entries, all 2026-12-09; missing entries for the Java departures and the tracked gold TSV |
| `architecture.md` | 123 | overview/reference | keep; stale: line 121 says Rust "refuses when a delta overlay is present" (no longer true since #16); line 122 "queued" is roadmap; drop the date in the title |
| `own-kg.md` | 401 | how-to + reference | keep, split into `own-kg.md` (sections 1-2, 5, 6), `config-reference.md` (3-4), `delta-api.md` (7); section 9 names scripts and bench files this plan archives |
| `experiments.md` | 126 | how-to + reference | keep; "Feature groups" duplicates the registry in `features.py` (`lince features` exports it); cites `bench/train_ranker.py` and `bench/combo_eval.py` |

### Results and experiment notes

| path | size | kind | status |
|---|---|---|---|
| `bench/results/*.json` | 51 files | experiment outputs | keep in place (decision); add an index |
| `bench/results/{graph,lev,gnn}/` | 56 + 46 + 12 JSON, no note | experiment outputs | keep; no file says what question each ran: index line per folder, or archive |
| `bench/results/combo/summary.md` | 65 | experiment | keep; best-written doc (selection rule fixed before testb, 3 seeds), the template |
| `bench/results/neural/summary.md` | 32 | spike (no-go) | move to `docs/spikes/2026-12-09-neural-scorer.md`, keep `runs.jsonl` |
| `bench/results/error_analysis_testb.md` | 143 | review | move to `docs/reviews/2026-12-09-aida-testb-errors/report.md`; its scripts were in ignored `.tmp/`, so not reproducible: say so |
| `bench/results/{rust_spike,tantivy_spike}.json` | 2 | spike outputs | keep, referenced from the new spike files |
| `experiments/ablation_d/results.md` | 26 | experiment | keep |
| `experiments/second_pass/results.md` | 27 | experiment | keep; header says `commit b90d0f0 (dirty)` |
| `experiments/*.yaml` | 2 | config | keep |

### Rust, examples, spikes, docstrings

| path | lines | kind | status |
|---|---|---|---|
| `rust/DESIGN.md` | 185 | design + performance record | split: design stays; "Performance" and "Where the time went" (82-173) become `docs/spikes/2026-12-08-rust-engine-performance.md`; "Feature groups (future plug-in point)" is roadmap, so an issue |
| `rust/NOTES-gbdt.md` | 81 | research | move to `research/gbdt-in-rust/notes.md`; its UNVERIFIED marks are correct |
| `examples/toy_kg/` | 9 tracked files; `make_toy.py` 538 lines | example | keep |
| `spike/neural/*` | 4 files, 443 lines | spike code | `spike/` is not a writing.md place; move to `research/neural-scorer/`; `run_s2.sh` hard-codes an absolute home path |
| `CLAUDE.md`, `AGENTS.md` | 1, 102 | agent files | keep |
| docstrings as docs | | | `scripts/build_*.py` docstrings are the only usage text for the wd5m pipeline; `Settings` (`disambiguate.py:43-119`) is the settings reference; link both from a new `docs/config-reference.md` |
| `data/corpus/gold_wikidata.tsv` | 22 kB | data | tracked through a `.gitignore` exception while AGENTS.md says never commit data; record a decision or move to `tests/fixtures/` |

### Slim README outline (about 90 lines, a guess)

| section | lines |
|---|---|
| title, what it is and is not (disambiguation, not NER), status | 10 |
| quick start (`make sync hooks`, toy KG, `lince build`, `lince serve`) | 20 |
| pipeline in one diagram + profiles table | 25 |
| gate and process (links to AGENTS.md, decisions.md) | 8 |
| where things live (code, docs, spikes, reviews, results, experiments, research) | 15 |
| three headline numbers, each linked to its spike or experiment | 8 |
| license, origin | 4 |

## 2. Code inventory

### `src/lince`

Columns: lines (`wc -l`), top-level functions / classes, all defs, three longest functions.

| module | lines | fn/cls | defs | longest | responsibility |
|---|---|---|---|---|---|
| disambiguate | 1222 | 2/4 | 41 | run 107, _cheap_columns 105, _candidates 86 | Settings, model-card check, candidates, pruning, features, ranking |
| project | 1117 | 14/7 | 54 | _kb 86, refresh 85, _descriptions 55 | config resolve, Project, Builder, RerankingDisambiguator |
| kb | 1075 | 2/2 | 49 | apply_delta 118, _remove 64, _sql_search_tokens 62 | DuckDB KB: ingest, versions, deltas, locking, follow, compaction, SQL lookups, prior |
| experiment | 792 | 29/3 | 33 | run_experiment 128, render_markdown 86, summarise 70 | ablation runner, second stage, report |
| cli | 644 | 11/0 | 11 | _main 361, _project_command 91, _serve_project 50 | argparse and dispatch, about 15 subcommands |
| memindex | 595 | 4/2 | 21 | merged 82, build 60, search_tokens 37 | in-memory label/token index with overlay |
| training | 463 | 10/0 | 11 | train_project 216, evaluate_project 64, fit_catboost 43 | prior cross-fit, train, evaluate |
| build | 439 | 13/0 | 13 | build_dense 62, build_fastrp 55, build_type_index 52 | artefact builders |
| features | 421 | 14/1 | 15 | _leaf 88, switch_on 33, export 25 | feature-group registry, column order |
| graph | 405 | 7/2 | 25 | bfs_subgraph 50, out_edges 36, csr_arrays 34 | CSR GraphVersion, BFS, HITS, PageRank |
| featcache | 333 | 12/2 | 20 | _extract 53, table 31, load_docs 27 | pickled feature tables |
| gnn | 312 | 8/1 | 15 | make_model 55, gnn_columns 55 | GNN index and features |
| annotate | 301 | 7/2 | 14 | annotate_corpus 99, make_rust_engine 52 | bulk annotate, engine selection |
| corpus | 293 | 21/1 | 21 | parse_document 27, iter_parquet 20 | JSONL/Parquet I/O |
| refresh | 271 | 9/1 | 11 | _refresh_pagerank 44 | refresh derived rows after a delta |
| etypes | 255 | 5/2 | 16 | build_vocab 47, type_columns 41 | fine types, mention typer |
| graphfeat | 244 | 5/2 | 14 | mw_relatedness 45, ppr_mass 41 | graph-derived features |
| deltas | 221 | 7/2 | 15 | apply_spec 36 | delta spec and job runner |
| api | 214 | 3/1 | 11 | create_app 137, delta 49 | FastAPI app |
| text | 201 | 13/0 | 13 | ngram_similarity 33 | Java-fidelity normalisation |
| dense | 176 | 5/2 | 14 | __init__ 21 | dense index and encoder |
| rust_engine | 176 | 4/1 | 7 | make_engine 97 | builds the PyO3 engine |
| artefacts | 171 | 8/1 | 12 | apply_patch 35 | per-entity artefact arrays and patch overlay |
| rerank | 137 | 9/1 | 11 | mention_text 22 | cross-encoder rerank |
| fastcoh | 107 | 5/0 | 6 | candidate_relation 40 | fast coherence |
| prior | 101 | 5/0 | 5 | load_prior 20 | prior from aliases |
| nif | 78 | 1/2 | 2 | read_nif 28 | NIF reader plus `Document`/`Mention` types |
| adapters | 69 | 2/0 | 2 | wikidata5m 30 | triple adapters |
| aida | 52 | 3/0 | 3 | to_document 17 | AIDA reader |

Distribution (same AST script): 485 functions; median length 9, p90 41, p99 118, max 361; 36
over 50 lines, 7 over 100. Files: median 271 lines, 10 over 400, 6 at 595 or more.

Other code (`wc -l`): `rust/lince_core/src` 3,527 lines (`engine.rs` 2,159 with 59 `fn`,
longest `annotate_impl` about 246 by a rough count; `gbdt.rs` 460, `text.rs` 321, `perf.rs`
268, `lib.rs` 223, `digits.rs` 96). `tests/`: 26 files, 3,906 lines.

### Import graph (`*` = function-level import)

- Fan-in: `kb` 11, `nif` 10, `dense` 8, `project` 6, `disambiguate` 6, `etypes` 5.
- `disambiguate` imports 11 siblings (artefacts, dense, etypes, fastcoh, features, gnn, graph,
  graphfeat, kb, nif, text). `cli` imports 13 (6 lazy). `project` imports 10 (6 lazy).
- Cycles through lazy imports only: `kb` -> `artefacts*`, `build*` while `build` -> `kb`;
  `project` -> `refresh`, `training*`; `refresh` -> `project*`; `training` -> `project`.
  Module-level SCC: none.
- `cli.py:448,528` name `lince.api:app_from_env` as a string for uvicorn.
- Importers outside the package (tests, bench, scripts, examples, spike): `kb` 23, `adapters`
  18, `aida` 17, `disambiguate` 15, `nif` 14, `rust_engine` 8, `graph` 8. Re-export shims make
  moves mechanical.

### bench/ (23 files, 3,696 lines), scripts/ (18, 2,188), spike/neural/ (4, 443)

| file | lines | purpose | refs | verdict |
|---|---|---|---|---|
| bench/evaluate.py | 198 | accuracy/latency on NIF | README, docs, src messages | keep |
| bench/train_ranker.py | 328 | train ranker with feature cache | README, docs, src | keep until `lince experiment` covers it; duplicates `oof_scores` |
| bench/combo_eval.py | 123 | evaluate cards, one KB load | docs, combo summary | keep |
| bench/dynamic.py | 141 | delta benchmark | README | keep |
| bench/load_test.py | 87 | HTTP load test | README | keep |
| bench/rust_perf.py | 374 | Rust perf and parity (`main` cx 22) | DESIGN.md | keep, refactor `main` |
| bench/rust_deltas.py | 114 | Rust before/after delta | decisions.md | keep (useful for #18) |
| bench/train_cross_encoder.py | 385 | dump and fine-tune cross-encoder (`train` cx 18) | eval_rerank, combo_rerank | keep while the `quality` profile exists |
| bench/rust_annotate.py | 83 | Rust annotate per thread | none | archive (guess: `rust_perf` covers it) |
| bench/throughput.py | 65 | in-process throughput | none | archive (guess) |
| bench/http_latency.py | 50 | sequential HTTP latency | none | archive; the README latency table cites no file |
| bench/rust_spike.py | 234 | spike (cx 25) | pyproject ("kept as a record") | archive |
| bench/tantivy_spike.py | 189 | spike | README | archive with its spike file; frees the `tantivy` dev dep |
| bench/fastcoh_bench.py | 69 | spike | pyproject | archive |
| bench/embed_bench.py | 225 | encoder benchmark | pyproject | archive |
| bench/eval_rerank.py | 250 | reranker eval | none | archive with the study |
| bench/rerank_speed.py | 347 | reranker speed, reads ignored `.tmp/rerank/` | none | archive (not reproducible) |
| bench/combo_rerank.py | 84 | reranker on dump | combo summary | archive with the study |
| bench/neural_extract.py | 78 | features for the neural spike | neural summary | archive with `spike/neural` |
| bench/compare_{common,refined,spotlight}.py | 74, 78, 110 | external comparison; spotlight "NOT RUN" | none | archive |
| bench/sweep.sh | 10 | loops `evaluate.py` over 6 configs | none | archive (superseded by `lince experiment`) |
| scripts/build_{coarse_types,dense,fastrp,graph_aux,types,team_flags,descriptions}.py | 212, 53, 51, 31, 103, 72, 38 | wd5m builders; dense, fastrp, graph_aux, descriptions wrap `lince.build` | README, docs, src | keep; candidates to fold into `lince build --preset wd5m` (guess) |
| scripts/build_pem.py | 62 | ReFinED LMDB to parquet | README, docs | keep |
| scripts/ingest_wd5m.py | 28 | ingest + peak memory | README | archive (`lince ingest --wd5m` exists) |
| scripts/map_gold_wikidata.py | 70 | map gold to QIDs | README | keep or archive (made the tracked TSV) |
| scripts/fetch_dbpedia_subset.py | 282 | DBpedia SPARQL subset | README | archive |
| scripts/fetch_corpora.sh | 7 | download NIF corpora | none | keep, mention in README |
| scripts/train_gnn.py, build_gnn_inputs.py, prepare_gnn_data.py | 433, 135, 177 | GNN pipeline (`prepare_gnn_data` cx 14) | own-kg, src messages | keep; the only way to build `gnn`; fold into `lince.gnn` with the multitask GNN design |
| scripts/train_typer.py, prepare_typer_data.py | 214, 115 | mention typer | docs, src | keep, same remark |
| scripts/process_policy.py | 105 | commit/PR policy | AGENTS, CI, tests | keep |
| spike/neural/* | 443 | neural spike | neural summary | move to `research/` |

Duplicated logic (AST pass over top-level names): `_now` in `build.py` and `training.py`;
`drop_tags` in `featcache.py` and `training.py`; `oof_scores` in `experiment.py` and
`bench/train_ranker.py`; `load_docs` in `featcache.py`, `bench/compare_common.py`,
`bench/train_cross_encoder.py`; `timeit` in two Rust benches. Feature computation exists twice
by design (Python reference, `engine.rs`); `features.py` is the only shared description.

## 3. Domains and coupling

| domain | modules today | seam that exists | missing or leaking |
|---|---|---|---|
| Text and core types | `text`, `nif` | pure functions; Rust twin `text.rs` | `nif.py` holds a reader and the `Document`/`Mention` types (fan-in 10) |
| Corpus and annotate | `corpus`, `aida`, `nif`, `annotate` | `read_*` per format | no reader registry; `annotate.py` owns engine selection |
| KB storage, versions, deltas | `kb`, `deltas`, `adapters`, `refresh`, `memindex` | `KnowledgeBase` | `kb.py` mixes ingest, locking, follower, SQL fallback lookups, prior and coarse types (49 defs); lazy imports of `artefacts`/`build` form a cycle |
| Graph | `graph`, `fastcoh`, `graphfeat` | `GraphVersion` | storage and algorithms in one file; 10 baseline errors |
| Candidates and index | `memindex`, `kb._sql_search_*`, `Disambiguator._candidates/_search*/_add_*`, `dense` | `MemIndex.search_*` | candidate logic lives inside `Disambiguator` (`_candidates` cx 23, 86 lines) |
| Features and registry | `features`, `Disambiguator._cheap_columns/_features/_extra_graph_columns/second_columns`, `graphfeat`, `etypes.type_columns`, `gnn.gnn_columns` | the registry (column order, `lince features`) | the code that computes columns is in `disambiguate.py`; the registry only names them |
| Ranking, GBDT, cards | `disambiguate.check_model_card`, `_model/_prune_model`, `training`, `featcache`, `experiment` | model card JSON | `check_model_card` (60 lines) sits in the pipeline module; `training.fit_catboost` and `bench/train_ranker.py` both fit |
| Dense, GNN, types artefacts | `dense`, `gnn`, `etypes`, `artefacts`, `build`, `refresh`, `scripts/` | `artefacts.apply_patch` | build code split across `build.py`, `project.Builder`, 6 scripts; no artefact interface |
| Engines | `disambiguate` (Python), `rust_engine`, `annotate`, `rust/lince_core` | `make_engine`; card feature list | no `Engine` protocol; duck typing across `Disambiguator`, `RerankingDisambiguator`, Rust |
| Serving | `api`, `cli._serve_project` | `create_app` | `create_app` 137 lines, cx 23 |
| Project, build, training, prior | `project`, `build`, `training`, `prior` | `Project`, `Builder` | `project.py` 1,117 lines, 7 classes; cycle with `refresh`/`training` |
| CLI | `cli` | argparse | `_main` is one 361-line if-chain, cx 23 |
| Experiments | `experiment`, `featcache`, `training.evaluate_project`, `bench/` | YAML runner | `experiment.py` mixes parsing, running, second stage, rendering; 43 baseline errors |

God-modules: `disambiguate` (1,222 lines, 41 defs), `kb` (1,075, 49 defs, 11 importers),
`project` (1,117, 54 defs), `engine.rs` (2,159). `Settings` is both the feature-cache key and
the model-card binding, so renaming a field changes cache keys (`featcache.key_parts`).

## 4. Gate ratchet debt

| gate | now | cheap? |
|---|---|---|
| ruff B905 | 51 total, 25 in `src` | mechanical, but `strict=True` can raise on unequal lengths: one PR with tests |
| ruff N806/N803 | 34 + 9 total, 1 in `src` | cheap in `src`; numeric `X`, `K` elsewhere are conventional, keep a per-file ignore for scripts and bench |
| ruff E731 | 12 total, 9 in `src` | cheap |
| ruff E402 | 9, scripts with `sys.path` | disappears when scripts are archived |
| ruff E741 | 5, none in `src` | cheap |
| ruff N812/N817/N818 | 4 + 1 + 1; N817, N818 in `src` | cheap; check public names |
| ruff B023/SIM115 | 16 / 8, hidden by per-file ignores | go with the archive |
| ruff I001 | 7 (4 in `src`) | artefact of `--isolated`, not real debt |
| complexity above 10 | 23 functions (13 in `src`; worst `api.create_app`, `cli._main`, `disambiguate._candidates`, all 23); limit 23 (the decision text says 22) | the archive removes 4 of the 10 outside `src` |
| statements above 50 (PLR0915) | 10 in `src`; `cli._main` 156 | not gated today |
| args above 5 (PLR0913) | 21 in `src` | not gated today |
| basedpyright baseline | 142 entries (decision says 146): `experiment.py` 43, `disambiguate.py` 13, `graph.py` 10, `kb.py` 9, `gnn.py` 8, `training.py` 7, `nif.py` 7, tests 24 across 9 files; by rule `reportArgumentType` 77, `reportOptionalSubscript` 19, `reportAttributeAccessIssue` 19 | `experiment.py` (42 of 43 are `reportArgumentType`) and `nif.py` (7) look like one pattern each: probably cheap (guess) |
| clippy allows | 6 lints, 20 warnings: chunks_exact 9, too_many_arguments 4, type_complexity 3, needless_range_loop 2, map_entry 1, manual_checked_ops 1 | map_entry and manual_checked_ops: one line each; chunks_exact touches hot loops; too_many_arguments goes with splitting `engine.rs` |
| coverage | `fail_under = 80`; 85.1% locally with the KB (decision) | not measured here |

## 5. Target layout

Behaviour-preserving: only module paths change. Each old path keeps a re-export shim for one
release, and a test asserts the shim names. Keep `lince.featcache.Table` importable at its old
path, or bump the cache key.

```
src/lince/
  core/         Document, Mention (from nif.py), text.py, Settings, model card check
  corpus/       readers: jsonl, parquet, nif, aida; convert; registry
  kb/           store.py, ingest.py, versions.py (delta, follow, lock), sql_lookup.py, adapters.py, deltas.py, refresh.py
  graph/        csr.py, algos.py (bfs, hits, pagerank), fastcoh.py, features.py (MW, PPR)
  index/        memindex.py, dense.py, candidates.py (now inside Disambiguator)
  features/     registry.py, columns_*.py (cheap, graph, types, gnn, team, second), featcache.py
  ranking/      pipeline.py (Disambiguator.run), prune.py, model.py (load, card check), rerank.py
  artefacts/    base.py (Artefact protocol: build, path, fingerprint, patch), dense, fastrp, types, gnn, graph_aux
  engines/      protocol.py (Engine), python.py, rust.py (rust_engine.py + make_engine), annotate.py
  serving/      app.py, routes.py, delta job runner
  project/      config.py, project.py, builder.py, training.py, prior.py
  experiments/  runner.py, second_stage.py, report.py
  cli/          __init__.py (main), one module per subcommand group
```

Public interfaces (names are guesses, fixed per PR): `core` (`Document`, `Mention`,
`Settings`, `check_model_card`), `kb` (`KnowledgeBase`, `Config`), `graph` (`GraphVersion`,
`bfs_subgraph`, `hits`, `pagerank`), `index` (`MemIndex`, `DenseIndex`, `Candidates`),
`features` (`FEATURES`, `columns(settings)`, `FeatureStore`), `ranking` (`Disambiguator`),
`engines` (`Engine`, `make_engine`), `serving` (`create_app`), `project` (`Project`,
`build_project`, `train_project`), `cli` (`main`).

Layer rule, enforced by an AST test or `import-linter`: `core` imports nothing; `graph`,
`index`, `kb` import `core` only; `features` imports those; `ranking` imports below it;
`engines`, `serving`, `project`, `experiments` and `cli` sit on top. Nothing imports from a
higher layer. This removes both hidden cycles: `kb` stops importing `build`, and `refresh`
moves under `kb` and takes its inputs as arguments.

| now | goes to |
|---|---|
| `Settings`, `Result`, `Trace`, `check_model_card` | `core/settings.py`, `ranking/model.py` |
| `Disambiguator._candidates/_search*/_add_*/_dense_pool/coref_*` | `index/candidates.py` |
| `Disambiguator._cheap_columns/_features/_extra_graph_columns/second_columns/_*_columns` | `features/columns_*.py` |
| `Disambiguator._prune*`, `run` | `ranking/prune.py`, `ranking/pipeline.py` |
| `kb` ingest, `_load_from_raw`, `_cluster_and_index`, `load_pem`, `load_coarse_types` | `kb/ingest.py` |
| `kb` `apply_delta/_remove/_publish/follow/refresh`, lock | `kb/versions.py` |
| `kb._sql_*`, `search_*`, `entity_facts` | `kb/sql_lookup.py` |
| `project.Builder` | `project/builder.py`, artefact steps into `artefacts/*` |
| `project._kb/refresh/_rebuild_derived` | `project/project.py`, `kb/refresh.py` |
| `project.RerankingDisambiguator` | `ranking/rerank.py` |
| `cli._main` | one function per subcommand |
| `api.create_app` | `serving/routes.py`, `serving/app.py` |
| `experiment.py` | `experiments/runner.py`, `second_stage.py`, `report.py` |
| `rust_engine.py`, `annotate.make_rust_engine` | `engines/rust.py` (after #18) |
| `engine.rs` | `engine/{candidates,features,rank,annotate}.rs` (after #18) |

Size limits, grounded in the measured distribution:

| limit | today | proposal | enforced by |
|---|---|---|---|
| file lines in `src/lince` | median 271, max 1,222, 6 files at 595 or more | 600 now with an exception table at today's values that only shrinks; 500 after the splits | `tests/test_layout.py` (AST + line count), so `make check` fails |
| function lines | median 9, p90 41, max 361; 36 over 50, 7 over 100 | 60 first (guess: about 20 listed exceptions), later 50 | same test, or ruff `PLR0915` with `max-statements = 50` (10 violations today) |
| complexity | 23 | 23 -> 15 after `cli`, `api`, `_candidates` are split -> 10 | `max-complexity` in `pyproject.toml` |
| arguments | 21 over 5 in `src` | gate `PLR0913` at a level that passes today (not measured), then lower | ruff |
| `.rs` file lines | `engine.rs` 2,159 | 800 | same test over `rust/lince_core/src/*.rs` |
| layer imports | 2 hidden cycles | none from a higher layer | same test or `import-linter` |

Per AGENTS.md, each new gate is first seen failing: the test commit shows it failing on a
synthetic oversized file, then the exception table is set to today's values.

bench/scripts target: archive 17 files (git history is the archive; the matching spike file
keeps one line each). bench: `rust_spike`, `tantivy_spike`, `fastcoh_bench`, `embed_bench`,
`compare_{common,refined,spotlight}`, `rerank_speed`, `combo_rerank`, `eval_rerank`,
`neural_extract`, `sweep.sh`, `http_latency`, `throughput`, `rust_annotate`. scripts:
`ingest_wd5m.py`, `fetch_dbpedia_subset.py`. This drops the B023, SIM115 and C901 per-file
ignores. Keep: `evaluate`, `train_ranker`, `combo_eval`, `dynamic`, `load_test`, `rust_perf`,
`rust_deltas`, `train_cross_encoder`, the wd5m builders, the GNN and typer scripts,
`process_policy.py`, `fetch_corpora.sh`. Move `spike/neural` to `research/neural-scorer/`.
Each deletion PR also edits the doc citations listed above.

## 6. Ordered plan

D = #20 (docs), C = #21 (code). Every step is one PR, behaviour-preserving and independently
mergeable. "#18" marks overlap with the open Rust engine issue.

| # | step | issue | risk | verify | #18 |
|---|---|---|---|---|---|
| D1 | `docs/spikes/` files for the README results (latency evolution, tantivy, AIDA prior/ranker, context/types/FastRP, concurrency, multiprocess, dynamic KB), each with a claim-check table | #20 | low | tables; re-read 5 numbers per file against the JSON | no |
| D2 | results index (`bench/results/INDEX.md`; owner confirms the place); move `neural/summary.md` and `error_analysis_testb.md` | #20 | low | every link resolves | no |
| D3 | README to about 90 lines; architecture and Fidelity into `docs/architecture.md`; roadmap lines become issues; decision entries for Java departures and the gold TSV | #20 | low | line count; no orphaned anchor | no |
| D4 | stale text: `architecture.md`, `own-kg.md` section 9 and split, `experiments.md` refs; DESIGN.md performance to a spike; `NOTES-gbdt.md` to `research/` | #20 | low | grep removed names; read against `rust_engine.py` and `decisions.md` | docs under `rust/` only |
| C1 | `tests/test_layout.py`: file, function, complexity limits at today's values (layer rules listed, not failing) | #21 | low | synthetic oversized file fails it; `make check` | no |
| C2 | cheap ruff debt in `src`: B905 (25), E731 (9), N817/N818/N806 (3); remove an ignore line only at count 0 | #21 | low; `strict=True` may raise | `make check`; parity tests | no |
| C3 | archive bench and scripts per section 5; fix doc refs; drop per-file ignores (before D4) | #21 | low | grep each name; `make check` | keeps `rust_deltas.py` |
| C4 | basedpyright: clear `nif.py` (7) and `experiment.py` (43); regenerate baseline | #21 | low | baseline only shrinks | no |
| C5 | split `disambiguate.py` into `core/settings`, `ranking/model`, `features/columns_*`, `index/candidates`, `ranking/pipeline`, same `Disambiguator` and old import path; card column order untouched | #21 | medium: 15 external imports, feature order | `test_features.py`, `test_levers.py`, `test_rust_engine.py` parity on AIDA testb with the KB; `check_model_card` on an existing card; `lince features` diff empty | does not touch `rust_engine.py` |
| C6 | split `kb.py` (ingest, versions, sql_lookup); remove lazy `kb` -> `build`/`artefacts` imports via callbacks | #21 | medium: locking, delta log | `test_kb*.py`, `test_incremental_refresh.py`, `test_memindex.py` | `kb.apply_delta` calls `artefacts`: after #18 |
| C7 | `cli._main` into per-subcommand functions; `api.create_app` into route functions | #21 | low | `test_api.py`, `test_annotate.py`, `test_corpus_formats.py`; `--help` diff empty | no |
| C8 | split `project.py` and `experiment.py`; break the `project`/`refresh`/`training` cycle | #21 | medium | `test_project.py`, `test_experiment.py`; `make -C examples/toy_kg all` | `refresh.py` overlaps: after #18 |
| C9 | package moves and shims (`engines/`, `artefacts/`), `Engine` and `Artefact` protocols, `featcache.Table` pickle path | #21 | high | full `make check`; parity; `lince experiment --dry-run`; a cached table still loads | after #18 |
| C10 | split `engine.rs` by stage; clear clippy allows one at a time | #21 | high | `tests/test_rust_*.py` parity; `make rust-lint` | after #18 |
| C11 | ratchet: complexity 23 -> 15 -> 10, file limit 600 -> 500, arguments gate, layer rules failing | #21 | low | `make check` | no |

Order: D1-D4 and C1-C4 can run in parallel worktrees (C3 before D4, since both edit docs that
cite bench files). C5-C8 are sequential. C9 and C10 wait for #18.

## Measured and guessed

Measured: every cell with a command above (line counts, defs, longest functions, edges, ruff,
clippy, baseline, reference counts, the spot-checked README numbers).

Guessed: which benches are redundant (`rust_annotate`, `throughput`), that `strict=True` is
safe, the effect of the 60-line limit, that the `reportArgumentType` clusters are cheap, the
`PLR0913` level, the `annotate_impl` length, the 90-line README, the package and function
names in section 5.

Not run: `make check`, the test suite (the parity tests need the KB), basedpyright, coverage.
