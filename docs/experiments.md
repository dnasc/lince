# Experiments and ablations

Any ranker component can be switched off (or on) and compared with **one declarative command and one results
table**:

```
lince experiment experiments/ablation_d.yaml            # train, early-stop, score, write the table
lince experiment experiments/ablation_d.yaml --dry-run  # resolve variants and columns (no KB, no training)
lince experiment experiments/ablation_d.yaml --select-only   # iterate without touching the report splits
```

Results land in `experiments/<name>/results.md` and `results.json` (ignored by git; record the
finding in `docs/decisions.md`);
finished runs and feature tables are cached under `.lince-cache/`, so re-running is cheap and a crashed run resumes.
`experiments/ablation_d.yaml` ablates the full Wikidata5M setup ("config D"); that setup, the accuracy
protocol and the published numbers are in [results.md](results.md).

## Feature groups (`src/lince/features/registry.py`)

Every ranker column belongs to exactly one **leaf group**; composites name unions. `Settings.drop_features`,
the YAML variants and `bench/train_ranker.py --drop-features` all accept group names.

| group | columns | switched on by |
|---|---|---|
| `prior` | prior, log_prior, prior_rank, prior_rel, src_prior | always |
| `string` | src_exact, src_fuzzy, src_partial, string_sim | always |
| `popularity` | log_indegree, indegree_rank | always |
| `mention` | n_candidates, mention_chars/tokens, n_mentions, mention_tag, entity_coarse, type_match | always |
| `dense` | dense_sim/rank/gap, has_description, src_dense | `dense_path` (zeros without) |
| `csr_coherence` | coherence, coherence_gap | always (stage `full`) |
| `hits` | hits_auth, local_pagerank | always (stage `full`) |
| `kge` | kge_coh, kge_coh_w, kge_gap | `kge_path` |
| `coref` | coref_* | `coref` |
| `team` | cand_is_team, mention_team_share, doc_sportiness, doc_digits | `team_path` |
| `types` | type_* | `type_path` |
| `doc_context` | doc_sim, doc_sim_gap | `doc_context` (needs `dense`) |
| `gnn_sim`, `gnn_coh` | gnn_sim/rank/gap; gnn_coh/coh_w/coh_gap | `gnn_path` |
| `pagerank`, `mw`, `ppr`, `tc` | the `graph.signals.GROUPS` of the same name | `graph_extra` |
| `second_pass` | s1, s1_gap, p1, coh2, ... | stage `second` |

Composites: `base` (prior, string, popularity, mention), `gnn` (gnn_sim, gnn_coh), `graph` (csr_coherence, hits,
kge, gnn_coh, pagerank, mw, ppr, tc: every signal computed from the link graph or from embeddings of it),
`local` (the complement of `graph` among the first-pass groups).

Adaptive pruning bounds are checked against the inherited settings. Adaptive pruning
(`prune_max` set) cannot be combined with coreference: `Settings` refuses both when it is built,
also through `dataclasses.replace`, so `lince experiment` rejects the base or variant whose
effective settings have both. A base with `coref: true` needs `coref: false` in the adaptive
variant's settings.

`drop_features` items: a column name, a group name, or `-group`. A bare name that is both a column and a group
(`ppr`) means the column (the old behaviour); the `-` prefix always selects the group. Column order is part of
the contract with model cards and the Rust engine and does not depend on how the columns are grouped.

`lince features --out features.json [--card MODEL.cbm]` writes the registry (groups, stages, settings,
artefacts, composites, canonical order, and with `--card` the active groups of that model) for other engines.

## Feature cache (`src/lince/features/cache.py`)

Extraction (candidate generation, BFS, graph features) is the expensive part of an ablation; fitting is not.
So the cache holds, per split, **one superset table** and every variant selects its columns:

* key = `features.cache.FEATURE_VERSION` and its golden digest, `kb.ingest.INGEST_VERSION`, the *contents*
  of the split's corpus file (and the gold map), the Settings that shape the candidates or existing columns
  (`prior_k`, `max_out_degree`, dense/kge encoder cards, the pruning model's hash, ...), tag dropout, stage
  and the KB fingerprint (`kb.fingerprint()`, row counts). Touching a file, renaming a model or refactoring
  the code does not invalidate it. Changing what extraction computes does: `tests/test_feature_golden.py`
  extracts the toy KG with every feature group on and fails until a version with the new digest is appended
  to `FEATURE_DIGESTS` (decisions.md, 2026-12-09, "The feature cache keys on FEATURE_VERSION"). An ingest
  change the toy KG cannot show needs `INGEST_VERSION` bumped by hand.
* optional groups (`team_path`, `type_path`, `gnn_path`, `doc_context`, `graph_extra`) are **not** in the key:
  the entry records which groups it holds and the fingerprint (card hash) of each group's artefact. Asking for
  a group the entry lacks (or whose artefact changed) re-extracts the *union* once; everything else is a slice.
* settings that change the rows themselves (e.g. `coref`, which adds candidates) get their own entry.
* location: `.lince-cache/featcache/<split>_<key>.pkl` (gitignored), the fields of `Table` pickled as a dict, so moving
  the class does not orphan entries; an unreadable entry is logged and re-extracted.

## Experiment YAML

```yaml
name: ablation_d                       # results: experiments/ablation_d/
kb: data/kb/wd5m.duckdb                # or project: build/kg (a project made by `lince build`)
wikidata: true
base:
  card: data/kb/ranker_combo_D_s0.cbm  # inherit Settings from a model card; or settings: {...}, or a project profile
  settings: {}                         # field overrides
  artefacts: {gnn_path: data/kb/gnn/sign1}   # where "+gnn" finds its artefact (default locations in features/registry.py)
variants:
  - -graph                             # drop a group (retrain on the remaining columns)
  - +gnn                               # switch a group on (sets gnn_path; extracts it once if not cached)
  - name: yeti_vs_logloss
    change: -team -types               # several ops, space separated
    settings: {prior_k: 50}            # changes candidates: gets its own extraction
    loss: Logloss
    catboost: {depth: 8}
  - name: anchors
    extra_train: data/corpus/anchors_18000.jsonl.gz   # corpora appended to the train rows of this variant only
seeds: [0, 1]
splits: {train: train, select: testa, report: [testb, kore50, reuters128]}   # also paths to .jsonl / .ttl
catboost: {iterations: 1500, depth: 6, learning_rate: 0.05, loss: YetiRank, od_wait: 100, threads: 8}
tag_dropout: 0.3                       # train and early-stopping tables; scoring uses the tags as given
```

The file is validated at load by the models in `src/lince/experiments/config.py`: an unknown key at any
level (a typo in `catboost`, a variant or a `Settings` field name), a value of the wrong type, or a
`profile` other than `classic`, `fast` or `quality` fails with the file and the dotted key
(`experiments/x.yaml: catboost.dept: unknown key`). `catboost` takes only the six keys above; a key with
no value (`base:`) means its default. Integer keys take only integers; numbers are kept as written
(`learning_rate: 1` stays `1` in `results.json` and in the run's cache name).

`extra_train` (one corpus or a list) appends the rows of those corpora, extracted with the group's
settings and the train tag dropout, to the train table of that variant; select and report tables do
not change, and the base's cached runs keep their names. Document ids must not collide with the
train split's. It cannot be combined with `second_pass`: the loader refuses the pair
(`src/lince/experiments/spec.py`).

`base` is always the first row. A variant that resolves to the same columns and candidates as the base
(for example `-coref` when coref is off) is listed as `= base (no-op)` and not trained.

## Second stage

A variant with `second_pass: true` (all `SECOND_COLUMNS`) or `second_pass: [s1, p1, ...]` (a subset) trains a second
model after the usual first stage. The second model's training rows carry first-stage scores from
`second_folds` (default 5) cross-fitted models, split by document, so they are not overfit to the rows they
describe; selection (`select`) and report rows carry the scores of the first-stage model trained on all of
train, as serving does. Tables then show the second-stage accuracy (the row), the first-stage-only accuracy and the
latency added per document (`second_columns` + second model on the cached rows of testb). A run costs
`second_folds + 2` CatBoost fits per seed.

## Out-of-fold stage 1

The `stage1` group (the prune model's score and gap) is refused for training unless its scores are out-of-fold on
the training rows (`ranking.prune.check_stage1_training`, decisions.md, 2026-12-10). A variant with
`prune_oof: <dir>` gets them from a bundle of fold prune models (`scripts/train_prune_oof.py`: the shipped prune
model's recipe refitted on 4 of 5 document folds of the train split). Its train table is built document by
document from the extraction with the fold model that held the document out (`experiments.prune_oof.oof_table`),
so both the `prune_k` cut and the stage1 columns come from that model. The early-stopping and report tables keep
the shipped prune model, as serving does. Each fold costs one extraction of the train split (cached); the bundle's
`card.json` declares `oof_for` and the prune model it was fitted for, which the guard checks.

## Reading the table

* **select** split (default AIDA testa): early stopping and the place to choose. **report** splits (testb,
  KORE50, Reuters128): scored once after the configuration is fixed and never used to choose; use
  `--select-only` while iterating. The table header says which is which.
* Cells are in-KB accuracy in points (GERBIL D2KB view, as `bench/evaluate.py`), mean ± sample sd over seeds,
  with Δ against the base mean. `OOD pooled` pools KORE50 and Reuters128 by mentions. Seed noise is 0.1-0.3
  points on testb and 1-2 points on KORE50 (141 mentions): do not read differences below that.
* Metadata: git commit and dirty flag (src, bench, experiments), config hash, timestamp, KB fingerprint, cache
  statistics (`extract` > 0 means a feature extraction happened).
* Accuracy is computed from the cached feature tables (argmax of the model score per mention among the
  candidates, mentions without candidates count as wrong); it reproduces `bench/combo_eval.py` on the same model
  (checked on config D seed 0: the same correct/total counts on testa, testb, KORE50 and
  Reuters128).
  Models are not written to disk by the experiment runner; to keep one, use `bench/train_ranker.py`.

## Limits

* The second stage is evaluated from cached feature rows (see "Second stage"); Rust parity for it is not part of the runner.
* With `project:` the prior is whatever the project's KB holds; for a prior built from the training corpus use
  `lince train` (which cross-fits it), not an experiment, or give the experiment a held-out prior.
* The older entry points keep working: `bench/train_ranker.py` and `bench/combo_eval.py` now call the same
  feature store, loaders and CatBoost code.

Rust: the engine reads column order from the model card and skips a registry group none of whose columns the
card lists; `make_engine` passes it the registry's groups, and it refuses one that differs from its own (see
`rust/DESIGN.md`, request flow step 6).
