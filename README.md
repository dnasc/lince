# Lince

Fast entity linking over your own knowledge graph.

Give Lince a knowledge graph (N-Triples, Turtle or SQL) and documents whose mentions are already
marked; it returns the entity each mention refers to. The graph lives in DuckDB and can change
while you serve: a delta becomes a new KB version without a rebuild. Ranking is a two-stage GBDT
over prior, string, graph, type and GNN features, and a GIL-free Rust engine runs inference.

Lince **disambiguates**; it does not find mentions. Put a NER model, a dictionary spotter or
editors in front and send their spans as JSON offsets, NIF or JSONL. It is not tied to Wikidata,
Wikipedia or English: Wikidata5M and AIDA-CoNLL are its benchmarks, not its scope.

## Results

| what | value | source |
|---|---|---|
| AIDA-CoNLL testb, in-KB accuracy, config D (2 seeds) | 90.11 ± 0.35 (out of domain pooled 75.86) | [decisions.md, 2026-12-17](docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one) |
| latency of config D per AIDA document, Python, in-process | p50 9.3 ms, p90 23.6 ms | config D benchmark (private research archive) |
| delta on full Wikidata5M (21k edge changes, 1k new entities) | applied in 1.6 s | `bench/dynamic.py` (2026-12-08 spike, private research archive) |

AIDA numbers use ReFinED's `pem` prior, whose "AIDA means" source could not be checked for the CoNLL annotations, so a leak of testa/testb gold into the prior is neither shown nor ruled out ([decisions.md, 2026-12-15](docs/decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)). Its effect is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of config D's testb over an AIDA-free Wikipedia prior ([decisions.md, 2026-12-17](docs/decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).

KORE50 and Reuters-128 golds are DBpedia URIs, mapped to Wikidata through
`data/corpus/gold_wikidata.tsv`, which is not in git. `uv run python scripts/map_gold_wikidata.py
data/corpus/kore50.ttl data/corpus/reuters128.ttl` rebuilds it through the enwiki API, whose
redirects change over time, so a rebuild can move those numbers. The copy behind the published
numbers has sha256 `1bfc7a70540f55e081b7df05452574ded51c95cabec1d0f4368d28d38a065515`
(415 of 420 URIs mapped; [decisions.md, 2026-12-23](docs/decisions.md#2026-12-23-apache-20-for-the-project-gold_wikidatatsv-untracked)).

The evidence behind each decision is in `docs/decisions.md`; the raw result files and spikes
are kept in a private research archive.

## Quick start

Needs Python 3.12+, [uv](https://docs.astral.sh/uv/) and a Rust toolchain (`uv sync` builds the
Rust extension `lince_core`).

```bash
uv sync --extra api              # once per clone: lince, its Rust engine and the HTTP server
make -C examples/toy_kg all      # build, prior, train, evaluate and serve a toy KG (~10 s)
```

No activated venv is needed: the toy Makefile runs `uv run lince`. `--extra dense` adds
sentence-transformers and torch for transformer encoders and the `quality` cross-encoder; the
default encoder (model2vec) needs neither. Contributors run `make sync hooks` instead, which
installs every extra (`uv sync --all-extras`) and the git hooks that `make check` requires.

On your own graph:

```bash
uv run lince build config.yaml                   # KB, descriptions, dense vectors, types, FastRP, manifest.json
uv run lince prior build/kg train.jsonl          # p(e|m) from aliases + an annotated corpus
uv run lince train build/kg train.jsonl --dev dev.jsonl
uv run lince evaluate build/kg test.jsonl --profiles classic,fast
uv run lince --project build/kg annotate docs.parquet out/   # bulk, partitioned Parquet out
uv run lince serve --project build/kg --profile fast         # POST /disambiguate, /disambiguate/batch, /disambiguate/nif
uv run lince --kb kb.duckdb delta --add added.nt --remove removed.nt   # a new KB version
```

[docs/own-kg.md](docs/own-kg.md) walks through these steps: the config reference, the HTTP API
(one document or a batch), deltas over HTTP and what changes without Wikipedia anchors. Ablations
with `lince experiment`: [docs/experiments.md](docs/experiments.md).

## Profiles

| profile | what it is | needs |
|---|---|---|
| `classic` | AGDISTIS: exact labels, fuzzy aliases, BFS + HITS; no training | `build` |
| `fast` | trained two-stage ranker, with the feature set the Rust engine reproduces | `build`, a prior, `train` |
| `quality` | `fast` + a cross-encoder on low-confidence mentions | as `fast`, plus a cross-encoder |

### `classic` on the DBpedia dump

`lince ingest --dbpedia DIR` builds the DBpedia KB from six files of a release (2016-10
`core-i18n/en`): `labels`, `redirects`, `disambiguations`, `instance_types`,
`instance_types_transitive` and `mappingbased_objects`, each `<name>_en.nt.gz` (or `.nt`, `.ttl`,
`.ttl.gz`; recompress `.bz2` to gzip). It derives an `altLabel` for each redirect and
disambiguation target from the page's label, and keeps deriving them in later deltas; the
transitive types carry the whitelisted superclasses (`dbo:Organisation`). Without them KORE50 HITS
falls from 0.264 to 0.090 (no transitive types) and 0.014 (neither):
[decisions.md, 2026-12-14](docs/decisions.md#2026-12-14-the-dbpedia-profile-needs-derived-altlabels-and-transitive-types).

On a 16 GB machine, cap DuckDB and use the Rust N-Triples reader:

```bash
uv run lince --kb data/kb/dbpedia.duckdb ingest --dbpedia data/raw/dbpedia_2016-10/gz \
  --nt-parser rust --memory-limit 5GB --threads 10
```

| parser | threads | 5 GB cap | source |
|---|---|---|---|
| `rust` | 10 | fits: 200 s, 4,056 MB peak RSS, KORE50 HITS 0.264 | [decisions.md, 2026-12-15](docs/decisions.md#2026-12-15-dbpedias-derived-altlabels-are-a-kb-config-flag-applied-at-ingest-and-in-deltas) |
| `duckdb` (default) | 10 | `OutOfMemoryException` | [decisions.md, 2026-12-14](docs/decisions.md#2026-12-14-n-triples-ingest-can-stage-through-the-rust-reader-duckdbs-parse_nt-stays-the-default) |
| `duckdb` | 4 | fits: 328 s, 4,174 MB peak RSS | ingest benchmark (private research archive) |

Keep anything else on the machine under 4 GB while it runs. The KB takes 4.4 GB, its index 2.0 GB.

## How it works

```
graph (N-Triples · Turtle · SQL) ─ lince build ─▶ DuckDB: source of truth, versioned deltas
                                                     │ derived snapshots, cached on disk
                                                     ▼
                              MemIndex · CSR graph · vectors · types · GNN embeddings
                                                     │
text + mention offsets ──────▶ candidates ─▶ prune ─▶ features ─▶ rank ─▶ entity per mention
                     labels, fuzzy, prior, dense  (GBDT)  prior, string,  (GBDT)
                                                          graph, types, GNN
```

Diagrams, the versioned graph and the `classic` profile's behaviour:
[docs/architecture.md](docs/architecture.md). Rust engine design: [rust/DESIGN.md](rust/DESIGN.md).

## Serving

The HTTP API has no authentication: publish the port on localhost, as below; `-p 8080:8080`
would publish it on every interface of the host.

### Docker

`make docker` builds `lince:dev`: Rust and maturin in a builder stage, then a python:3.12-slim
runtime with the two wheels and the `api` extra, no compiler, running as uid 10001. Mount the
project directory; it is never copied into the image:

```bash
docker run -p 127.0.0.1:8080:8080 -v "$PWD/build/kg:/project:ro" -e LINCE_WORKERS=4 lince:dev
```

| variable | default | what |
|---|---|---|
| `LINCE_PROJECT` | `/project` | project directory, readable by uid 10001 |
| `LINCE_PROFILE` | `fast` | `classic`, `fast` or `quality` |
| `LINCE_HOST`, `LINCE_PORT` | `0.0.0.0`, `8080` | bind address inside the container |
| `LINCE_WORKERS` | `1` | server processes |
| `LINCE_BATCH_MAX_DOCS`, `LINCE_BATCH_MAX_CHARS` | see [docs/own-kg.md](docs/own-kg.md) | bounds of the annotation routes: documents per batch, characters per request |
| `LINCE_NIF_MAX_BYTES` | 2 MiB | body bytes of a `/disambiguate/nif` request, checked before parsing |

Arguments after the image name are appended to `lince serve`; `--writable` needs a read-write
mount. The image leaves out the `dense` extra (torch): the `quality` profile's cross-encoder and
sentence-transformers encoders need it, while `hash:` and `minishlab/` (model2vec) encoders do
not. A model2vec encoder is fetched from the Hugging Face hub on first use unless a cache is
mounted (`HF_HOME`). `make docker-smoke` checks the image against a local server on the toy KG.

### GERBIL

`POST /disambiguate/nif` takes and returns NIF Turtle, GERBIL's NIF web-service contract
(D2KB): register `http://127.0.0.1:8080/disambiguate/nif` as a NIF-based annotator. Bodies over
`LINCE_NIF_MAX_BYTES` (2 MiB) answer `413` before parsing. Offsets, NIL URIs and the other limits:
[docs/own-kg.md](docs/own-kg.md).

### Config D on Wikidata5M

Serve the trained ranker's model card with the KB it was trained on. Every annotation route
(single-document, NIF and batch) runs on the Rust engine with the card's settings:

```bash
LINCE_BATCH_ENGINE=rust lince --kb data/kb/wd5m.duckdb --wikidata serve \
  --model-card data/kb/ranker_combo_D_s0.cbm.json \
  --model-dir data/raw/models/potion-base-8M
```

Relative artefact paths in the card resolve against the nearest of the card's directory and its
parents that holds all of them (training runs from the repository root, so a card in `data/kb/`
names `data/kb/...`), never against the working directory. For a card copied away from its
artefacts, `--card-root DIR` (`LINCE_CARD_ROOT`) names that directory. `lince serve` prints the
directory it chose. In Docker, mount the same
asset tree:

```bash
docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD/data:/lince/data:ro" \
  -e LINCE_KB=/lince/data/kb/wd5m.duckdb -e LINCE_WIKIDATA=1 \
  -e LINCE_MODEL_CARD=/lince/data/kb/ranker_combo_D_s0.cbm.json \
  -e LINCE_MODEL_DIR=/lince/data/raw/models/potion-base-8M -e LINCE_BATCH_ENGINE=rust \
  lince:dev --mmap
```

The server compares the KB with the card's `kb.fingerprint`. It refuses a card without one, a KB
whose version is lower than the card's, and one with the same version but other counts (a
re-ingest restarts at version 0). A higher version means deltas since training: it serves with a
warning. `--allow-kb-mismatch` (`LINCE_ALLOW_KB_MISMATCH=1` in Docker) serves the refused cases
with a warning.

Standalone model-card serving is read-only. The card must sit next to its ranker file, every
setting in it must be known to this version of lince, and every artefact it names must be readable
where the server runs. On a read-only mount each process exports the CatBoost JSON once per model
file version into a private temporary directory. `--model-dir` with `--kb` needs `--model-card`.

## Repository map

| what | where |
|---|---|
| package, CLI, HTTP API | `src/lince/` |
| Rust inference engine | `rust/lince_core/` |
| tests (parity with Rust needs the KB) | `tests/` |
| toy example | `examples/toy_kg/` |
| decisions, with evidence | `docs/decisions.md` |
| how docs are written and where | `docs/writing.md` |
| `lince experiment` configs (outputs are not tracked) | `experiments/*.yaml` |

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md): how work starts, the gate, and what guards `main`.

## Citing lince

GitHub's "Cite this repository" button reads [CITATION.cff](CITATION.cff).

## License and origin

Apache-2.0 ([LICENSE](LICENSE)); redistributions carry [NOTICE](NOTICE). Lince started as a
rebuild of [AGDISTIS](https://github.com/dice-group/AGDISTIS) (graph-based named entity
disambiguation, Usbeck et al., ISWC 2014) and keeps its approach as the `classic` profile. No
AGDISTIS code is known to remain: the `classic` profile's candidate rules (#283) and graph stage
(#284) were reimplemented in clean rooms from behaviour specifications and the papers. The
residual structural similarities, reviewed and accepted, are recorded in `docs/decisions.md`
(2026-12-22): four short text functions, and `bfs_subgraph`'s closeness to lince's own earlier
Python function (not to the Java code). The Lancaster stemmer's rule table comes from NLTK
(Apache-2.0), credited in NOTICE.
