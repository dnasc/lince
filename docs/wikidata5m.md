# Wikidata5M: building, training and serving the benchmark setup

How to rebuild the Wikidata5M KB and its artefacts, train and evaluate the full ranker (the
setup behind [results.md](results.md), called "config D" in the decisions log) and serve its
model card. This is a research pipeline of scripts, not the `lince build` path of
[own-kg.md](own-kg.md). Status: current, 2026-12-24.

**Memory.** The KB and its index take about 5 GB. On a 16 GB machine run one KB-loading job at a
time. The benches in `bench/` wait for each other so that only one loads the KB at a time; the
scripts in `scripts/` do not, so run them one by one. Several scripts need the `dense` extra (torch:
`uv sync --extra dense`); the LMDB readers need `uv run --with lmdb`.

## Inputs

Nothing here is in git. Paths are relative to the repository root; the scripts default to them.

| input | where | source | read by |
|---|---|---|---|
| Wikidata5M aliases and triples | `data/raw/wd5m/alias/`, `data/raw/wd5m/triples/*.txt` | [Wikidata5M](https://deepgraphlearning.github.io/project/wikidata5m) | `lince ingest --wd5m`, `build_gnn_inputs.py`, `train_gnn.py` |
| Wikidata5M descriptions | `data/raw/wd5m_text/wikidata5m_text.txt.gz` | same | `build_descriptions.py` |
| mention prior | `data/raw/pem/pem.lmdb` | ReFinED's public data | `build_pem.py` |
| ReFinED Wikipedia data: `subclasses.lmdb`, `qcode_to_wiki.lmdb`, `class_to_label.json` | **`.tmp/refined-data/wikipedia_data/`** | ReFinED's public data | `build_types.py` (the label file is read from this path only, optionally), `prepare_typer_data.py`, `prepare_gnn_data.py` |
| Wikipedia link examples (BLINK pretraining parquet) | `data/raw/blink_wiki/*.parquet` | BLINK | `prepare_typer_data.py` |
| static encoder | `data/raw/models/potion-base-8M` | `minishlab/potion-base-8M` on Hugging Face | serving with `--model-dir` |
| AIDA-CoNLL | `data/corpus/aida/{train,validation,test}.parquet` | Hugging Face `cyanic-selkie/aida-conll-yago-wikidata` | training, evaluation |
| KORE50, Reuters-128 | `data/corpus/*.ttl` | `scripts/fetch_corpora.sh` (checks sha256) | evaluation |
| their Wikidata gold map | `data/corpus/gold_wikidata.tsv` | `scripts/map_gold_wikidata.py` ([results.md](results.md#caveats)) | evaluation |

Intermediate training arrays also default to `.tmp/`: `prepare_typer_data.py` writes
`.tmp/typer`, which `train_typer.py` and `prepare_gnn_data.py` read; `prepare_gnn_data.py` writes
`.tmp/gnn/data`, which `train_gnn.py` reads. Each takes `--out`, `--data` or `--typer-data` to
put them elsewhere.

## Build the KB and the artefacts

In this order; each script's docstring holds its full options.

```bash
uv run lince --kb data/kb/wd5m.duckdb --wikidata ingest --wd5m data/raw/wd5m
uv run --with lmdb python -I scripts/build_pem.py                 # data/kb/pem.parquet
uv run lince --kb data/kb/wd5m.duckdb --wikidata pem data/kb/pem.parquet
uv run python scripts/build_descriptions.py                       # data/kb/descriptions.parquet
uv run python scripts/build_dense.py data/kb/wd5m.duckdb data/kb/descriptions.parquet \
    --model minishlab/potion-base-8M --out data/kb/dense/potion-base-8M
uv run python scripts/build_fastrp.py data/kb/wd5m.duckdb --dim 64 --out data/kb/kge/fastrp64
uv run python scripts/build_graph_aux.py data/kb/wd5m.duckdb --out data/kb/graph
uv run python scripts/build_team_flags.py data/kb/wd5m.duckdb data/kb/descriptions.parquet \
    --out data/kb/team
uv run python scripts/build_coarse_types.py data/kb/wd5m.duckdb data/kb/coarse_types.parquet
uv run --with lmdb python scripts/build_types.py data/kb/wd5m.duckdb \
    .tmp/refined-data/wikipedia_data/subclasses.lmdb --out data/kb/types
```

The coarse types (PER, LOC, ORG, MISC) are loaded into the KB from Python; there is no CLI
command for it:

```python
from lince.kb.adapters import WIKIDATA
from lince.kb.store import KnowledgeBase

KnowledgeBase("data/kb/wd5m.duckdb", WIKIDATA).load_coarse_types("data/kb/coarse_types.parquet")
```

The mention typer and the graph neural network train on Wikipedia link examples (torch):

```bash
uv run --with lmdb python scripts/prepare_typer_data.py data/raw/blink_wiki/*.parquet \
    --kb data/kb/wd5m.duckdb --wiki-lmdb .tmp/refined-data/wikipedia_data/qcode_to_wiki.lmdb \
    --types data/kb/types --out .tmp/typer
uv run python scripts/train_typer.py .tmp/typer --types data/kb/types --out data/kb/types/typer
uv run python scripts/build_gnn_inputs.py data/kb/wd5m.duckdb --out data/kb/gnn/sign1
uv run --with lmdb python scripts/prepare_gnn_data.py --out .tmp/gnn/data \
    --wiki-lmdb .tmp/refined-data/wikipedia_data/qcode_to_wiki.lmdb
uv run python scripts/train_gnn.py --inputs data/kb/gnn/sign1 --data .tmp/gnn/data --name sign1 --epochs 4
```

The artefact directories (dense, FastRP, graph, team, types, GNN) carry a `card.json` with their
parameters and the KB fingerprint they were built on.

## Train and evaluate

The trained models are model cards: a CatBoost file plus a `.json` sidecar that pins the feature
list, every setting and the artefact paths. The cards behind the numbers here (not distributed: `data/` is not in git) are
`data/kb/prune_potion.cbm`
(the first stage, which keeps 10 candidates per mention), `data/kb/ranker_combo_D_s0.cbm` and
`_s1` (the ranker, seeds 0 and 1) and `data/kb/coref_pair.cbm` (the pairwise coreference model).
The `ranker_combo_D` cards use the AGDISTIS name-expansion rule (testb 90.11). The coreference
variant (testb 90.55) was measured with `lince experiment`, which keeps no model; its settings are
in `experiments/coref_ship.yaml`.

- `bench/train_ranker.py` trains a prune model (`--stage cheap`) or a ranker on AIDA train,
  early-stopped on testa, and writes a card; `--help` lists the artefact flags (`--dense`,
  `--kge`, `--gnn`, `--types`, `--team`, `--graph-extra pr,ppr`, `--prune-model`, `--seeds`).
- `scripts/train_coref_pairs.py` fits the pairwise coreference model and `scripts/refit_prune.py`
  refits the prune model for other candidate settings.
- `lince experiment experiments/coref_ship.yaml` retrains the ranker from the card's settings
  with seeds 0 and 1 and reports testa, testb, KORE50 and Reuters-128: this is the run behind
  the table in [results.md](results.md#accuracy). It writes a table, not models
  ([experiments.md](experiments.md)).
- `uv run python bench/combo_eval.py acc --models D:data/kb/ranker_combo_D_s0.cbm` evaluates a
  saved card end to end on AIDA testa and testb, KORE50 and Reuters-128.

Follow the protocol in [results.md](results.md#protocol): choose on testa, report testb once.

## Serve the model card

Serve the trained ranker's card with the KB it was trained on. Every annotation route
(single-document, NIF and batch) runs on the Rust engine with the card's settings:

```bash
LINCE_BATCH_ENGINE=rust uv run lince --kb data/kb/wd5m.duckdb --wikidata serve \
  --model-card data/kb/ranker_combo_D_s0.cbm.json \
  --model-dir data/raw/models/potion-base-8M
```

Relative artefact paths in the card resolve against the nearest of the card's directory and its
parents that holds all of them (training runs from the repository root, so a card in `data/kb/`
names `data/kb/...`), never against the working directory. For a card copied away from its
artefacts, `--card-root DIR` (`LINCE_CARD_ROOT`) names that directory. `lince serve` prints the
directory it chose. In Docker ([serving.md](serving.md#docker)), mount the same tree:

```bash
docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD/data:/lince/data:ro" \
  -e LINCE_KB=/lince/data/kb/wd5m.duckdb -e LINCE_WIKIDATA=1 \
  -e LINCE_MODEL_CARD=/lince/data/kb/ranker_combo_D_s0.cbm.json \
  -e LINCE_MODEL_DIR=/lince/data/raw/models/potion-base-8M -e LINCE_BATCH_ENGINE=rust \
  lince:dev --mmap
```

**KB fingerprint.** The server compares the KB with the card's `kb.fingerprint` (version and row
counts). It refuses a card without one, a KB whose version is lower than the card's, and one with
the same version but other counts (a re-ingest restarts at version 0). A higher version means
deltas since training: it serves with a warning. `--allow-kb-mismatch`
(`LINCE_ALLOW_KB_MISMATCH=1` in Docker) serves the refused cases with a warning.

Serving a card this way is read-only. The card must sit next to its ranker file, every setting
in it must be known to this version of lince, and every artefact it names must be readable where
the server runs. On a read-only mount each process exports the CatBoost JSON once per model file
version into a private temporary directory. `--model-dir` with `--kb` needs `--model-card`.
Decision:
[decisions.md, 2026-12-14](decisions.md#2026-12-14-a-standalone-ranker-card-is-served-only-on-its-own-kb-with-its-settings-and-paths-as-written).
