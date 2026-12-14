# Lince

Fast entity linking over your own knowledge graph: a DuckDB build, a GIL-free Rust inference
engine, and a two-stage GBDT ranker with graph, type and GNN features, over a knowledge base
that can change over time.

Lince **disambiguates** mentions that are already marked (`<entity>…</entity>`, NIF or JSONL
spans). It does not find them: put a NER model, a dictionary spotter or editorial tags in front.
It is not tied to Wikidata, Wikipedia or English; Wikidata5M and AIDA-CoNLL are its benchmarks.

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and cargo (`uv sync` builds the Rust extension
`lince_core`).

```bash
make sync hooks                                  # once per clone
make -C examples/toy_kg all                      # build, prior, train, evaluate, serve on a toy KG (~10 s)

uv run lince build config.yaml                   # KB, descriptions, dense vectors, types, FastRP, manifest.json
uv run lince prior build/kg train.jsonl          # p(e|m) from aliases + an annotated corpus
uv run lince train build/kg train.jsonl --dev dev.jsonl
uv run lince evaluate build/kg test.jsonl --profiles classic,fast
uv run lince --project build/kg annotate docs.parquet out/   # bulk, partitioned Parquet out
uv run lince serve --project build/kg --profile fast         # POST /disambiguate, /disambiguate/batch
uv run lince --kb kb.duckdb delta --add added.nt --remove removed.nt   # a new KB version
```

Step by step, config reference, the HTTP API (one document or a batch), deltas over HTTP and what
changes without Wikipedia anchors:
[docs/own-kg.md](docs/own-kg.md). Ablations with `lince experiment`:
[docs/experiments.md](docs/experiments.md).

### Docker

`make docker` builds `lince:dev` (Rust and maturin in a builder stage; the runtime is
python:3.12-slim with the two wheels, the `api` extra and no compiler, running as a non-root
user). The project directory is mounted, never copied into the image:

```bash
docker run -p 127.0.0.1:8080:8080 -v "$PWD/build/kg:/project:ro" -e LINCE_WORKERS=4 lince:dev
```

The API has no authentication: `-p 8080:8080` would publish it on every interface of the host.

`LINCE_PROJECT` (`/project`), `LINCE_PROFILE` (`fast`), `LINCE_HOST` (`0.0.0.0`), `LINCE_PORT`
(`8080`) and `LINCE_WORKERS` (`1`) configure it; arguments after the image name are appended to
`lince serve` (`--writable` needs a read-write mount); `LINCE_BATCH_MAX_DOCS` and
`LINCE_BATCH_MAX_CHARS` bound `POST /disambiguate/batch` ([docs/own-kg.md](docs/own-kg.md)). The project must be readable by uid
10001. The `dense` extra (torch) is not installed: the `quality` profile's cross-encoder and
sentence-transformers encoders need it, `hash:` and `minishlab/` (model2vec) encoders do not; a
model2vec encoder is fetched from the Hugging Face hub on first use unless a cache is mounted
(`HF_HOME`). `make docker-smoke` checks the image against a local server on the toy KG.

### Serve config D on Wikidata5M

Use the trained ranker's sidecar with the KB it was trained on. Run from the directory that
resolves the card's relative artefact paths. The same settings apply to the single-document
endpoint and to Rust batch inference:

```bash
LINCE_BATCH_ENGINE=rust lince --kb data/kb/wd5m.duckdb --wikidata serve \
  --model-card data/kb/ranker_combo_D_s0.cbm.json \
  --model-dir data/raw/models/potion-base-8M
```

For Docker, mount the same asset tree and use the matching working directory:

```bash
docker run --rm -p 127.0.0.1:8080:8080 -w /lince -v "$PWD/data:/lince/data:ro" \
  -e LINCE_KB=data/kb/wd5m.duckdb -e LINCE_WIKIDATA=1 \
  -e LINCE_MODEL_CARD=data/kb/ranker_combo_D_s0.cbm.json \
  -e LINCE_MODEL_DIR=data/raw/models/potion-base-8M -e LINCE_BATCH_ENGINE=rust \
  lince:dev --mmap
```

Standalone model-card serving is read-only. The sidecar must sit next to its ranker
file, and all artefacts named in it must be readable in the serving environment.

## How it works

```
graph (N-Triples · Turtle · SQL) ─ lince build ─▶ DuckDB: source of truth, versioned deltas
                                                     │ derived snapshots, cached on disk
                                                     ▼
                              MemIndex · CSR graph · vectors · types · GNN embeddings
                                                     │
document with marked mentions ─▶ candidates ─▶ prune ─▶ features ─▶ rank ─▶ entity per mention
                     labels, fuzzy, prior, dense  (GBDT)  prior, string,  (GBDT)
                                                          graph, types, GNN
```

| profile | what it is | needs |
|---|---|---|
| `classic` | AGDISTIS: exact labels, fuzzy aliases, BFS + HITS; no training | `build` |
| `fast` | trained two-stage ranker, with the feature set the Rust engine reproduces | `build`, a prior, `train` |
| `quality` | `fast` + a cross-encoder on low-confidence mentions | as `fast`, plus a cross-encoder |

Diagrams, the versioned graph and fidelity to the Java AGDISTIS code:
[docs/architecture.md](docs/architecture.md). Rust engine design: [rust/DESIGN.md](rust/DESIGN.md).

## Gate and process

`make check` (ruff, cargo fmt + clippy, basedpyright, vulture, pytest with a coverage ratchet)
is green before every PR. Working agreement, invariants and process: [AGENTS.md](AGENTS.md).
Why things are the way they are: [docs/decisions.md](docs/decisions.md). Open work: GitHub
issues.

### What guards `main`

No server-side guard: rulesets and branch protection need GitHub Pro for a private repo, and
GitHub Actions is unavailable. The `pre-push` hook refuses pushes to `main`, the `commit-msg`
hook enforces the commit policy (`scripts/process_policy.py`), and a PR is merged only after
`ci-local` runs `make check` on its head commit (decision 2026-12-09).

The project settings load Dev Kit's `github-flow` plugin from a reviewed commit. The merge hook
requires an independent review of the exact PR head, a passing gate, a published State comment
and a squash command pinned to that head: `--match-head-commit <sha>` and a `--body-file` that
contains ``Gate: `ci_local.py run <N>` passed on <sha>.`` (``gh pr checks <N>`` once Actions
runs). AGENTS.md lists every check, and
decision 2026-12-14 records what the guard does not cover.

- Codex loads the plugin in a trusted project. Start a new Lince session, open `/hooks` and
  review and trust the `github-flow@lince-dev-kit` PreToolUse hook.
- Claude Code registers the marketplace after project trust. Accept the plugin installation
  prompt or run `claude plugin install github-flow@lince-dev-kit --scope project`. Reload
  plugins and check `/hooks` for the `github-flow@lince-dev-kit` hook.

Both clients need Git read access to `dnasc/dev-kit`. Update the commit in
`.agents/plugins/marketplace.json`, `.claude/settings.json` and the planner fetch in AGENTS.md
together when upgrading, so `github-flow` and the planner share one Dev Kit commit. In Claude
Code, reopen the project to refresh the marketplace, then run
`claude plugin update github-flow@lince-dev-kit --scope project` and reload plugins.

## Where things live

| what | where |
|---|---|
| package, CLI, HTTP API | `src/lince/` |
| Rust inference engine | `rust/lince_core/` |
| tests (parity with Rust needs the KB) | `tests/` |
| decisions | `docs/decisions.md` |
| how docs are written and where | `docs/writing.md` |
| spikes (one question each) | `docs/spikes/` |
| reviews | `docs/reviews/` |
| benchmark results, indexed | `bench/results/` ([INDEX.md](bench/results/INDEX.md)) |
| `lince experiment` runs | `experiments/<name>/` |
| research notes | `research/` |
| toy example | `examples/toy_kg/` |

## Headline numbers

| what | value | source |
|---|---|---|
| AIDA-CoNLL testb, in-KB accuracy, config D (2 seeds) | 90.11 ± 0.35 (out of domain pooled 75.86) | [experiments/ablation_d/results.md](experiments/ablation_d/results.md) |
| latency of config D per AIDA document, Python, in-process | p50 9.3 ms, p90 23.6 ms | [bench/results/combo/summary.md](bench/results/combo/summary.md) |
| delta on full Wikidata5M (21k edge changes, 1k new entities) | applied in 1.6 s | [docs/spikes/2026-12-08-dynamic-kb.md](docs/spikes/2026-12-08-dynamic-kb.md) |

## License and origin

AGPL-3.0, as AGDISTIS. Lince started as a rebuild of
[AGDISTIS](https://github.com/dice-group/AGDISTIS) (graph-based named entity disambiguation)
and keeps its algorithm as the `classic` profile and its form API as `POST /AGDISTIS`.
