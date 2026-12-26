# Lince

Fast entity linking over your own knowledge graph.

You give Lince a knowledge graph (N-Triples, Turtle or SQL) and texts whose mentions are already
marked; it returns the entity each mention refers to. Lince **disambiguates**; it does not find
mentions. Put a NER model, a dictionary or your editors in front and send their character offsets.
It is not tied to Wikidata, Wikipedia or English: Wikidata5M and AIDA-CoNLL are its benchmarks,
not its scope.

- The graph lives in DuckDB and can change while you serve, without a rebuild.
- A gradient-boosted ranker scores candidates on prior, string, graph, type and embedding
  features; a Rust engine runs it outside Python's global lock.
- The `classic` profile needs no training data: it follows the graph method of AGDISTIS.

## Install

Needs Python 3.12+, [uv](https://docs.astral.sh/uv/) and a Rust toolchain ([rustup](https://rustup.rs)).

```bash
git clone https://github.com/dnasc/lince && cd lince
uv sync --extra api        # lince, its Rust engine and the HTTP server
```

## Quick start

`make -C examples/toy_kg all` builds, trains, evaluates and serves a small synthetic graph of
Brazilian football in about 10 seconds. Then run this from the repo root with `uv run python`:

```python
from lince.core.document import Document
from lince.project.project import Project

proj = Project.open("examples/toy_kg/build/toy")
dis = proj.disambiguator(proj.kb(), "fast")
text = "O Fortaleza venceu o Corinthians e o técnico elogiou o time."
doc = Document.from_offsets(text, [(2, 11), (21, 32)])
results, _ = dis.run(doc)
for r in results:
    print(r.mention.surface, "->", r.uri)
```

```
Fortaleza -> http://example.org/kg/resource/clube_fortaleza_esporte_clube
Corinthians -> http://example.org/kg/resource/clube_sport_club_corinthians_paulista
```

Your own graph (config, corpus, training, HTTP API, deltas): [docs/own-kg.md](docs/own-kg.md).

## Results

| what | value |
|---|---|
| AIDA-CoNLL testb, in-KB accuracy, full Wikidata5M setup, 2 seeds (cards `ranker_combo_D_coref_s*`) | 90.55 ± 0.27 |
| batch annotation of AIDA testb, Rust engine, 10 threads, on the 90.11 (name-expansion) card | 600 to 760 documents/s |
| delta on full Wikidata5M (21,000 edge changes, 1,000 new entities) | applied in 1.8 s |

Protocol, sources, the commands behind each number and the caveats (the AIDA numbers use
ReFinED's mention prior; out-of-domain accuracy is much lower) are in
[docs/results.md](docs/results.md).

## Profiles

| profile | what it is | needs |
|---|---|---|
| `classic` | AGDISTIS's method: exact labels, fuzzy aliases, graph search + HITS; no training | a built graph |
| `fast` | trained two-stage ranker, runs on the Rust engine | a built graph, a prior, training |
| `quality` | `fast` plus a cross-encoder on low-confidence mentions | as `fast`, plus a cross-encoder and `uv sync --extra dense` |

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

## Documentation

- [docs/own-kg.md](docs/own-kg.md): your own graph, from config to a running service.
- [docs/serving.md](docs/serving.md): `lince serve`, Docker and GERBIL. The HTTP API has no
  authentication: keep it on localhost or behind your own proxy.
- [docs/wikidata5m.md](docs/wikidata5m.md) and [docs/dbpedia.md](docs/dbpedia.md): the benchmark
  graphs.
- [docs/results.md](docs/results.md), [docs/experiments.md](docs/experiments.md): numbers, ablations.
- [docs/architecture.md](docs/architecture.md), [rust/DESIGN.md](rust/DESIGN.md): how it is built.

## Contributing, citing, license

[CONTRIBUTING.md](CONTRIBUTING.md) explains how work starts and what `make check` runs. GitHub's
"Cite this repository" button reads [CITATION.cff](CITATION.cff).

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Lince started as a rebuild of
[AGDISTIS](https://github.com/dice-group/AGDISTIS); no AGDISTIS code is known to remain
([docs/architecture.md](docs/architecture.md#5-behaviour-of-the-classic-profile)).
