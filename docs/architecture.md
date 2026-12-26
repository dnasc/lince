# Architecture

Three views (the big picture, the per-document inference pipeline, the offline build and
training), then the storage and versioned graph, and the `classic` profile's behaviour.

Legend: grey = inputs, blue = storage and artefacts, green = models, orange = Rust engine, purple = serving.

## 1. Big picture

```mermaid
flowchart LR
  classDef input fill:#f1f3f5,stroke:#868e96,color:#212529
  classDef store fill:#e7f1ff,stroke:#3b82f6,color:#0b2a5b
  classDef model fill:#e6f7ec,stroke:#2f9e44,color:#0b3d1a
  classDef engine fill:#fff1e0,stroke:#f08c00,color:#4a2c00
  classDef serve fill:#f3e8ff,stroke:#9c36b5,color:#3b0a4a

  KG["Knowledge graph<br/>N-Triples · Turtle · SQL"]:::input
  DELTA["Deltas<br/>add / remove triples"]:::input
  CORPUS["Annotated corpus<br/>JSONL · AIDA · NIF"]:::input
  WIKI["Wikipedia anchors<br/>and links"]:::input

  BUILD["lince build<br/>Python + DuckDB"]:::store
  ART[("Artefacts<br/>index · graph · vectors<br/>types · GNN embeddings")]:::store
  TRAIN["lince prior / train"]:::model
  MODELS[("GBDT models<br/>+ model cards")]:::model

  ENGINE["Inference engine<br/>Rust, GIL-free<br/>(Python = parity oracle)"]:::engine
  SERVE["FastAPI · CLI · batch<br/>profiles: classic · fast · quality"]:::serve

  KG --> BUILD
  DELTA --> BUILD
  BUILD --> ART
  CORPUS --> TRAIN
  WIKI --> TRAIN
  TRAIN --> MODELS
  ART --> ENGINE
  MODELS --> ENGINE
  ENGINE --> SERVE
```

## 2. Per-document inference

One call per document; the whole pipeline runs inside a single GIL release.

```mermaid
flowchart LR
  classDef input fill:#f1f3f5,stroke:#868e96,color:#212529
  classDef stage fill:#fff1e0,stroke:#f08c00,color:#4a2c00
  classDef art fill:#e7f1ff,stroke:#3b82f6,color:#0b2a5b
  classDef model fill:#e6f7ec,stroke:#2f9e44,color:#0b3d1a
  classDef opt fill:#ffffff,stroke:#adb5bd,color:#495057,stroke-dasharray: 4 3

  DOC["<b>Document</b><br/>text + mentions (span, NER tag)"]:::input
  ENC["<b>0 · Encode</b><br/>model2vec context windows (prefix sums)<br/>+ whole-document vector"]:::stage
  CAND["<b>1 · Candidates</b><br/>exact label → fuzzy (token AND + trigram)<br/>+ prior top-k p(e|m) + name-constrained dense pool"]:::stage
  PRUNE["<b>2 · Prune</b><br/>cheap features → stage-1 GBDT<br/>keep top-10 per mention"]:::stage
  FEAT["<b>3 · Features</b><br/>prior · string · in-degree<br/>graph: coherence · FastRP · PageRank · PPR<br/>types · team · dense sim · GNN sim / coherence"]:::stage
  RANK["<b>4 · Rank</b><br/>YetiRank GBDT → argmax per mention"]:::stage
  OUT["<b>Output</b><br/>entity URI + score per mention"]:::input
  CE["cross-encoder on low-confidence mentions<br/>(quality profile)"]:::opt

  IDX[("MemIndex<br/>+ label cache")]:::art
  VEC[("vectors · CSR · types<br/>GNN z")]:::art
  GB[("GBDT models<br/>+ model cards")]:::model

  DOC --> ENC --> CAND --> PRUNE --> FEAT --> RANK --> OUT
  RANK -.->|low confidence| CE -.-> OUT
  IDX --> CAND
  VEC --> CAND
  VEC --> FEAT
  GB --> PRUNE
  GB --> RANK
```

## 3. Offline build and training

Blue boxes are the artefacts (mmap, fingerprinted, listed in `manifest.json`).

```mermaid
flowchart LR
  classDef input fill:#f1f3f5,stroke:#868e96,color:#212529
  classDef store fill:#e7f1ff,stroke:#3b82f6,color:#0b2a5b
  classDef model fill:#e6f7ec,stroke:#2f9e44,color:#0b3d1a

  KG["Knowledge graph<br/>+ config.yaml"]:::input
  DELTA["Deltas"]:::input
  DDB[("DuckDB — source of truth<br/>labels · edges · types · pem · versions")]:::store
  KG --> DDB
  DELTA -->|versioned| DDB

    IDX["MemIndex<br/>postings · prior · flags"]:::store
    CSR["Graph CSR<br/>+ reverse · PageRank"]:::store
    DENSE["Description vectors<br/>potion f16"]:::store
    TYPES["Fine types<br/>P31 + P279"]:::store
    FRP["FastRP 64-d"]:::store
    GNN["Relational-SIGN GNN<br/>z 128-d + context tower"]:::model

  DDB --> IDX
  DDB --> CSR
  DDB --> DENSE
  DDB --> TYPES
  CSR --> FRP
  FRP --> GNN
  DENSE --> GNN
  TYPES --> GNN

  WIKI["Wikipedia anchors / links<br/>(GNN multitask · prior)"]:::input
  CORPUS["Annotated corpus JSONL"]:::input
  WIKI --> GNN

  TRAIN["prior + train<br/>train split · choose on dev · test once"]:::model
  CORPUS --> TRAIN
  WIKI --> TRAIN
  TRAIN -->|prior| IDX
  TRAIN --> M[("stage-1 prune + stage-2 ranker<br/>CatBoost → JSON · model cards")]:::model
```

## 4. Storage and the versioned graph

The `classic` read path, and the storage under every profile:

```
N-Triples / Wikidata5M / any (s,p,o) source
        │  adapters (SQL)            ← seam for a faster external parser (e.g. Rust → Parquet)
        ▼
DuckDB  entities · labels(key) · label_tokens · token_df · redirects · disamb · types · edges · versions
        │  source of truth, ETL, transactional deltas, version log
        ├──────────────────────────────┐
        ▼                              ▼
GraphVersion (CSR)                MemIndex (numpy + Arrow)
 base − tombstones + additions     key-hash → labels, token postings (CSR), facts arrays, URIs
 cached in <db>.csr/               base + overlay; cached in <db>.index/
        └──────────────┬───────────────┘
                       ▼
Disambiguator: candidates → BFS (CSR row slices) → HITS / PageRank / coherence → argmax
```

DuckDB is not on the request path: serving reads two immutable, derived snapshots (both rebuilt
on `compact()`), and deltas are applied as small overlays on top of them. The SQL lookups remain
as the reference implementation; tests require identical answers from both.

`A_eff = A_base − A_del + A_add`, with `A_del ⊆ A_base` and `A_add ∩ A_base = ∅` enforced on
write, so the effective matrix stays binary and the identity holds term by term. Entity ids are
append-only. Readers pin a `GraphVersion` for the whole document; writers publish a new one.
Global PageRank runs on `base − del + add` mat-vecs and can warm-start from the previous
version's vector. `token_df` is approximate after deltas; it only chooses which posting list to
read. The index is built once per KB fingerprint; deltas do not rebuild it.

| AGDISTIS (Java) | Lince |
|---|---|
| One Lucene index for everything; every BFS step, redirect and type check is an index query | DuckDB for labels and facts, CSR for the graph: BFS never touches storage |
| JUNG graph objects, per-node loops for HITS/PageRank | `scipy.sparse` mat-vecs (`a = Aᵀh`, `h = Aa`) |
| Static index; adding triples means rebuilding it | `apply_delta(added.nt, removed.nt)` → new version in one transaction; `compact()` folds the delta |
| Config in properties + env vars read in constructors | `Settings` / `Config` dataclasses |
| No tests against the algorithm's semantics | Classic predictions compared with dumps of the code they replaced (`scripts/cleanroom_equiv.py`); delta tested against rebuilds |

## 5. Behaviour of the `classic` profile

Lince started as a rebuild of [AGDISTIS](https://github.com/dice-group/AGDISTIS) (graph-based
named entity disambiguation, Usbeck et al., ISWC 2014) and keeps its approach as the `classic`
profile. No AGDISTIS code is known to remain: the profile's candidate rules and its graph stage
were reimplemented in clean rooms from behaviour specifications and the papers, and the
licence is Apache-2.0
([decisions.md, 2026-12-23](decisions.md#2026-12-23-apache-20-for-the-project-gold_wikidatatsv-untracked)).
The residual structural similarities were reviewed and accepted: four short text functions, and
`bfs_subgraph`'s closeness to lince's own earlier Python function (not to the Java code). The
Lancaster stemmer's rule table comes from NLTK (Apache-2.0), credited in
[NOTICE](../NOTICE).

Candidate generation has the classic behaviour, reimplemented in a clean room from a behaviour
specification
([decisions.md, 2026-12-22](decisions.md#2026-12-22-candidate-generations-label-rules-reimplemented-in-a-clean-room-same-behaviour)).
That behaviour covers:
- label preprocessing, corporate-affix removal and heuristic name expansion;
- Kondrak's n-gram similarity (n = 3) with an exact match for the main label and ≥ 0.87 for
  surface forms;
- the "'s"/"s" retries and single-redirect following;
- the disambiguation-page and type-whitelist filters.

The graph stage was also reimplemented in a clean room
([decisions.md, 2026-12-22](decisions.md#2026-12-22-the-classic-graph-stage-reimplemented-in-a-clean-room-same-behaviour)).
The algorithms come from Kleinberg (1999), Page et al. (1998) and the AGDISTIS
paper. The specification was written by someone who had read the old code. It fixes as
requirements, taken from the baseline, the behaviours of AGDISTIS and of lince's earlier code:
- breadth-first expansion of the candidates to depth 2 along out-edges, in a fixed node order;
- the optional hub cap;
- HITS with 20 simultaneous updates and L1 normalisation;
- PageRank with damping 0.85, at most 50 iterations, a stop at L1 distance ≤ 0.1 against the
  unnormalised update, and the out-degree reciprocal rounded through float32.

The subgraph expansion is close in structure to lince's earlier Python function, not to the
Java code. The decisions entry records how close.

The deliberate departures are a decision:
[decisions.md, 2026-12-09, "The `classic` profile departs from the Java AGDISTIS code in six
places"](decisions.md#2026-12-09-the-classic-profile-departs-from-the-java-agdistis-code-in-six-places).
`tests/test_text_rules.py` and `tests/test_classic_graph.py` pin the resulting behaviour.

Optional improvements, off by default: `partial_names_k` (add the k most linked entities whose
label contains every mention token, e.g. "Steve" → "Steve Jobs"), `algorithm="coherence"` (count
of other mentions reachable within 2 hops, computed as `(U + U²)` on candidates),
`max_out_degree` (hub cap in BFS), and MAG's candidate rules `acronym` (an all-caps mention of
at most 4 characters is looked up among all-caps aliases before the label search) and
`stem_fallback` (the Lancaster-stem retry of departure 1); the Rust engine refuses the last two.
The `fast` and `quality` profiles go further (prior, dense context, learned ranker); they are not
ports.

## Notes

- The Python `Disambiguator` and the Rust `Engine` produce identical predictions (parity tests on
  AIDA testb). For a KB with a delta, Python folds the overlay into flat arrays and the Rust engine
  is rebuilt per KB version (`engines.rust.VersionedEngine`; `docs/decisions.md`, 2026-12-09, "The
  Rust engine serves a delta by rebuilding its snapshot"), and again when a `refresh` delta's rows
  land; the rebuild folds the dense and FastRP row overlays into the arrays Python then reads too
  (2026-12-09, "The Rust engine reads refreshed rows from the folded overlay").
- Every optional signal is behind a setting that defaults off. Model cards pin the feature list
  and the artefact fingerprints, so a model never runs with features it was not trained on.
- The Rust engine computes every column of the full Wikidata5M ranker (GNN, global PageRank and
  personalised PageRank, fine types included). It refuses the settings that run in Python only,
  listed by `rust_blockers` in `src/lince/engines/annotate.py` (for example `partial_names_k`,
  `acronym`, `stem_fallback`, the `cbd` group); `lince annotate --engine auto` then runs Python.
- Measured throughput: [results.md](results.md#speed).
