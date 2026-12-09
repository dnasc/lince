# Architecture (2026-12-09)

Three views: the big picture, the per-document inference pipeline, and the offline build and training.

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

  BUILD["agdistis-ng build<br/>Python + DuckDB"]:::store
  ART[("Artefacts<br/>index · graph · vectors<br/>types · GNN embeddings")]:::store
  TRAIN["agdistis-ng prior / train"]:::model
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

  subgraph ART["Artefacts (mmap, fingerprinted, manifest.json)"]
    direction LR
    IDX["MemIndex<br/>postings · prior · flags"]:::store
    CSR["Graph CSR<br/>+ reverse · PageRank"]:::store
    DENSE["Description vectors<br/>potion f16"]:::store
    TYPES["Fine types<br/>P31 + P279"]:::store
    FRP["FastRP 64-d"]:::store
    GNN["Relational-SIGN GNN<br/>z 128-d + context tower"]:::model
  end

  DDB --> IDX
  DDB --> CSR
  DDB --> DENSE
  DDB --> TYPES
  CSR --> FRP
  FRP --> GNN
  DENSE --> GNN
  TYPES --> GNN

  WIKI["Wikipedia anchors / links"]:::input
  CORPUS["Annotated corpus JSONL"]:::input
  WIKI -->|multitask training| GNN

  TRAIN["prior + train<br/>train split · choose on dev · test once"]:::model
  CORPUS --> TRAIN
  WIKI --> TRAIN
  TRAIN -->|prior| IDX
  TRAIN --> M[("stage-1 prune + stage-2 ranker<br/>CatBoost → JSON · model cards")]:::model
```

## Notes

- The Python `Disambiguator` and the Rust `Engine` produce identical predictions (parity tests on AIDA testb). Rust serves the base snapshot and refuses when a delta overlay is present; Python handles that case.
- Every optional signal is behind a setting that defaults off. Model cards pin the feature list and the artefact fingerprints, so a model never runs with features it was not trained on.
- Not yet in the Rust engine: the GNN, PageRank/PPR and fine-type features of `ranker_best` (queued).
- Throughput (Rust, team_yeti, AIDA testb, loaded laptop): ~360 docs/s on 1 thread, ~1.7–2.3k on 8.
