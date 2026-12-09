# Spike: coarse types, dense context and FastRP graph embeddings in the ranker

Question: do a coarse entity type, a dense context similarity and graph-embedding coherence add
accuracy to the prior + ranker pipeline? Answer: yes, each step added on AIDA testb, 0.829 ->
0.861 with potion-base-8M and FastRP. Status: done; **the accuracy numbers are superseded** by
the combined ranker selection (`bench/results/combo/summary.md`) and config D, 90.11 ± 0.35 on
testb (`experiments/ablation_d/results.md`). Date 2026-12-08.

## Setup

- Commit `980a7ae`. One seed; trained on AIDA train, early-stopped on testa, scored on testb,
  KORE50 and Reuters-128. Prior top-30, hub cap 200, as in
  [AIDA prior and ranker](2026-12-08-aida-prior-ranker.md).
- Coarse types: `scripts/build_coarse_types.py`, tag dropout 0.3 in training.
- Dense context: `scripts/build_dense.py` with `minishlab/potion-base-8M` (model2vec), or
  all-MiniLM-L6-v2 (64 tokens, fp16, MPS). Retrieval is name-constrained: entities whose labels
  contain the mention tokens (`MemIndex.entities_with_tokens`), ranked by
  cosine(context, "label: description") + 0.05·log(1 + in-degree), skipped when the best prior is
  ≥ 0.9.
- FastRP: `scripts/build_fastrp.py`, random projection propagated 3 steps over the undirected
  CSR, 64 dimensions, no training. Chosen because GraphVite's pretrained Wikidata5M embeddings
  returned 404.

## Results

All files are under `bench/results/`. Accuracy superseded (see the header).

| step | AIDA testb | KORE50 | Reuters-128 | p50 (AIDA, in-process) | result files |
|---|---|---|---|---|---|
| ranker + prior | 0.829 | 0.454 | 0.738 | 24 ms | `*_wd5m_ranker_p30.json` |
| + coarse type vs NER tag | 0.845 | | | 21 ms | `aida_testb_wd5m_ranker_types.json` |
| + dense context, potion-base-8M | 0.853 | | | 134 ms (see claim check) | `aida_testb_wd5m_ranker_potion.json` |
| + FastRP coherence | 0.861 | 0.574 | 0.769 | 31 ms | `*_wd5m_ranker_potion_kge.json` |
| same with all-MiniLM-L6-v2 | 0.865 | 0.567 | 0.771 | 95 ms | `*_wd5m_ranker_minilm_kge.json` |

## Measured

- MiniLM buys +0.4 points on AIDA for 3x the latency (95 vs 31 ms p50) and loses on KORE50, so
  potion became the default encoder.
- The potion run without FastRP has p50 134 ms; its settings have no `dense_pool` key, while
  the FastRP runs set `dense_pool` 5000.
- Models ship with a card (`<model>.json`: features, bound settings, KB fingerprint, dense
  encoder, git commit, metrics, sha256); serving refuses a model whose card does not match.

## Guessed

- The 134 ms comes from the uncapped dense candidate pool, which the later runs cap at 5000.
- FastRP is inductive in spirit: a new entity can be the mean of its neighbours (later used by
  `lince refresh`, see `docs/decisions.md`).

## Decisions asked

None open; feature groups were later selected with a fixed rule over three seeds
(`bench/results/combo/summary.md`).

## Claim check

| claim | reported | found | status | source |
|---|---|---|---|---|
| types | 0.845, 21 ms | 0.845, 20.8 | confirmed, superseded | `aida_testb_wd5m_ranker_types.json` |
| dense potion | 0.853 | 0.8532 | confirmed, superseded | `aida_testb_wd5m_ranker_potion.json` |
| FastRP AIDA | 0.861, 31 ms | 0.8606, 31.0 | confirmed, superseded | `aida_testb_wd5m_ranker_potion_kge.json` |
| FastRP KORE50 / Reuters | 0.574 / 0.769 | 0.5745 / 0.769 | confirmed, superseded | `kore50_…`, `reuters128_wd5m_ranker_potion_kge.json` |
| MiniLM AIDA / KORE50 / Reuters | 0.865 / 0.567 / 0.771, 95 ms | 0.8647 / 0.5674 / 0.7706, 95.2 | confirmed, superseded | `*_wd5m_ranker_minilm_kge.json` |
| dense build | 4.7M descriptions in 9 s | none | not found | |
| FastRP build | 36 s | none | not found | |
| MiniLM build | 21 min on MPS | none | not found | |
| FastRP edge cosine | 0.50 vs 0.01 random | none | not found | |
| potion p50 | not given | 134.3 ms | found | `aida_testb_wd5m_ranker_potion.json` |
