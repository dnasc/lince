# Spike: AIDA-CoNLL with an anchor prior and a learned ranker

Question: how much do an anchor prior p(e|m) and a CatBoost candidate ranker add over the
Java-equivalent pipeline on AIDA-CoNLL? Answer: AIDA testb in-KB accuracy 0.590 -> 0.829, mostly
because the prior lifts candidate recall from 0.594 to 0.978. Status: done; **the accuracy numbers
are superseded** by config D, 90.11 ± 0.35 on testb (`experiments/ablation_d/results.md`). Date
2026-12-08.

## Setup

- Commits `bf1650a` (prior and ranker) and `14f2e14` (out of domain). Apple Silicon laptop.
- Corpus: AIDA-CoNLL (`cyanic-selkie/aida-conll-yago-wikidata` on Hugging Face, gold already
  Wikidata): train for fitting, testa for early stopping, testb reported (4,420 in-KB mentions of
  4,483). One seed; the two-seed protocol in `AGENTS.md` came later.
- Prior: ReFinED's public `pem.lmdb` (Wikipedia anchors keyed by QID) through
  `scripts/build_pem.py`, loaded with `lince --kb … pem data/kb/pem.parquet`. Mentions are grouped
  by the normalised key; per key only the raw anchor with most entities is kept (summing rare
  variants such as "bill." diluted the distribution). The licence of the ReFinED data was not
  confirmed (code Apache-2.0; data from Wikipedia CC BY-SA and Wikidata CC0); it is not
  redistributed here.
- Ranker: CatBoost over prior, string and graph features, `--prior-k 30 --max-out-degree 200`:

```bash
uv run python bench/train_ranker.py data/kb/wd5m.duckdb --wikidata --prior-k 30 --max-out-degree 200 --out data/kb/ranker.cbm
uv run python bench/evaluate.py data/kb/wd5m.duckdb aida:testb --wikidata --memindex \
    --algorithm ranker --prior-k 30 --max-out-degree 200 --model data/kb/ranker.cbm
```

## Results

All files are under `bench/results/`. Accuracy superseded (see the header).

| testb, Wikidata5M | in-KB | all | recall | p50 / p90 per doc | result file |
|---|---|---|---|---|---|
| Java-equivalent HITS | 0.590 | 0.582 | 0.594 | 10 / 28 ms | `aida_testb_wd5m_hits_k0.json` |
| PageRank | 0.591 | | 0.594 | 12 / 31 ms | `aida_testb_wd5m_pagerank_k0.json` |
| coherence | 0.592 | | 0.594 | 10 / 26 ms | `aida_testb_wd5m_coherence_k0.json` |
| CatBoost ranker, no prior | 0.593 | | 0.594 | 12 / 26 ms | none (unverified) |
| + 30 prior candidates, rank by p(e\|m) | 0.688 | 0.679 | 0.978 | 30 / 76 ms | `aida_testb_wd5m_prior_p30.json` |
| + hybrid: log p(e\|m) + 2·coherence | 0.722 | 0.712 | 0.978 | 29 / 91 ms | `aida_testb_wd5m_hybrid_p30.json` |
| + CatBoost ranker, hub cap 200 | 0.829 | 0.817 | 0.978 | 24 / 60 ms | `aida_testb_wd5m_ranker_p30.json` |

Out of domain (not used in training), same model and settings:

| corpus | Java-equivalent HITS | CatBoost ranker | recall before -> after | p50 | result files |
|---|---|---|---|---|---|
| KORE50 (141 in KB) | 0.291 | 0.454 | 0.291 -> 0.830 | 39 -> 11 ms | `kore50_wd5m_hits_k0.json`, `kore50_wd5m_ranker_p30.json` |
| Reuters-128 (619 in KB) | 0.674 | 0.738 | 0.674 -> 0.879 | 28 -> 11 ms | `reuters128_wd5m_hits_k0.json`, `reuters128_wd5m_ranker_p30.json` |

## Measured

- Stage p50 of the ranker run: candidates 5.4 ms, BFS 8.6 ms, features + model 7.9 ms
  (`stage_ms_p50` in `aida_testb_wd5m_ranker_p30.json`).
- On KORE50 the gap between recall (0.83) and accuracy (0.45) is the ranker: KORE50 is built so
  the popular reading is wrong, and the features are prior- and graph-driven.

## Guessed

- A bare first name whose referent has a tiny prior ("Steve" in a sentence about the iPhone)
  never reaches the top-30 prior candidates, so no ranker can pick it; context-aware retrieval
  would be needed. This motivated the dense pool in
  [context, types and FastRP](2026-12-08-context-types-fastrp.md).

## Decisions asked

None open. AIDA became the main benchmark; the prior and ranker became the `fast` profile.

## Claim check

| claim | reported | found | status | source |
|---|---|---|---|---|
| HITS | 0.590 / 0.582 / 0.594, 10/28 ms | 0.5898 / 0.5815 / 0.5941, 10.2/27.9 | confirmed | `aida_testb_wd5m_hits_k0.json` |
| PageRank | 0.591, 12/31 ms | 0.5907, 12.2/30.8 | confirmed | `aida_testb_wd5m_pagerank_k0.json` |
| coherence | 0.592, 10/26 ms | 0.5916, 10.1/25.7 | confirmed | `aida_testb_wd5m_coherence_k0.json` |
| ranker without prior | 0.593, 12/26 ms | none | not found | |
| prior top-30 | 0.688 / 0.679 / 0.978, 30/76 | 0.6882 / 0.6786 / 0.9778, 29.7/76.1 | confirmed | `aida_testb_wd5m_prior_p30.json` |
| hybrid | 0.722 / 0.712, 29/91 | 0.7219 / 0.7118, 28.7/91.4 | confirmed | `aida_testb_wd5m_hybrid_p30.json` |
| ranker | 0.829 / 0.817, 24/60 | 0.829 / 0.8173, 24.0/60.4 | confirmed, superseded | `aida_testb_wd5m_ranker_p30.json` |
| stage p50 | 5 / 9 / 8 ms | 5.4 / 8.58 / 7.93 | confirmed | same file |
| mentions | 4,420 | 4420 in KB, 4483 all | confirmed | same file |
| KORE50 OOD | 0.454, recall 0.830, 11 ms | 0.4539, 0.8298, 10.7 | confirmed | `kore50_wd5m_ranker_p30.json` |
| Reuters OOD | 0.738, recall 0.879, 11 ms | 0.7383, 0.8788, 11.1 | confirmed | `reuters128_wd5m_ranker_p30.json` |
| HITS p50 OOD | 39 / 28 ms | 39.4 / 27.6 | confirmed | `kore50_wd5m_hits_k0.json`, `reuters128_wd5m_hits_k0.json` |
| ranker picks gold when it is a candidate | 99.9% | none | not found | |
| prior pairs | 16.1M pairs over 13.5M keys | none | not found | |
| BFS fix: p50 68 -> 24 ms; hub cap halves latency | 68 -> 24 ms | 24.0 only | partial | `aida_testb_wd5m_ranker_p30.json` |
