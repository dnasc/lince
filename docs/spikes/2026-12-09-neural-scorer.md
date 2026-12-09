# Spike: neural scorer and collective attention vs the GBDT

Question: can a learned scorer (MLP, or attention over all candidates of a document) replace the
GBDT and its graph features? Answer: no. Status: done, no-go. Date 2026-12-09 (commits `438a9e1`,
`8391941`; moved here from `bench/results/neural/summary.md`).

Verdict: **no-go** for replacing the GBDT + graph features with a learned collective architecture trained on AIDA alone.
Raw runs: `bench/results/neural/runs.jsonl`. Code: `research/neural-scorer/`; the feature tables came from `bench/neural_extract.py`, archived in git history (issue #21).

Setup: same candidates and stage-2 feature tables as config D (testa rebuilt bit-identical to the cache). Gold-in-candidates ceiling 98.9 testa / 97.9 testb. Selection on testa only; testb printed per run but not used for choices. 2–3 seeds.

| config | features | embeddings | seeds | testa | testb | params | scorer ms/doc |
|---|---|---|---|---|---|---|---|
| CatBoost YetiRank (D) | D | – | 2 | 92.14 | 90.23 | ~1.5k trees | ~1 (est.) |
| CatBoost | local | – | 2 | 90.83 | 85.52 | | |
| MLP | D | – | 3 | 92.15 | 89.75 | 65k | 0.2 |
| MLP | D | GNN z | 3 | 92.08 | 89.20 | 82k | 0.2–0.5 |
| MLP | D | GNN z + desc | 3 | 91.96 | 88.99 | 115k | 0.3–0.4 |
| MLP | local | – | 3 | 89.85 | 85.46 | 62k | 0.2 |
| attention | local | – | 2 | 90.65 | 85.46 | 344k | 1.4 |
| attention | local | GNN z | 2 | 91.80 | 84.79 | 360k | 1.3 |
| attention | local | GNN z + desc | 2 | 91.37 | 85.09 | 393k | 1.4 |
| attention, 4 layers | local | GNN z | 2 | 91.50 | 85.19 | 625k | 4.3 |
| attention | D | – | 2 | 92.16 | 89.80 | 347k | 2.1 |
| attention | D | GNN z | 2 | 92.20 | 89.12 | 364k | 2.3 |

"local" = D minus the 21 collective features (coherence, HITS, PageRank, kge/gnn coherence, PPR, team share). Seed noise on testb ≈0.5–1 pt for attention.

Findings:
1. An MLP over the D features ties on testa and loses ~0.5 pt on testb. Adding entity embeddings hurts (overfit with 946 training docs).
2. Attention over (mention, candidate) tokens does not replace the graph features: without them the GBDT loses 4.7 pt testb, and attention recovers none of it on testb. On top of D it adds nothing.
3. Joint entity encoder not attempted; it needs anchor-scale pretraining first. Neural collective EL in the literature (Ganea & Hofmann 2017, Le & Titov 2018, ReFinED 2022) trains on millions of Wikipedia anchors.

Follow-up: the second pass with first-pass decisions as features was run and not adopted
(`docs/decisions.md`, 2026-12-09, second pass). Other follow-ups are GitHub issues, not listed here.

Caveat: the spike scripts read caches from the main checkout by absolute path; they are a record, not a reusable tool.
