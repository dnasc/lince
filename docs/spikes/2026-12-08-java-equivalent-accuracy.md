# Spike: accuracy of the Java-equivalent pipeline on KORE50 and Reuters-128

Question: how accurate is the `classic` (AGDISTIS-equivalent) pipeline on Wikidata5M and on a
DBpedia subset, and do partial-name candidates or the coherence score help? Answer: low
(KORE50 0.29, Reuters-128 0.67 in-KB); candidate generation is the bottleneck, and extra
candidates raise recall but not accuracy. Status: done; historical baseline for the `classic`
profile. Date 2026-12-08.

## Setup

- Commit `c777c67`. `bench/evaluate.py` with `--algorithm hits|pagerank|coherence` and
  `--partial-names-k`, no prior, no ranker.
- KB: Wikidata5M (see [memindex latency](2026-12-08-memindex-latency.md)) and a DBpedia subset
  holding only what the candidate search and a depth-2 BFS reach, fetched from the SPARQL
  endpoint because the DBpedia dump host refused connections (`scripts/fetch_dbpedia_subset.py`
  at that commit). On the subset only "all mentions" is meaningful.
- Corpora: KORE50 (141 in-KB mentions of 144), Reuters-128 (619 in-KB).

## Results

| KB | corpus | config | accuracy (in-KB) | accuracy (all) | candidate recall | result file |
|---|---|---|---|---|---|---|
| Wikidata5M | KORE50 | Java-equivalent (HITS) | 0.291 | 0.285 | 0.291 | `kore50_wd5m_hits_k0_mem.json` |
| Wikidata5M | KORE50 | partial names k=30 + coherence | 0.291 | | 0.667 | `kore50_wd5m_coherence_k30.json` |
| Wikidata5M | KORE50 | partial names k=10 + HITS | 0.199 | | 0.589 | `kore50_wd5m_hits_k10.json` |
| Wikidata5M | Reuters-128 | Java-equivalent (HITS) | 0.674 | | 0.674 | `reuters128_wd5m_hits_k0.json` |
| Wikidata5M | Reuters-128 | partial names k=10 + HITS | 0.633 | | 0.800 | `reuters128_wd5m_hits_k10.json` |
| DBpedia subset | KORE50 | Java-equivalent (HITS) | | 0.167 | | `kore50_dbpedia_hits_k0.json` |
| DBpedia subset | KORE50 | Java-equivalent (PageRank) | | 0.201 | | `kore50_dbpedia_pagerank_k0.json` |

All files are under `bench/results/`.

## Measured

- With exact candidates, accuracy equals candidate recall on both Wikidata5M corpora (0.2908 and
  0.6737): the graph step picks the gold whenever it is a candidate.
- Partial names raise KORE50 recall to 0.667 (k=30) but HITS accuracy falls to 0.199 (k=10);
  the coherence score brings it back to 0.291, not higher.

## Guessed

- HITS authority favours hubs among the added candidates; Wikidata5M is sparse (3.5 edges per
  node, from 16.7M edges over 4.82M entities, the latter unverified), which limits any 2-hop
  signal. KORE50 is built from deliberately ambiguous first names ("Steve", "Bill", "Larry").

## Decisions asked

None. The prior and the learned ranker that followed are in
[AIDA prior and ranker](2026-12-08-aida-prior-ranker.md).

## Claim check

| claim | reported | found | status | source |
|---|---|---|---|---|
| KORE50 HITS in-KB / all / recall | 0.291 / 0.285 / 0.291 | 0.2908 / 0.2847 / 0.2908 | confirmed | `kore50_wd5m_hits_k0_mem.json` |
| KORE50 k=30 coherence | 0.291, recall 0.667 | 0.2908, 0.6667 | confirmed | `kore50_wd5m_coherence_k30.json` |
| KORE50 k=10 HITS | 0.199, recall 0.589 | 0.1986, 0.5887 | confirmed | `kore50_wd5m_hits_k10.json` |
| Reuters HITS | 0.674 | 0.6737 | confirmed | `reuters128_wd5m_hits_k0.json` |
| Reuters k=10 HITS | 0.633, recall 0.800 | 0.6333, 0.7997 | confirmed | `reuters128_wd5m_hits_k10.json` |
| DBpedia HITS all | 0.167 | 0.1667 | confirmed | `kore50_dbpedia_hits_k0.json` |
| DBpedia PageRank all | 0.201 | 0.2014 | confirmed | `kore50_dbpedia_pagerank_k0.json` |
| 3.5 edges per node | 3.5 | 16,686,993 edges; entity count not in a file | partial | `dynamic_wd5m.json` |
