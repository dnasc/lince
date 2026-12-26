# Results

How accurate and how fast is lince, and how were the numbers measured? On AIDA-CoNLL testb the
full Wikidata5M setup links 90.55 ± 0.27% of in-KB mentions correctly (2 seeds). Out of domain it
does much worse (74.61 pooled over KORE50 and Reuters-128). Status: current for commit d4c0f17
(the saved cards were trained and evaluated on 2026-12-25), 2026-12-26. Each number below
names its source: an entry of [decisions.md](decisions.md), which holds the full evidence, or
the command that reproduces it.

## Protocol

- **Splits.** Rankers train on AIDA-CoNLL train. Every choice (a variant, a threshold, early
  stopping) is made on testa with a rule written down before the run. testb is reported once per
  final configuration and never used to choose.
- **Seeds.** At least two CatBoost seeds per configuration; tables give mean ± standard
  deviation. testb moves 0.5 to 1 point between seeds, KORE50 1 to 2 points (it has 141 in-KB
  mentions): differences smaller than that are noise.
- **Metric.** In-KB accuracy: correct links over the mentions whose gold entity is in the KB.
  KORE50 and Reuters-128 are reported only, never used to choose; "OOD pooled" pools their
  mentions.
- **Running it.** `lince experiment experiments/<name>.yaml` trains every variant with this
  protocol and writes one table ([experiments.md](experiments.md)).

## The full Wikidata5M setup

The decisions log calls it "config D". It runs on the Wikidata5M graph (4.8 million entities,
16.7 million edges) with:

- candidates from exact labels, fuzzy aliases, the top 30 entities of the mention prior p(e|m)
  and a dense search over entity descriptions;
- a first gradient-boosted model that keeps the 10 best candidates per mention;
- a second, ranking model over prior, string, graph (coherence, HITS, FastRP, PageRank,
  personalised PageRank), description similarity, fine types, sports-team flags and graph
  neural network embeddings;
- the mention prior from [ReFinED](https://github.com/amazon-science/ReFinED)'s public `pem`
  file;
- a pairwise model that links mentions of the same entity in a document ("Jordan" and "Michael
  Jordan"), so the short one borrows the long one's candidates.

How to build it and train it: [wikidata5m.md](wikidata5m.md).

## Accuracy

In-KB accuracy in points, seeds 0 and 1, mean ± sd. Source:
[decisions.md, 2026-12-22](decisions.md#2026-12-22-name-expansion-by-a-pairwise-coreference-model-confirmed-on-testb)
(`lince experiment experiments/coref_ship.yaml`).

| variant | testa | testb | KORE50 | Reuters-128 | OOD pooled |
|---|---|---|---|---|---|
| full setup, pairwise coreference model (current) | 92.41 ± 0.26 | 90.55 ± 0.27 | 60.64 ± 1.50 | 77.79 ± 1.03 | 74.61 ± 1.12 |
| full setup, AGDISTIS name-expansion rule instead (card `ranker_combo_D_s0`) | 92.07 ± 0.29 | 90.11 ± 0.35 | 57.80 ± 1.50 | 79.97 ± 0.46 | 75.86 ± 0.09 |

The coreference model was chosen on testa and confirmed by a rule fixed before the testb run:
its mean testb had to be at least the name-expansion rule's. Out of domain it is not a win: Reuters-128 loses 2.18
points, with 2.9 points fewer gold entities reaching the ranker; the cause is open.

The saved cards of the coreference variant (`ranker_combo_D_coref_s0` and `_s1`) reproduce the
testb number above through the full linking pipeline. Trained and evaluated on 2026-12-25 with the
two commands in [wikidata5m.md](wikidata5m.md#train-and-evaluate) (`bench/train_ranker.py`, then
`bench/combo_eval.py acc`):

| split | seed 0 | seed 1 | mean ± sd | protocol run above |
|---|---|---|---|---|
| testa | 92.23 (4330 of 4695) | 92.59 (4347 of 4695) | 92.41 ± 0.26 | 92.41 ± 0.26 |
| testb | 90.75 (4011 of 4420) | 90.36 (3994 of 4420) | 90.55 ± 0.27 | 90.55 ± 0.27 |

Means and standard deviations are computed from the counts. The README quotes the cards'
90.55 ± 0.27, the number a reader can reproduce; it equals the protocol run's. KORE50 and
Reuters-128 were not re-run on the cards.

## Caveats

- **The mention prior may have seen AIDA.** ReFinED builds its `pem` file partly from an "AIDA
  means" file whose content could not be checked, so a leak of testa/testb gold into the prior is
  neither shown nor ruled out
  ([2026-12-15](decisions.md#2026-12-15-whether-refineds-pem-holds-the-aida-conll-annotations-is-not-shown)).
  Its effect is bounded: retrained on a prior built only from Wikipedia's anchor links, the setup
  loses 0.2 to 0.7 testb points and 0.6 to 0.9 testa points
  ([2026-12-17](decisions.md#2026-12-17-refineds-prior-is-worth-at-most-about-07-points-of-config-ds-testb-over-a-wikipedia-one)).
  That bound was measured on the name-expansion-rule variant (90.11), before the coreference
  model.
- **A prior matters a lot.** Without any mention prior testb falls to 78.86 ± 0.05; with only the
  aliases of the graph, to 83.01 ± 0.03
  ([2026-12-15](decisions.md#2026-12-15-without-refineds-prior-config-d-loses-7-to-11-testb-points)).
  We expect a similar loss on a graph with no annotated corpus or link anchors to build a
  prior from; it has not been measured on one.
- **Out of domain is much lower.** On Reuters-128 about half of the errors are gold entities that
  never become candidates. KORE50 loses 17 points to the same cause, and its short documents give
  the gold entities less graph support than AIDA's
  ([2026-12-16](decisions.md#2026-12-16-config-ds-out-of-domain-gap-is-recall-on-reuters-128-and-short-documents-on-kore50-not-ner-tags)).
- **KORE50 and Reuters-128 gold is mapped.** Their gold entities are DBpedia URIs, mapped to
  Wikidata through `data/corpus/gold_wikidata.tsv`, which is not in git.
  `uv run python scripts/map_gold_wikidata.py data/corpus/kore50.ttl data/corpus/reuters128.ttl`
  rebuilds it through the English Wikipedia API, whose redirects change over time, so a rebuild
  can move those numbers. The copy behind the numbers above has sha256
  `1bfc7a70540f55e081b7df05452574ded51c95cabec1d0f4368d28d38a065515` (415 of 420 URIs mapped;
  [2026-12-23](decisions.md#2026-12-23-apache-20-for-the-project-gold_wikidatatsv-untracked)).
  `scripts/fetch_corpora.sh` downloads both corpora and checks their sha256.
- **GERBIL scores differ.** GERBIL's micro-F1 counts every gold mention, including those whose
  entity is not in the KB, so it is lower than in-KB accuracy;
  `bench/evaluate.py` reports both
  ([2026-12-14](decisions.md#2026-12-14-gerbil-micro-f1-is-reported-next-to-in-kb-accuracy-the-ood-corporas-wikidata-mapping-is-regenerated-not-tracked)).

## Speed

On the development machine (16 GB of memory), with the `ranker_combo_D_s0` card (the name-expansion variant, testb 90.11) on the Rust
engine.

| what | value | source |
|---|---|---|
| `lince annotate`, AIDA testb repeated 100 times (23,100 documents), 10 threads | 601 to 758 documents/s over 4 runs; the engine takes 95% of the time | [2026-12-15](decisions.md#2026-12-15-lince-annotate-stays-as-it-is-on-config-d-the-engine-takes-95-of-the-loop-table-and-parquet-3) |
| memory of that run | about 6 GiB with the index loaded, 1.2 GiB with `--mmap` | same entry |
| HTTP `/disambiguate`, AIDA testb, 1 worker, 16 concurrent clients | 420 to 444 documents/s (Python engine: 87 to 93) | [2026-12-15](decisions.md#2026-12-15-disambiguate-and-agdistis-run-on-the-batch-routes-rust-engine) |

## Graph updates

Measured on 2026-12-24 at commit 6bee2d4 (Apple M5, 10 cores, 16 GB), with no other KB-loading process running:

```bash
uv run python bench/dynamic.py data/kb/wd5m.duckdb --n 10000
```

It copies the Wikidata5M KB (16,686,993 edges) and applies one delta: 10,000 edges removed,
10,000 random edges added and 1,000 new labelled entities with one edge each.

| step | time |
|---|---|
| apply the delta (a new graph version, readers keep the old one) | 1.8 s |
| fold the delta into the base graph (`compact`) | 12.5 s |
| global PageRank on the new version, from scratch / warm-started from the previous version's vector (from scratch on the base graph: 5.9 s) | 5.1 s / 2.1 s |

After the delta, 200 of 200 sampled removed edges are gone from the graph, a new entity is found
by its label, and the old graph version still has its original edge count.

## DBpedia, `classic` profile

On the full DBpedia 2016-10 English dump the `classic` profile scores 0.264 in-KB accuracy (HITS)
on KORE50's 144 mentions; it needs the redirect-derived aliases and the transitive types
([2026-12-14](decisions.md#2026-12-14-the-dbpedia-profile-needs-derived-altlabels-and-transitive-types)).
How to build it and the ingest's memory: [dbpedia.md](dbpedia.md).

## Toy graph

`make -C examples/toy_kg all` on the synthetic toy graph (7.6 s on the Apple M5 above), held-out
test split:

```
profile     accuracy  cand. recall   p50 ms
classic        0.759         0.867      0.6
fast           0.962         1.000      1.2
```
