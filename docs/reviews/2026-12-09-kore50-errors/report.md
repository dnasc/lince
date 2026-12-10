# Error split: config D on KORE50 (recall vs ranking), with AIDA testb for comparison

Question (#73): are config D's KORE50 misses recall misses (the gold never reaches the ranker) or ranking misses? Answer: of 58 misses (141 in-KB mentions, seed 0), 24 are recall (14 no candidate, 10 pruned) and 34 are ranking; testb has 95 recall and 353 ranking misses out of 448. Bare first names and surnames are 69 of the 141 KORE50 mentions and 38 of the 58 misses (testb: 295 of 4420 mentions). No rule simulated without retraining clears the testa protocol and also helps KORE50, and the candidate-setting rows use a ranker trained on D's defaults. Status: done, no training, 2026-12-09, commit `6859204`.

## Setup

- Model: config D, `data/kb/ranker_combo_D_s0.cbm`. Its settings: stage-1 model `data/kb/prune_potion.cbm`, `prune_k` 10, `prior_k` 30, `dense_k` 10, `dense_gate` 0.9, `dense_pool` 5000, `search_limit` 100, `partial_names_k` 0, `coref` off, `second_pass` off, graph mode `fast`. The seed 1 and 2 cards (`_s1`, `_s2`) share these settings and are scored on the same candidates. The script asserts both facts.
- Corpora: KORE50 has 144 mentions, 141 with a gold in the KB. The other three golds are Carlos Leon, Hurricane (song) and Sony Music Entertainment. AIDA testb (4420 in-KB) is the comparison; testa (4695) is the selection split; Reuters128 (619) is a further check.
- Protocol (AGENTS.md, "Accuracy protocol"): a rule's parameter is chosen on testa by a criterion fixed beforehand, the best mean Δ over the three seeds, or none if that Δ is ≤ 0. testb, KORE50 and Reuters128 are then reported at that parameter and never used to choose. Everything outside that selection is labelled exploratory.
- Seed noise: docs/experiments.md gives 0.1-0.3 points on testb and 1-2 points on KORE50. The sd of D's accuracy over the three seeds measured here is testa 0.26, testb 0.30, KORE50 1.08 and Reuters128 0.81 points. Deltas below are in points of in-KB accuracy; one KORE50 mention is 0.71 points.
- Script: `bench/error_split.py`, which runs from any working directory with paths relative to the repo root.
  - `collect` loads the KB once and walks the stages of `Disambiguator.run`, keeping every scored candidate.
  - `report` prints every table and number in this file without the KB.
  - `whatif` re-scores candidate settings with the unchanged models.

```
uv run python bench/error_split.py collect --corpora kore50,testb,testa,reuters128 \
    --models data/kb/ranker_combo_D_s0.cbm,data/kb/ranker_combo_D_s1.cbm,data/kb/ranker_combo_D_s2.cbm \
    --eval bench/results/combo/eval.json --eval-keys D@0,D@1,D@2
uv run python bench/error_split.py whatif --model data/kb/ranker_combo_D_s0.cbm \
    --corpora kore50,testb,testa,reuters128 \
    --variants '{};{"prune_k": 20};{"prune_k": 30};{"dense_k": 20};{"dense_k": 50};{"dense_k": 100};{"dense_gate": 1.01};{"partial_names_k": 10};{"partial_names_k": 50};{"partial_names_k": 100};{"search_limit": 1000};{"dense_k": 50, "prune_k": 30}'
uv run python bench/error_split.py report .tmp/error_split --corpora testa,kore50,testb,reuters128 --examples kore50
```

Checks, which `collect` asserts (it exits non-zero on failure):

- Each of the three models' argmax equals `Disambiguator.run` on every mention of the four corpora. This includes the case where one side returns no entity. Mismatches: [0, 0, 0].
- The correct counts equal `bench/results/combo/eval.json` for D@0, D@1 and D@2. For seed 0 these are KORE50 83, testb 3972, testa 4313, Reuters128 493.
- The settings guards above hold.

Definitions:

- *No candidate*: the gold is not in the candidate pool (exact, fuzzy, prior, dense).
- *Pruned*: the gold is in the pool but outside the stage-1 model's top `prune_k`.
- *Ranking*: the gold is among the candidates the ranker scored but is not first.
- recall@k: whether the gold is within the first k of the ranker's order, followed by the pruned candidates in stage-1 order. @1 is accuracy; @all is pool recall.

## Measured

### The split

| corpus | in-KB | correct | no candidate | pruned | ranking | recall misses / all misses |
|---|---|---|---|---|---|---|
| KORE50, seed 0 | 141 | 83 | 14 (9.9 pt) | 10 (7.1 pt) | 34 (24.1 pt) | 24/58 |
| KORE50, seed 1 | 141 | 80 | 14 | 10 | 37 | 24/61 |
| KORE50, seed 2 | 141 | 82 | 14 | 10 | 35 | 24/59 |
| testb, seed 0 | 4420 | 3972 | 68 (1.5 pt) | 27 (0.6 pt) | 353 (8.0 pt) | 95/448 |
| testa, seed 0 | 4695 | 4313 | 42 | 10 | 330 | 52/382 |
| Reuters128, seed 0 | 619 | 493 | 58 | 8 | 60 | 66/126 |

The ranker seed changes only the ranking column. On KORE50, 31 of the 34 seed-0 ranking misses are wrong under all three seeds, and 78 mentions are right under all three. On testb the same counts are 310 of 353 and 3944.

| recall@k | KORE50 | testb | testa | Reuters128 |
|---|---|---|---|---|
| @1 | 83 (0.589) | 3972 (0.899) | 4313 (0.919) | 493 (0.796) |
| @5 | 116 (0.823) | 4317 (0.977) | 4641 (0.988) | 544 (0.879) |
| @10 | 117 (0.830) | 4325 (0.979) | 4643 (0.989) | 553 (0.893) |
| @50 | 127 (0.901) | 4352 (0.985) | 4653 (0.991) | 561 (0.906) |
| @all | 127 (0.901) | 4352 (0.985) | 4653 (0.991) | 561 (0.906) |

Where the gold sits:

- Final rank in KORE50 ranking misses: {2: 16, 3: 9, 4: 7, 5: 1, 9: 1}. On testb: {2: 268, 3: 57, 4: 16, 5: 4, 6: 4, 7: 1, 8: 3}.
- Score gap between the top candidate and the gold, KORE50: 1 miss below 0.25, 6 below 0.5, 11 below 1, so 23 of the 34 lose by 1 or more. On testb: 44 / 66 / 136 of 353.
- The KORE50 pruned golds had stage-1 ranks 12 to 24; testb's had ranks 11 to 36.

When the gold reaches the ranker, it is linked 83 times in 117 on KORE50 (71%) and 3972 times in 4325 on testb (92%).

### By mention kind

The kind comes from comparing the surface with the gold's title, with the parenthetical stripped. The title is the Wikipedia title for AIDA and the DBpedia name for KORE50 and Reuters.

- `full`: the surface covers the title.
- `acronym`: all capitals, 2 to 6 letters. On AIDA this also catches headline place names ("VANCOUVER"), so AIDA counts for this kind are not quoted.
- `first_name` / `surname`: a single token equal to the first or last token of a person's title. A person has coarse type PER, or "born" in the description.
- `name_part`: any other subset of the title ("Apple" for Apple Inc., "Munich" for FC Bayern Munich).
- `alias`: anything else ("Gunners", "Second World War", "Stefani" for Lady Gaga).

Hand check of all 141 KORE50 in-KB mentions:

- One mention has the wrong kind. "Onassis" (Jacqueline Kennedy Onassis: coarse type NONE, no "born" in the description) is counted as `name_part` instead of `surname`.
- One is borderline. "EMP" (EMP Museum) is a name part, counted as `acronym` because it is written in capitals.

testb was not hand-checked.

| kind | KORE50 n | correct | no cand | pruned | ranking | testb n | correct | no cand | pruned | ranking |
|---|---|---|---|---|---|---|---|---|---|---|
| first_name | 31 | 11 | 7 | 6 | 7 | 14 | 12 | 1 | 0 | 1 |
| surname | 38 | 20 | 5 | 2 | 11 | 281 | 233 | 23 | 2 | 23 |
| full | 33 | 24 | 0 | 0 | 9 | 1888 | 1831 | 3 | 0 | 54 |
| name_part | 28 | 19 | 2 | 2 | 5 | 1268 | 1030 | 21 | 24 | 193 |
| alias | 8 | 7 | 0 | 0 | 1 | 694 | 610 | 17 | 1 | 66 |
| acronym | 3 | 2 | 0 | 0 | 1 | (not quoted) | | | | |

The two corpora differ most in first names. They make up 22% of KORE50 and 0.3% of testb, only 11 of the 31 are linked, and they account for 13 of the 24 KORE50 recall misses. Surnames are linked 20 times in 38 on KORE50 and 233 times in 281 on testb; 11 of the 18 KORE50 surname misses are ranking misses. Full names are also linked less often on KORE50 (24/33) than on testb (1831/1888): KORE50 picks less common senses of common words, such as "Cairo" the operating system and "Mango" the retailer.

### By candidate source of the gold (gold in the pool)

| sources of the gold | KORE50 n | correct | pruned | ranking |
|---|---|---|---|---|
| dense+prior | 49 | 33 | 0 | 16 |
| prior | 27 | 11 | 5 | 11 |
| dense+exact+prior | 23 | 20 | 0 | 3 |
| exact+prior | 17 | 17 | 0 | 0 |
| dense | 10 | 2 | 5 | 3 |
| dense+fuzzy+prior | 1 | 0 | 0 | 1 |

The sources are read from the stage-1 `src_*` columns. The `partial` and `coref` sources never fire because both are off in D. A gold found only by dense retrieval is pruned in 5 of 10 cases: it has no prior, and the stage-1 model leans on the prior. On testb, golds from `exact+prior` are linked 2086 times in 2114, and golds from the prior alone 651 times in 877.

### Recall misses: what could have found the gold

For each gold with no candidate, `collect` probes the KB for other routes to it. Thresholds are read from the settings.

| probe | KORE50 (14) | testb (68) | testa (42) | Reuters128 (58) |
|---|---|---|---|---|
| exact label match at any rank | 0 | 1 | 0 | 3 |
| ... but cut by `search_limit` 100 | 0 | 0 | 0 | 0 |
| in the anchor prior, rank > `prior_k` 30 | 0 | 0 | 0 | 0 |
| not in the anchor prior at all | 14 | 68 | 38 | 58 |
| some label holds every mention token | 14 | 41 | 29 | 2 |
| ... in-degree rank ≤ 10 / 50 / 100 / 1000 | 1 / 4 / 6 / 14 | 6 / 22 / 24 / 40 | 0 / 12 / 13 / 24 | 1 / 2 / 2 / 2 |
| in the dense pool (top 5000 by in-degree) | 14 | 41 | 29 | 2 |
| dense retrieval gated off (top prior ≥ 0.9) | 1 | 12 | 26 | 4 |
| surface ends in "s" (the stem fallback's case) | 1 | 13 | 0 | 15 |

On KORE50, the anchor statistics of every mention with no candidate never point at the gold. "Steve" has no prior mass on Steve Jobs or Steve Ballmer, and "Heidi" none on Heidi Klum. All 14 golds are in the dense pool, but for a one-word mention, dense similarity to the context does not lift the right one of 4941 Steves into the top 10. The one surface ending in "s" is "Jones", a surname, not an inflected form. On Reuters128 only 2 of 58 such golds share the mention's tokens at all.

The table below re-runs candidate settings with the unchanged D models (seed 0). This is exploratory: the ranker and the stage-1 model were trained on D's defaults, so every row except `search_limit` presents them with candidate lists they never saw in training. The `prune_k` rows give the ranker up to 3x longer lists; the `dense_k` and `partial_names_k` rows add candidates the stage-1 model was never trained on.

| variant | KORE50 pool / kept / correct | KORE50 Δ pt | testa Δ pt | testb Δ pt | Reuters128 Δ pt |
|---|---|---|---|---|---|
| D (base) | 127 / 117 / 83 | 0 | 0 | 0 | 0 |
| `prune_k` 20 | 127 / 124 / 86 | +2.13 | -0.23 | +0.09 | +0.16 |
| `prune_k` 30 | 127 / 127 / 87 | +2.84 | -0.06 | -0.02 | 0.00 |
| `dense_k` 20 | 129 / 117 / 85 | +1.42 | -0.15 | -0.07 | +0.32 |
| `dense_k` 50 | 131 / 117 / 85 | +1.42 | -0.15 | -0.07 | 0.00 |
| `dense_k` 100 | 135 / 116 / 84 | +0.71 | -0.23 | -0.11 | 0.00 |
| `dense_gate` 1.01 (dense for every mention) | 128 / 118 / 84 | +0.71 | -0.40 | -0.25 | -0.48 |
| `partial_names_k` 10 | 128 / 116 / 82 | -0.71 | -0.32 | -0.07 | -0.48 |
| `partial_names_k` 50 | 131 / 117 / 83 | 0.00 | -0.15 | -0.32 | -0.48 |
| `partial_names_k` 100 | 133 / 117 / 84 | +0.71 | -0.11 | -0.45 | -0.32 |
| `search_limit` 1000 | 127 / 117 / 83 | 0.00 | 0.00 | 0.00 | 0.00 |
| `dense_k` 50 + `prune_k` 30 | 131 / 124 / 88 | +3.55 | -0.34 | -0.07 | 0.00 |

No variant improves testa, so under the protocol none is chosen. Every testa delta except `dense_gate` (-0.40) is within about one seed sd (0.26).

On KORE50, extra dense and partial-name candidates do not get past the prune: "kept" stays at 116-118. `prune_k` 30 hands the ranker all 10 pruned golds. Its +4 mentions (+2.84 pt) is within about three seed sds of KORE50 (1.08), so retraining would be needed before reading anything into it.

### Ranking misses: what separates gold and prediction

The table compares D's ranker inputs for the gold and the prediction on each ranking miss: which one has the higher value, or a tie. `lex` is the number of non-stopword words shared by the entity's description and the document, with the mention's own words excluded.

| column | KORE50 (34) gold / pred / tie | testb (353) | testa (330) | Reuters128 (60) |
|---|---|---|---|---|
| prior | 10 / 21 / 3 | 84 / 260 / 9 | 61 / 262 / 7 | 22 / 38 / 0 |
| log_pagerank | 10 / 23 / 1 | 89 / 250 / 14 | 88 / 229 / 13 | 30 / 20 / 10 |
| coherence | 5 / 5 / 24 | 85 / 135 / 133 | 70 / 118 / 142 | 9 / 24 / 27 |
| kge_coh | 11 / 23 / 0 | 197 / 155 / 1 | 167 / 161 / 2 | 23 / 37 / 0 |
| gnn_coh | 12 / 22 / 0 | 202 / 151 / 0 | 219 / 111 / 0 | 26 / 34 / 0 |
| ppr | 17 / 17 / 0 | 93 / 260 / 0 | 75 / 253 / 2 | 26 / 34 / 0 |
| lex | 10 / 8 / 16 | 190 / 111 / 52 | 172 / 82 / 76 | 29 / 18 / 13 |

The typical KORE50 ranking miss is a popular reading beating a less popular gold:

- Cairo the city over Cairo the operating system.
- Mango the fruit over Mango the retailer.
- Mars the planet over the Mars bar.
- Paris the city over Paris Hilton.
- England the country over the football team.

The prediction has the higher prior in 21 of the 34 and the higher PageRank in 23.

### Rule simulation (re-ranking every mention)

Each rule re-ranks the scored candidates of *every* in-KB mention. The tables count real flips in both directions: wrong→right and right→wrong.

- Lexical tie-break: among the candidates within `gap` of the top score, take the highest `lex`; ties go to the ranker's order.
- PageRank tie-break (#40): the same, with `log_pagerank` in place of `lex`.
- Coherence weight: new score = score + w × (mean of `coherence`, `kge_coh`, `gnn_coh`, `ppr`, each min-max scaled within the mention).

Δ in points, mean ± sd over the three seeds.

| rule | parameter | testa (select) | testb | KORE50 | Reuters128 |
|---|---|---|---|---|---|
| lexical | gap 0.25 | +0.16 ± 0.04 | +0.41 ± 0.08 | -0.24 ± 1.48 | +0.59 ± 0.76 |
| lexical | gap 0.5 | +0.21 ± 0.02 | +0.48 ± 0.21 | +0.47 ± 0.82 | +1.88 ± 0.97 |
| lexical | gap 1 | +0.24 ± 0.15 | +0.69 ± 0.17 | -0.24 ± 0.41 | +1.35 ± 0.73 |
| PageRank | gap 0.25 | -0.40 ± 0.07 | -0.25 ± 0.08 | +0.71 ± 0.71 | +0.05 ± 0.52 |
| PageRank | gap 0.5 | -0.89 ± 0.02 | -0.60 ± 0.09 | +1.42 ± 0.00 | +0.75 ± 0.76 |
| PageRank | gap 1 | -1.85 ± 0.04 | -1.54 ± 0.05 | +1.89 ± 1.08 | -0.65 ± 0.74 |
| coherence | w 0.25 | +0.01 ± 0.08 | +0.02 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| coherence | w 0.5 | -0.04 ± 0.02 | +0.08 ± 0.09 | 0.00 ± 0.00 | +0.05 ± 0.09 |
| coherence | w 1 | -0.07 ± 0.05 | +0.16 ± 0.02 | -0.24 ± 0.41 | +0.05 ± 0.19 |
| coherence | w 2 | -0.29 ± 0.10 | +0.20 ± 0.21 | -0.71 ± 0.71 | -0.48 ± 0.43 |

Seed-0 flips, shown as wrong→right / right→wrong:

| rule | KORE50 | testa | testb | Reuters128 |
|---|---|---|---|---|
| lexical gap 1 | 2 / 3 | 73 / 68 | 77 / 44 | 17 / 9 |
| lexical gap 0.5 | 1 / 1 | 38 / 27 | 33 / 14 | 13 / 2 |
| PageRank gap 1 | 6 / 3 | 34 / 123 | 39 / 105 | 13 / 21 |
| PageRank gap 0.5 | 3 / 1 | 18 / 59 | 19 / 46 | 9 / 8 |
| coherence w 2 | 0 / 1 | 27 / 45 | 36 / 17 | 3 / 5 |

Selection on testa, using the criterion fixed beforehand (best mean Δ, none if ≤ 0):

| rule | chosen on testa | testa Δ | testb Δ | KORE50 Δ | Reuters128 Δ |
|---|---|---|---|---|---|
| lexical tie-break | gap 1 | +0.24 | +0.69 | -0.24 | +1.35 |
| PageRank tie-break (#40) | none (best -0.40) | | | | |
| coherence weight | w 0.25 | +0.01 | +0.02 | 0.00 | 0.00 |

What this says:

- **Lexical tie-break.** The chosen gap gains less on testa than one seed sd. It helps testb and Reuters128, but not KORE50: at gap 1 it fixes 2 KORE50 mentions and breaks 3. Most KORE50 ranking misses lose by more than 1 point of score (23 of 34), and in 16 of the 34 the gold and the prediction share equally many words with the document.
- **PageRank tie-break.** It loses on testa at every gap and is not chosen. It is the only rule that helps KORE50 (+1.4 to +1.9 pt), and it does so by breaking AIDA: 105 testb mentions wrong for 39 fixed at gap 1.
- **Coherence weight.** It moves nothing on any corpus.

### Examples

No candidate, all 14 KORE50 cases. Columns:

- Pool: number of candidates generated.
- Deg rank: the gold's rank by in-degree among the entities whose labels hold every mention token.
- Top prior: the mention's best p(e|m).

| doc | surface | kind | gold | predicted | pool | deg rank / of | top prior |
|---|---|---|---|---|---|---|---|
| BUS02 | Steve | first_name | Steve Ballmer | Steve Wozniak | 39 | 463 / 4941 | 0.22 |
| BUS04 | Steve | first_name | Steve Jobs | Steve Wozniak | 39 | 84 / 4941 | 0.22 |
| BUS07 | Sam | first_name | Sam Zell | Sam Walton | 39 | 460 / 3558 | 0.24 |
| CEL01 | Victoria | first_name | Victoria Beckham | Queen Victoria | 33 | 170 / 5110 | 0.77 |
| CEL04 | Tiger | first_name | Tiger Woods | Tiger, Washington | 34 | 18 / 1438 | 0.72 |
| CEL08 | Heidi | first_name | Heidi Klum | Heidi (novel) | 37 | 11 / 277 | 0.38 |
| MUS01 | Carter | surname | Rubin Carter | Jimmy Carter | 39 | 238 / 1773 | 0.42 |
| MUS04 | Allen | surname | Paul Allen | Allen, Texas | 39 | 83 / 3739 | 0.12 |
| MUS07 | Jones | surname | John Paul Jones (musician) | Mick Jones | 41 | 117 / 6054 | 0.12 |
| MUS09 | Mitchell | surname | Joni Mitchell | Mitchell, South Dakota | 40 | 16 / 2226 | 0.13 |
| POL10 | Kennedy | surname | John P. Kennedy | John F. Kennedy | 37 | 206 / 1574 | 0.42 |
| SPO01 | City | name_part | Manchester City F.C. | city | 36 | 143 / 20332 | 0.52 |
| SPO05 | Mario | first_name | Mario Gomez | Mario Andretti | 36 | 254 / 2129 | 0.54 |
| SPO05 | Munich | name_part | FC Bayern Munich | Munich | 28 | 5 / 536 | 0.95 |

Pruned, all 10 KORE50 cases. s1 rank is the gold's rank under the stage-1 model; prior rank is its rank in p(e|m), "-" when absent.

| doc | surface | kind | gold | predicted | s1 rank / pool | source | prior rank (p) |
|---|---|---|---|---|---|---|---|
| BUS01 | Steve | first_name | Steve Jobs | Steve Wozniak | 12 / 39 | dense | - |
| BUS08 | John | first_name | John Lasseter | Richard Kind | 21 / 39 | dense | - |
| CEL02 | David | first_name | David Beckham | King David | 13 / 41 | prior | 5 (0.019) |
| CEL03 | Tiger | first_name | Tiger Woods | tiger | 18 / 36 | dense | - |
| CEL05 | Eva | first_name | Eva Perón | Eva Franco | 22 / 39 | prior | 6 (0.030) |
| CEL06 | First Lady | name_part | First Lady of Argentina | First Lady of the United States | 16 / 32 | prior | 8 (0.005) |
| CEL10 | Kate | first_name | Kate Perry (Katy Perry) | Kate Austen (fictional) | 19 / 36 | dense | - |
| MUS02 | Harris | surname | Emmylou Harris | Harris (island) | 18 / 37 | dense | - |
| SPO08 | Meijer | surname | Erik Meijer (footballer) | Henny Meijer | 19 / 34 | prior | 5 (0.016) |
| SPO08 | Tivoli | name_part | New Tivoli | Tivoli, New York | 24 / 33 | prior | 15 (0.008) |

Ranking, 12 of the 34. Gap is the prediction's score minus the gold's. Prior, log PageRank and `lex` are given as gold / prediction.

| doc | surface | kind | gold | predicted | gold rank | gap | prior | log PR | lex |
|---|---|---|---|---|---|---|---|---|---|
| BUS03 | Cairo | full | Cairo (operating system) | Cairo | 2 | 2.89 | 0.002 / 0.953 | -1.5 / 6.3 | 17 / 0 |
| BUS06 | Mango | full | Mango (clothing) | mango (fruit) | 3 | 2.55 | 0.069 / 0.786 | -1.5 / 0.1 | 2 / 0 |
| BUS09 | Mars | name_part | Mars bar | Mars (planet) | 3 | 2.47 | 0.004 / 0.791 | -0.9 / 4.9 | 1 / 0 |
| CEL01 | David | first_name | David Beckham | King David | 4 | 1.76 | 0.019 / 0.645 | -0.1 / 2.2 | 0 / 0 |
| CEL09 | Paris | first_name | Paris Hilton | Paris | 3 | 3.31 | 0.000 / 0.976 | 0.4 / 8.0 | 0 / 0 |
| CEL10 | Justin | first_name | Justin Bieber | Justin Tranter | 3 | 1.16 | 0.010 / 0.000 | 1.7 / -0.9 | 0 / 1 |
| MUS03 | Beck | surname | Jeff Beck | Beck (Hansen) | 2 | 1.24 | 0.003 / 0.868 | 0.6 / 1.4 | 4 / 0 |
| MUS05 | Dylan | surname | Bob Dylan | Dylan (album) | 2 | 0.07 | 0.407 / 0.118 | 3.3 / -1.3 | 0 / 2 |
| MUS10 | Eric | first_name | Eric Clapton | Blues Breakers with Eric Clapton | 2 | 0.44 | 0.000 / 0.000 | 2.5 / -1.4 | 2 / 4 |
| POL04 | Meinhof | surname | Ulrike Meinhof | Red Army Faction | 2 | 0.39 | 0.333 / 0.000 | -0.8 / 0.3 | 1 / 3 |
| POL09 | JFK | acronym | John F. Kennedy International Airport | John F. Kennedy | 3 | 2.38 | 0.145 / 0.177 | 1.3 / 5.7 | 0 / 0 |
| SPO04 | England | name_part | England national football team | England | 3 | 2.14 | 0.078 / 0.773 | 3.6 / 9.5 | 0 / 0 |

The other 22 ranking misses are BUS06 Orange, BUS09 Galaxy, CEL02 Victoria, CEL03 Elin, CEL08 Vegas, MUS05 Santana, MUS06 Cash, MUS06 American Recordings, MUS08 Baez, MUS09 Isle of Wight festival, MUS09 Davis, MUS09 Chicago, POL02 Euro, POL03 Hiroshima, POL04 Baader, POL06 Armstrong, POL07 Erich, POL08 Macedonia, SPO04 Müller, SPO06 Haug, SPO06 Red Bull and SPO09 Aachen. `report --examples kore50` prints all 58 misses.

For contrast, a testb sample (`random.Random(0)`, 3 per bucket, from `report`):

- No candidate: "Hay" (Chris Hay), "Whelan" (Noel Whelan), "Harris" (Chris Harris, cricketer).
- Pruned: "PACIFIC" (Pacific Division (NHL)), "World Cup" (FIS Freestyle Skiing World Cup), "Fraser" (Fraser, Australian Capital Territory).
- Ranking: "Stephenville" (the airport, predicted as the town), "post-Communist" (Post-Communism), "RTRS" (Radiotelevision of Bosnia-Herzegovina).

## Fixes and their upper bounds

Recall bounds count golds that would *enter the pool or reach the ranker*. They are not accuracy gains: a gold that reaches the ranker on KORE50 is linked 71% of the time (83 of 117). The bounds also overlap: the 5 pruned dense-only golds count toward both the prune bound and the alias bound.

| fix | bucket | KORE50 ceiling | measured (exploratory unless chosen on testa) |
|---|---|---|---|
| stage-1 prune (larger `prune_k`, or a stage-1 model that keeps dense-only and low-prior candidates) | recall | 10 golds reach the ranker (7.1 pt of recall) | `prune_k` 30 with the unchanged ranker: KORE50 +2.84, testa -0.06, testb -0.02. Not chosen (testa ≤ 0); needs a ranker trained on longer lists |
| anchor aliases (#4 as a source of first-name and surname anchors) | recall | 19 golds enter the pool: 14 with no anchor entry, plus 5 pruned dense-only golds that overlap the prune bound | not measured; all 68 testb and 58 Reuters128 no-candidate golds also lack an anchor entry |
| #43 lexical context | ranking | the simulated tie-break is the measurement | chosen on testa (gap 1, +0.24, within seed noise): testb +0.69, Reuters128 +1.35, KORE50 -0.24 (2 fixed, 3 broken) |
| #40 PageRank tie-break | ranking | KORE50 +1.89 at gap 1 | testa negative at every gap, so not chosen; testb -1.54 at gap 1 |
| coherence weight | ranking | KORE50 0.00 at w ≤ 0.5 | chosen w 0.25: about 0 everywhere |
| `partial_names_k` | recall | 6 golds within in-degree rank 100 | testa -0.11 to -0.32; KORE50 -0.71 to +0.71 |
| larger `dense_k` | recall | 8 golds enter the pool at k = 100, none survive the prune | testa -0.15 to -0.23 |
| #41 acronym and stem rules | recall | 0: no KORE50 no-candidate surface is all capitals; the one ending in "s" is the surname "Jones" | not run |
| `search_limit` 1000 | recall | 0 | 0 on all four corpora |
| coreference (`coref`, off in D) | recall | 0: no KORE50 miss has a longer mention in the same document | 28 testb, 21 testa and 40 Reuters128 misses have one |

None of these is a clear KORE50 win that also holds on testa.

- The recall route with a ceiling worth chasing is the prune. Its measured gain on KORE50 comes from a ranker that never saw lists longer than 10, so it needs a retrained ranker and a testa choice.
- The other recall route is aliases for bare names. It is not measured.
- The one ranking rule chosen on testa, lexical overlap, helps AIDA and Reuters but not KORE50.

## Guessed (not measured)

- The alias ceiling assumes that Wikipedia anchors such as "Steve" → Steve Jobs exist in enough number to put the gold in the prior's top 30. The KB's `pem` table comes from the same kind of anchors and holds none of these 14 pairs, so a larger anchor source would have to supply them.
- The simulated rules are post-hoc re-rankings with the existing scores. A ranker retrained with a lexical (#43) or PageRank column could combine them differently, so the effect could be smaller or larger. The `lex` count is a bag of description words, a rough stand-in for #43's BM25 over description and neighbour labels.
- The whatif rows would change with retraining, most of all for `prune_k`.
