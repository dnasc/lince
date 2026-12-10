# Error split: config D on KORE50 (recall vs ranking), with AIDA testb for comparison

Question (#73): when config D gets a KORE50 mention wrong, did the gold never reach the
ranker (recall miss), or did the ranker see it and put another candidate first (ranking miss)?
Which cheap fixes do the buckets point to, and how many mentions could each one flip? Answer:
of 58 misses (141 in-KB mentions, seed 0), 24 are recall misses (14 with no candidate, 10 cut by
the stage-1 prune) and 34 are ranking misses. On testb, recall misses are 95 of 448. KORE50
differs from AIDA in its mention kinds: 69 of 141 mentions are a bare first name or surname
(testb: 295 of 4420), and they account for 38 of the 58 misses. The best cheap bounds are the
prune (10 mentions), lexical context #43 (10), and anchor aliases for bare names (19, not
measured). A PageRank tie-break (#40), a higher coherence weight, partial names, a larger
`dense_k` and acronym rules (#41) each break more on AIDA than they could fix on KORE50.
Status: done, no training. Date 2026-12-09 (commit `6859204`).

## Setup

- Model: config D, `data/kb/ranker_combo_D_s0.cbm` (stage-1 `data/kb/prune_potion.cbm`,
  `prune_k` 10, `prior_k` 30, `dense_k` 10, `dense_gate` 0.9, `partial_names_k` 0, `coref` off,
  graph mode `fast`). The seed 1 and 2 cards (`_s1`, `_s2`) are scored on the same features
  as a seed check.
- Corpora: KORE50 has 144 mentions, 141 of them with a gold in the KB. The three out-of-KB
  golds are Carlos Leon, Hurricane (song) and Sony Music Entertainment. AIDA testb (4420
  in-KB) is the comparison; testa (4695) and Reuters128 (619) are the "must hold" checks.
- Script: `bench/error_split.py` (committed with this report). `collect` loads the KB once and
  runs the stages of `Disambiguator.run` one at a time, so it sees the pool before pruning.
  `report` builds the tables without the KB. `whatif` re-runs candidate settings with the
  unchanged stage-1 and ranker models.

```
uv run python bench/error_split.py collect --corpora kore50,testb,testa,reuters128 \
    --models data/kb/ranker_combo_D_s0.cbm,data/kb/ranker_combo_D_s1.cbm,data/kb/ranker_combo_D_s2.cbm
uv run python bench/error_split.py report .tmp/error_split --corpus kore50   # or testb, testa, reuters128
uv run python bench/error_split.py whatif --model data/kb/ranker_combo_D_s0.cbm \
    --corpora kore50,testb,testa,reuters128 \
    --variants '{};{"prune_k": 20};{"prune_k": 30};{"dense_k": 20};{"dense_k": 50};{"dense_k": 100};{"dense_gate": 1.01};{"partial_names_k": 10};{"partial_names_k": 50};{"partial_names_k": 100};{"search_limit": 1000};{"dense_k": 50, "prune_k": 30}'
```

Sanity checks: the collector's predictions equal `Disambiguator.run` on every mention of the
four corpora (0 mismatches). The correct counts equal `bench/results/combo/eval.json` for D@0:
KORE50 83/141, testb 3972/4420, testa 4313/4695, Reuters128 493/619. `collect` takes 39 s for
the four corpora, KB load included; `whatif` takes 8 min for 12 variants.

Definitions. *No candidate*: the gold is not in the candidate pool (exact, fuzzy, prior,
dense). *Pruned*: the gold is in the pool but outside the stage-1 model's top 10. *Ranking*: the
gold is among the 10 the ranker scored but is not first. recall@k counts the gold within the
first k of an order made of the ranker's ranking followed by the pruned candidates in stage-1
order. So @1 is accuracy and @all is pool recall.

## Measured

### The split

| corpus | in-KB | correct | no candidate | pruned | ranking | recall misses / all misses |
|---|---|---|---|---|---|---|
| KORE50, seed 0 | 141 | 83 | 14 | 10 | 34 | 24/58 (41%) |
| KORE50, seed 1 | 141 | 80 | 14 | 10 | 37 | 24/61 |
| KORE50, seed 2 | 141 | 82 | 14 | 10 | 35 | 24/59 |
| testb, seed 0 | 4420 | 3972 | 68 | 27 | 353 | 95/448 (21%) |
| testa, seed 0 | 4695 | 4313 | 42 | 10 | 330 | 52/382 (14%) |
| Reuters128, seed 0 | 619 | 493 | 58 | 8 | 60 | 66/126 (52%) |

The recall side does not depend on the ranker seed. On KORE50, 31 of the 34 ranking misses are
wrong under all three seeds, and 78 mentions are right under all three.

| recall@k | KORE50 | testb | testa | Reuters128 |
|---|---|---|---|---|
| @1 | 83 (0.589) | 3972 (0.899) | 4313 (0.919) | 493 (0.796) |
| @5 | 116 (0.823) | 4317 (0.977) | 4641 (0.988) | 544 (0.879) |
| @10 | 117 (0.830) | 4325 (0.979) | 4643 (0.989) | 553 (0.893) |
| @50 | 127 (0.901) | 4352 (0.985) | 4653 (0.991) | 561 (0.906) |
| @all | 127 (0.901) | 4352 (0.985) | 4653 (0.991) | 561 (0.906) |

The gold's final rank among the ≤10 scored candidates in ranking misses: on KORE50 {2: 16, 3: 9,
4: 7, 5: 1, 9: 1}; on testb {2: 268, 3: 57, 4: 16, 5: 4, 6: 4, 7: 1, 8: 3}. The 10 KORE50 golds
cut by the prune had stage-1 ranks 12 to 24. The 27 on testb had ranks 11 to 39.

### By mention kind

The kind comes from comparing the surface with the gold's title (Wikipedia title for AIDA,
DBpedia name for KORE50 and Reuters, parenthetical stripped). The kinds are:

- `full`: the surface covers the title.
- `acronym`: all capitals, 2 to 6 letters.
- `first_name` / `surname`: one token equal to the first / last token of a person's title.
  Person means coarse type PER, or "born" in the description.
- `name_part`: any other subset of the title ("Apple" for Apple Inc., "Munich" for FC Bayern
  Munich).
- `alias`: anything else ("Gunners", "Second World War", "Stefani" for Lady Gaga).

Hand check: all 141 KORE50 in-KB mentions were read against their kind, and one is wrong.
"Onassis" (Jacqueline Kennedy Onassis: coarse type NONE, no "born" in the description) is
counted as `name_part` instead of `surname`. "EMP" (EMP Museum) is really a name part but is
counted as `acronym`, which does no harm because it is acronym-shaped. testb was not
hand-checked. Its `alias` bucket also holds metonymy, such as "VANCOUVER" for Memphis
Grizzlies (the franchise's former city).

| kind | KORE50 n | correct | no cand | pruned | ranking | testb n | correct | no cand | pruned | ranking |
|---|---|---|---|---|---|---|---|---|---|---|
| first_name | 31 | 11 | 7 | 6 | 7 | 14 | 12 | 1 | 0 | 1 |
| surname | 38 | 20 | 5 | 2 | 11 | 281 | 233 | 23 | 2 | 23 |
| full | 33 | 24 | 0 | 0 | 9 | 1888 | 1831 | 3 | 0 | 54 |
| name_part | 28 | 19 | 2 | 2 | 5 | 1268 | 1030 | 21 | 24 | 193 |
| alias | 8 | 7 | 0 | 0 | 1 | 694 | 610 | 17 | 1 | 66 |
| acronym | 3 | 2 | 0 | 0 | 1 | 275 | 256 | 3 | 0 | 16 |

This is where the corpora differ. First names are 22% of KORE50 and 0.3% of testb, and
config D links them correctly 11 times in 31. They cause 13 of the 24 KORE50 recall misses.
Surnames are linked correctly in 20 of 38 on KORE50, against 233 of 281 on testb, and 11 of the
18 KORE50 surname misses are ranking misses. Full names (24/33) are also below testb (1831/1888),
because KORE50 picks the less common sense of common words ("Cairo" the operating system,
"Mango" the retailer).

### By candidate source of the gold (KORE50, gold in the pool)

| sources of the gold | n | correct | pruned | ranking |
|---|---|---|---|---|
| dense+prior | 49 | 33 | 0 | 16 |
| prior | 27 | 11 | 5 | 11 |
| dense+exact+prior | 23 | 20 | 0 | 3 |
| exact+prior | 17 | 17 | 0 | 0 |
| dense | 10 | 2 | 5 | 3 |
| dense+fuzzy+prior | 1 | 0 | 0 | 1 |

The `partial` and `coref` sources never fire, because both are off in D (`partial_names_k` 0,
`coref` false). When dense retrieval is the only source of the gold, the gold is pruned in 5
of 10 cases: it has no prior, and the stage-1 model leans on the prior. When the exact label
search finds the gold, it is linked correctly in 37 of 40 cases. On testb, `exact+prior` golds
are linked correctly 2086 times in 2114, and `prior`-only golds 651 times in 877.

### Recall misses: what would have found the gold

For each gold with no candidate, `collect` checks whether another rule could have produced it:

| probe | KORE50 (14) | testb (68) | Reuters128 (58) |
|---|---|---|---|
| exact label match at any rank (the `search_limit` cap removed it) | 0 | 1 | 3 |
| in the anchor prior under the surface or label, rank > 30 | 0 | 0 | 0 |
| not in the anchor prior at all | 14 | 68 | 58 |
| has a label containing every mention token | 14 | 41 | 2 |
| ... rank by in-degree among those ≤ 10 / 50 / 100 / 1000 | 1 / 4 / 6 / 14 | 6 / 22 / 24 / 40 | 1 / 2 / 2 / 2 |
| acronym-shaped surface | 0 | 3 | 3 |

On KORE50, every recall miss with no candidate is a name whose anchor statistics never point
at the gold. "Steve" has no prior mass on Steve Jobs or Steve Ballmer, and "Heidi" none on
Heidi Klum. All 14 golds are in the dense pool (labels with every mention token, top 5000 by
in-degree). But for a one-word mention, the dense similarity between the sentence and 4941
Steves does not put the right one in the top 10. On Reuters128 the profile is different: only
2 of 58 golds even share the mention's tokens.

The table below re-runs candidate settings with the unchanged D models. There is no
retraining, so the ranker sees candidate lists it was not trained on.

| variant | KORE50 pool / kept / correct | KORE50 pool size | testb correct | testa correct | Reuters128 correct |
|---|---|---|---|---|---|
| D (base) | 127 / 117 / 83 | 28.3 | 3972 | 4313 | 493 |
| `prune_k` 20 | 127 / 124 / 86 | 28.3 | 3976 | 4302 | 494 |
| `prune_k` 30 | 127 / 127 / 87 | 28.3 | 3971 | 4310 | 493 |
| `dense_k` 20 | 129 / 117 / 85 | 35.1 | 3969 | 4306 | 495 |
| `dense_k` 50 | 131 / 117 / 85 | 54.6 | 3969 | 4306 | 493 |
| `dense_k` 100 | 135 / 116 / 84 | 86.1 | 3967 | 4302 | 493 |
| `dense_gate` 1.01 (dense for every mention) | 128 / 118 / 84 | 29.4 | 3961 | 4294 | 490 |
| `partial_names_k` 10 | 128 / 116 / 82 | 33.9 | 3969 | 4298 | 490 |
| `partial_names_k` 50 | 131 / 117 / 83 | 62.8 | 3958 | 4306 | 490 |
| `partial_names_k` 100 | 133 / 117 / 84 | 99.5 | 3952 | 4308 | 491 |
| `search_limit` 1000 | 127 / 117 / 83 | 28.3 | 3972 | 4313 | 493 |
| `dense_k` 50 + `prune_k` 30 | 131 / 124 / 88 | 54.6 | 3969 | 4297 | 493 |

Golds added by more dense or partial-name candidates do not get past the prune: KORE50 "kept"
stays at 116-118. A larger `prune_k` does hand the ranker all 10 pruned golds (kept 127), but
the ranker, trained on lists of 10, links only 4 more. On testa, `prune_k` 20 costs 11
mentions.

### Ranking misses: what separates gold and prediction

The table compares D's ranker inputs for the gold and for the predicted entity, on the KORE50
ranking misses and on the same comparison for testb and testa. "Break risk" counts correct
mentions where the runner-up beats the gold on the same signal. A rule built on that signal
would flip those mentions the wrong way.

| signal | KORE50 misses (34) | testb misses (353) | testb break risk | testa misses (330) | testa break risk |
|---|---|---|---|---|---|
| prediction has the higher prior | 21 | 260 | | 262 | |
| prediction has the higher PageRank | 23 | 250 | | 229 | |
| score gap < 0.5 | 6 | 66 | 68 | | 94 |
| score gap < 1 | 11 | 136 | 167 | | 204 |
| gold PageRank higher, gap < 0.5 | 3 | 21 | 46 | 19 | 59 |
| gold PageRank higher, gap < 1 | 6 | 43 | 103 | 35 | 123 |
| gold higher on `kge_coh` | 11 | 197 | | | |
| gold higher on `gnn_coh` | 12 | 202 | | | |
| gold higher on `ppr` | 17 | 93 | | | |
| gold higher on `kge_coh`, `gnn_coh` and `ppr` | 3 | 28 | 78 | 17 | 149 |
| gold higher on `dense_sim` | 16 | 202 | | | |
| gold description shares more words with the document | 10 | 190 | | 172 | |
| ... and gap < 1 | 2 | 81 | 42 | 74 | 64 |

Break risk on KORE50 for the same rows: 3 for PageRank (gap < 1), 5 for the three coherence
columns, and 2 for lexical (gap < 1). Reuters128, with 60 ranking misses: a PageRank rule at
gap < 1 fixes 13 and breaks 17, coherence fixes 6 and breaks 17, and a lexical rule at gap < 1
fixes 17 and breaks 9.

The typical KORE50 ranking miss is a popular reading winning: Cairo the city over Cairo the
operating system, the mango fruit over the Mango retailer, the planet Mars over the Mars bar,
the city of Paris over Paris Hilton, the country England over the football team. The gold
has the lower prior in 21 of 34 and the lower PageRank in 23 of 34. The deciding words
("Microsoft", "chocolate", "Bieber") are in the sentence. But D's only context signal,
`dense_sim` (a static-embedding similarity), favours the gold in just 16 of 34.

### Examples

No candidate (all 14 KORE50 cases). Pool: number of candidates generated. Deg rank: the
gold's rank by in-degree among the entities whose labels contain every mention token (the
order that `partial_names_k` and the dense pool use). Top prior: the mention's best p(e|m).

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

Pruned (all 10). s1 rank: the gold's rank under the stage-1 model. Prior rank: its rank in
p(e|m), or "-" when it has none.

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

Ranking (12 of the 34). Gap: the prediction's ranker score minus the gold's. Prior, log
PageRank and lexical overlap are given as gold / prediction.

| doc | surface | kind | gold | predicted | gold rank | gap | prior | log PR | lexical |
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
| POL09 | JFK | acronym | John F. Kennedy International Airport | John F. Kennedy | 3 | 2.38 | 0.146 / 0.177 | 1.3 / 5.7 | 0 / 0 |
| SPO04 | England | name_part | England national football team | England | 3 | 2.14 | 0.078 / 0.773 | 3.6 / 9.5 | 0 / 0 |

The other 22 ranking misses: Orange, Galaxy, Victoria, Elin, Vegas, Santana, Cash, American
Recordings, Baez, Isle of Wight festival, Davis, Chicago, Euro, Hiroshima, Baader, Armstrong,
Erich, Macedonia, Müller, Haug, Red Bull and Aachen (the records hold the same columns).

For contrast, a random sample of testb misses (seed 0). No candidate: "VANCOUVER" (Memphis
Grizzlies), "WASHINGTON" (Washington Capitals), "Christian" (Catholic Church). Pruned: "PACIFIC"
(Pacific Division (NHL)), "World Cup" (Rugby World Cup), "SAN DIEGO" (San Diego Chargers).
Ranking: "EDMONTON" (Edmonton Oilers, predicted as the city), "Bode" (Marco Bode, predicted as
Jörg Bode), "Hartford" (Hartford Whalers). AIDA's misses are mostly sports metonymy. KORE50's
are bare personal names and the less popular senses of common words.

## Fixes and their upper bounds

The upper bound is the number of KORE50 misses a fix could reach if it worked perfectly on
them. Each fix also has to hold on testa, testb and Reuters128; the last column shows what the
measurements above say about that.

| fix | bucket | KORE50 upper bound (mentions) | evidence on KORE50 | testa / testb / Reuters128 |
|---|---|---|---|---|
| stage-1 prune: larger `prune_k`, or a stage-1 model that keeps dense-only and low-prior candidates | recall (pruned) | 10 | `prune_k` 30 keeps all 10; without retraining the ranker links +4 (83 → 87) | -3 / -1 / 0 at `prune_k` 30; -11 / +4 / +1 at 20. Needs a ranker trained on longer lists |
| anchor aliases (#4 as an alias source: first-name and surname anchors) | recall (no candidate, plus pruned without prior) | 19 (14 with no anchor entry, 5 pruned dense-only golds without prior) | none of the 14 has any anchor entry today | testb 68 and Reuters128 58 no-candidate golds also have no anchor entry; not measured |
| #43 lexical context (description vs document words) | ranking | 10 (2 within a score gap of 1) | gold shares more description words in 10 of 34 (Cairo 17 / 0, Beck 4 / 0); break risk 2 | the only ranking signal that fixes more than it breaks at gap < 1: testa 74 vs 64, testb 81 vs 42, Reuters128 17 vs 9 |
| `partial_names_k` | recall | 6 at k = 100 (1 at 10, 4 at 50) | pool +1 / +4 / +6; kept unchanged; correct 82 / 83 / 84 | at k = 10 / 50 / 100: testa -15 / -7 / -5; testb -3 / -14 / -20; Reuters128 -3 / -3 / -2 |
| larger `dense_k` (not on the issue's list; the dense pool holds all 14 golds) | recall | 8 at k = 100 (2 at 20, 4 at 50) | pool +2 / +4 / +8; kept 117 / 117 / 116; correct +2 / +2 / +1 | at k = 20 / 50 / 100: testa -7 / -7 / -11; testb -3 / -3 / -5; Reuters128 +2 / 0 / 0 |
| coherence weight (`kge_coh`, `gnn_coh`, `ppr`) | ranking | 3 when all three favour the gold (11-17 for one column) | break risk 5 | breaks more than it fixes: testa 17 vs 149, testb 28 vs 78, Reuters128 6 vs 17 |
| #40 PageRank tie-break | ranking | 6 at gap < 1, 3 at gap < 0.5 | the prediction has the higher PageRank in 23 of 34; break risk 3 | breaks more than it fixes (gap < 1): testa 35 vs 123, testb 43 vs 103, Reuters128 13 vs 17. PageRank is already a D feature (`log_pagerank`, `pagerank_rank`) |
| #41 acronym and stem rules | recall | 0 | no no-candidate gold is acronym-shaped or inflected; the 3 acronyms are 2 correct and 1 ranking miss (JFK) | 3 acronym-shaped no-candidate golds on testb, 3 on Reuters128 |
| `search_limit` 1000 | recall | 0 | no change | no change |
| coreference (`coref`, off in D) | recall | 0 | no KORE50 miss has a longer mention in the same document | 28 testb misses have one |

Top three by bound and by the evidence on the other corpora: the prune (10), lexical context
#43 (10, and the only ranking signal that holds up on AIDA and Reuters), and first-name /
surname anchor aliases (19, the only route to the 14 golds with no candidate, but unmeasured).
Each KORE50 mention is 0.71 points.

## Guessed (not measured)

- The anchor-alias bound assumes that Wikipedia anchors such as "Steve" → Steve Jobs exist in
  enough number to put the gold in the prior's top 30. The KB's `pem` table comes from the
  same kind of anchors and holds none of these 14 pairs, so a larger anchor source would have
  to supply them. Not checked.
- The lexical and coherence counts look at one feature at a time. A retrained ranker combines
  them, so the realised gain could be below the bound (the signal overlaps with what D already
  uses) or above it (interactions). The lexical overlap here is a bag of description words
  against the document, a rough stand-in for #43's BM25 over description and neighbour labels.
- The `whatif` rows score candidate settings with models trained on D's candidates. Retraining
  on each setting would change the numbers, most likely for `prune_k`, where the ranker meets
  three times longer lists than in training.
- KORE50 seed noise is 1-2 points (docs/experiments.md), so on KORE50 alone a fix worth fewer
  than 3 mentions cannot be told apart from a seed change.
