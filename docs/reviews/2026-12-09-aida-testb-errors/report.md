# Error analysis: AIDA-CoNLL testb (ranker_p10_fast, Rust engine)

Superseded for config D by [2026-12-16-config-d-errors](../2026-12-16-config-d-errors/report.md),
which recomputes the categories and the confidence tables with committed code, on testa, KORE50
and Reuters-128.

Question: which errors does the two-stage ranker make on AIDA testb, and how many points would
fixing each kind buy? Answer: place-vs-team metonymy (43.5% of errors, up to +5.7 pt) and popular
wrong readings (19%) dominate; missing or pruned candidates are 16%. Status: done; the model it
analyses (0.869) is superseded by config D (`experiments/ablation_d/results.md`, 90.11 testb).
Date 2026-12-08 (commit `5984679`; moved here from `bench/results/error_analysis_testb.md`).

Not reproducible: the scripts and the sample named below lived in the ignored `.tmp/` directory
and were never committed. The numbers are a record, not something a reader can rerun.

In-KB mentions 4420, errors 579, accuracy 0.8690 (matches bench/results/aida_testb_wd5m_ranker_p10_fast.json). Scripts: .tmp/erroranalysis/{collect,analyze}.py. Candidates = the post-prune list (<=10/mention) the ranker scored; "pruned" = gold was in the stage-1 pool but cut by prune_k=10.

## 1. Error categories (heuristic, first match wins in the order shown)

| category | errors | % of errors | max acc gain if fully fixed |
|---|---|---|---|
| a_nocand | 68 | 11.7% | +1.54 pt |
| a_pruned | 27 | 4.7% | +0.61 pt |
| b_coref | 13 | 2.2% | +0.29 pt |
| c_metonymy_place_vs_team | 252 | 43.5% | +5.70 pt |
| c3_team_vs_other_team | 79 | 13.6% | +1.79 pt |
| e_type | 9 | 1.6% | +0.20 pt |
| f_neardup | 2 | 0.3% | +0.05 pt |
| d_popular | 110 | 19.0% | +2.49 pt |
| g_other | 19 | 3.3% | +0.43 pt |
| total | 579 | 100% | +13.10 pt |

Definitions: a_nocand = gold not generated at all; a_pruned = in the 30-prior/dense pool but dropped by the stage-1 pruner (top-10); b_coref = an earlier, longer mention in the same doc whose *prediction* equals the gold and contains this surface tokens; c = place vs sports team/national team (gold and predicted coarse types LOC vs ORG, or description matches team/football/cricket...); c3 = both gold and predicted are teams (wrong team of same city, e.g. DENVER Nuggets vs Rockies); e = NER tag coarse type equals gold coarse type but predicted has a different one; f = same/containing label and same coarse type (near duplicate); d = predicted has >=2x prior or +1 log in-degree over gold; g = rest. Manual inspection of a 150-error random sample (.tmp/erroranalysis/sample150.txt) showed the heuristics are roughly right but noisy: many d/g are really sports-team or place-vs-sub-entity confusions (Newfoundland island vs province; Mantua city vs province), and about 10-15% of the sample are gold-annotation oddities (Aung San vs Aung San Suu Kyi, Vatican vs Holy See, World Cup 1998 vs generic World Cup, David Wilson vs Dave Wilson rugby); these are not fixable.

### Extra signals

- a_nocand/a_pruned: gold has no graph degree (deg==0) in 44/95; candidate recall after pruning 0.9785. Pruned golds: 27 -> raising prune_k or a better pruner would recover at most +0.61 pt.
- Errors where a longer earlier mention has the same gold (gold-coref exists): 14 (2.4%); of those the longer mention itself was predicted right in 14, and gold in candidates of the short one in 13.
- Errors with any earlier longer containing mention: 36; of them long mention correct 22.
- Errors whose gold/pred is a sports team (desc regex), tag ORG/LOC: 331 total in c; docs with most errors: 1383:41, 1189:34, 1385:27, 1163:26, 1190:25, 1186:20, 1178:16, 1168:15 (sports result tables).
- Predicted vs gold when gold is a candidate (n=484): gold rank distribution {2: 315, 3: 79, 4: 47, 5: 17, 6: 11, 7: 9, 8: 3, 9: 3}; median score margin pred-gold 2.97.

- Prior of predicted > prior of gold in 85.3% of errors with gold in candidates; gold prior==0 in 2.9%.

## 2. Coreference rule simulation (propagate prediction of the longest earlier mention whose tokens contain this mention tokens, if that entity is among this mention candidates)

| variant | split | mentions changed | fixes | breaks | net | net acc pt |
|---|---|---|---|---|---|---|
| all tags | testb | 58 | 13 | 43 | -30 | -0.68 |
| all tags | testa | 82 | 7 | 72 | -65 | -1.38 |
| PER only | testb | 9 | 7 | 1 | +6 | +0.14 |
| PER only | testa | 3 | 0 | 1 | -1 | -0.02 |
| PER+ORG | testb | 11 | 8 | 2 | +6 | +0.14 |
| PER+ORG | testa | 4 | 0 | 2 | -2 | -0.04 |
| PER, only if own conf<0 | testb | 4 | 2 | 1 | +1 | +0.02 |
| PER, only if own conf<0 | testa | 3 | 0 | 1 | -1 | -0.02 |
| all, only if own conf<0 | testb | 9 | 2 | 5 | -3 | -0.07 |
| all, only if own conf<0 | testa | 5 | 1 | 2 | -1 | -0.02 |
| all, own conf<1 | testb | 16 | 6 | 8 | -2 | -0.05 |
| all, own conf<1 | testa | 19 | 6 | 10 | -4 | -0.09 |

## 3. Calibration of the top score (raw ranker logit of the predicted entity; in-KB mentions)

| decile | score range | n | accuracy | errors |
|---|---|---|---|---|
| 1 | [-5.98, -0.73] | 442 | 0.509 | 217 |
| 2 | [-0.73, 0.69] | 442 | 0.731 | 119 |
| 3 | [0.69, 1.44] | 442 | 0.819 | 80 |
| 4 | [1.44, 2.00] | 442 | 0.864 | 60 |
| 5 | [2.00, 2.49] | 442 | 0.912 | 39 |
| 6 | [2.49, 2.90] | 442 | 0.950 | 22 |
| 7 | [2.90, 3.37] | 442 | 0.943 | 25 |
| 8 | [3.37, 3.89] | 442 | 0.980 | 9 |
| 9 | [3.89, 4.65] | 442 | 0.991 | 4 |
| 10 | [4.65, 7.37] | 442 | 0.991 | 4 |

Cumulative: if only mentions with top score below threshold t were sent to a second stage (reranker):

| t | % mentions below | acc of those | errors captured | % of all errors | acc of the rest |
|---|---|---|---|---|---|
| -2 | 3.3% | 0.347 | 94 | 16.2% | 0.887 |
| -1 | 8.3% | 0.490 | 186 | 32.1% | 0.903 |
| 0 | 14.7% | 0.573 | 277 | 47.8% | 0.920 |
| 0.5 | 18.2% | 0.607 | 317 | 54.7% | 0.928 |
| 1 | 23.7% | 0.645 | 372 | 64.2% | 0.939 |
| 1.5 | 31.1% | 0.692 | 424 | 73.2% | 0.949 |
| 2 | 40.0% | 0.731 | 476 | 82.2% | 0.961 |
| 3 | 62.1% | 0.802 | 545 | 94.1% | 0.980 |

Margin (top1 - top2 score) as alternative confidence:

| margin < | % mentions | acc | % of all errors |
|---|---|---|---|
| 0.25 | 1.6% | 0.403 | 7.4% |
| 0.5 | 3.5% | 0.394 | 16.2% |
| 1 | 6.9% | 0.425 | 30.4% |
| 2 | 12.7% | 0.494 | 49.1% |
| 3 | 17.9% | 0.537 | 63.0% |

Note: mean sigmoid(top score)=0.802 vs accuracy 0.869; score is a raw margin-style logit, not a probability. Single-candidate mentions (n=782) included.

## 4. Accuracy by NER tag (testb)

| tag | n | acc | errors | share of errors |
|---|---|---|---|---|
| PER | 992 | 0.932 | 67 | 11.6% |
| LOC | 1555 | 0.847 | 238 | 41.1% |
| ORG | 1338 | 0.867 | 178 | 30.7% |
| MISC | 535 | 0.821 | 96 | 16.6% |

## 5. Accuracy by gold frequency in AIDA train mentions

| train count of gold | n | acc | errors |
|---|---|---|---|
| 0 (unseen) | 1820 | 0.753 | 449 |
| 1-4 | 708 | 0.914 | 61 |
| 5-19 | 718 | 0.962 | 27 |
| 20-99 | 621 | 0.947 | 33 |
| 100+ | 553 | 0.984 | 9 |

Also by gold in-degree: 
| gold degree | n | acc |
|---|---|---|
| 0-0 | 651 | 0.860 |
| 1-20 | 813 | 0.847 |
| 21-200 | 415 | 0.773 |
| 201-2000 | 1233 | 0.796 |
| 2001-1000000000 | 1308 | 0.985 |

## 6. Representative examples

| # | cat | doc | surface | tag | gold | pred | gold rank | conf | prior g/p | long earlier mention |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | a_nocand | 1178 | Moody | PER | Q3537597 Tom Moody (Thomas Masson Moody (born 2 October 1965), known as Tom Mood) | Q675585 Moody's Corp (Moody's Corporation, often referred to as Moody's, is an Ame) | None | -2.49 | -/0.047 |  |
| 2 | a_nocand | 1168 | Harris | PER | Q5106801 CZ Harris (Chris Zinzan Harris (born 20 November 1969) is a former New ) | Q2596210 Carl Harris (Carl Stephen Harris (born 3 November 1956 in Neath) is a Wel) | None | -1.49 | -/0.500 |  |
| 3 | a_pruned | 1186 | PACIFIC | LOC | Q834546 Pacific Division (NHL) (The National Hockey League's Pacific Division was formed in ) | Q98 East Pacific (The Pacific Ocean is the largest and deepest of Earth's ocea) | None | -0.76 | -/0.774 |  |
| 4 | a_pruned | 1165 | Syrian | MISC | Q272097 Syria national football team (The Syria national football team (Arabic: منتخب سوريا لكرة ا) | Q858 Administrative divisions of Syria (Syria (Arabic: سوريا‎, romanized: Sūriyā), officially the Sy) | None | 1.87 | -/0.033 |  |
| 5 | b_coref | 1322 | European | MISC | Q458 (EU) (The European Union (EU) is a political and economic union of) | Q46 Boundaries of Europe (Europe is a continent located entirely in the Northern Hemis) | 2 | 0.57 | 0.995/0.158 | European Union (ok) |
| 6 | b_coref | 1393 | Ireland | LOC | Q163547 Boys In Green (The Republic of Ireland national football team (Irish: Foire) | Q22890 Airlan (Ireland ( (listen); Irish: Éire [ˈeːɾʲə] (listen); Ulster-Sc) | 2 | 0.76 | 0.827/0.792 | Republic of Ireland (ok) |
| 7 | b_coref | 1393 | Ireland | LOC | Q163547 Boys In Green (The Republic of Ireland national football team (Irish: Foire) | Q22890 Airlan (Ireland ( (listen); Irish: Éire [ˈeːɾʲə] (listen); Ulster-Sc) | 2 | 0.90 | 0.827/0.792 | Republic of Ireland (ok) |
| 8 | c_metonymy_place_vs_team | 1356 | South African | MISC | Q1423651 South Africa cricket team (The South African national cricket team also known as Protea) | Q258 Afrique du sud (South Africa, officially the Republic of South Africa (RSA),) | 2 | 2.05 | 0.148/0.575 |  |
| 9 | c_metonymy_place_vs_team | 1186 | TORONTO | ORG | Q172 Accordion City (Toronto is the provincial capital of Ontario and the most po) | Q203384 Leafs (The Toronto Maple Leaf Hockey Club, commonly referred to as ) | 2 | -1.16 | 0.971/0.002 |  |
| 10 | c_metonymy_place_vs_team | 1382 | South Korea | LOC | Q543842 Korea Republic National Football Team (The Korea Republic national football team (Korean: 대한민국 축구 국) | Q884 Corea Republic (South Korea (Korean: 한국;  RR: Hanguk or literally 남한;  RR: N) | 2 | 2.04 | 0.045/0.922 |  |
| 11 | c3_team_vs_other_team | 1190 | CINCINNATI | ORG | Q223511 2019 Cincinnati Bengals season (The Cincinnati Bengals are a professional American football ) | Q826751 1881 Cincinnati Red Stockings season (The Cincinnati Reds are an American professional baseball te) | 2 | 0.80 | 0.006/0.006 |  |
| 12 | c3_team_vs_other_team | 1189 | NEW YORK | ORG | Q131364 Knicks (The New York Knickerbockers, more commonly referred to as th) | Q213417 Baby Bombers (The New York Yankees are an American professional baseball t) | 3 | -1.90 | 0.000/0.000 |  |
| 13 | e_type | 1368 | Vieira | PER | Q46347 Patrick Vieira (Patrick Vieira (born 23 June 1976) is a French professional ) | Q7928260 Vieira S.C. (Vieira Sport Clube, commonly known as Vieira, is a Portugues) | 2 | -2.78 | 0.076/0.061 |  |
| 14 | e_type | 1168 | Cairns | PER | Q5106066 Chris Cairns (Christopher Lance Cairns  (born 13 June 1970) is a former Ne) | Q189133 Cairns (Cairns (, locally  (listen))  is a city in the Cairns Region) | 2 | -1.01 | 0.001/0.919 |  |
| 15 | f_neardup | 1317 | Blida | LOC | Q233637 Blida Province (Blida (Arabic: ولاية البليدة‎) is a province (wilaya) in Alg) | Q216990 Blida (Blida (Arabic:  البليدة‎) is a city in Algeria. It is the ca) | 2 | 0.36 | 0.089/0.874 |  |
| 16 | d_popular | 1297 | Newcastle | LOC | Q1425428 City of Newcastle-upon-Tyne (Newcastle upon Tyne (, locally  (listen)), commonly known as) | Q1144835 History of New Castle, Pennsylvania (New Castle is a city in and the county seat of Lawrence Coun) | 2 | -1.95 | 0.000/0.221 |  |
| 17 | d_popular | 1312 | Internet | MISC | Q466 Books/World Wide Web (The World Wide Web (WWW), commonly known as the Web, is an i) | Q75 Books/Internet (The Internet (portmanteau of interconnected network) is the ) | 4 | 0.68 | 0.002/0.972 |  |
| 18 | d_popular | 1351 | World Cup | MISC | Q855631 Biathlon World Cup (The Biathlon World Cup is a top-level biathlon season-long c) | Q19317 @FIFAWorldCup (The FIFA World Cup, often simply called the World Cup, is an) | 6 | -2.94 | 0.015/0.293 | SKIING-WORLD CUP (wrong) |
| 19 | g_other | 1173 | David Wilson | PER | Q3019005 Dave Wilson (rugby union) (David George Wilson (born 9 April 1985) is a rugby union tig) | Q3018168 David Wilson (rugby union, born 1967) (David Wilson (born 4 January 1967) is a former Australian ru) | 2 | -1.21 | 0.034/0.019 |  |
| 20 | g_other | 1366 | McGinlay | PER | Q7143751 Pat McGinlay (Patrick McGinlay (born 30 May 1967) is a Scottish former pro) | Q734664 Brian Mc Ginlay (Brian McGinlay (born 24 August 1945) is a retired football r) | 3 | 0.36 | 0.250/0.250 |  |
| 21 | g_other | 1348 | World Cup | MISC | Q982 2019-20 FIS Alpine Ski World Cup (The FIS Alpine Ski World Cup is the top international circui) | Q19317 @FIFAWorldCup (The FIFA World Cup, often simply called the World Cup, is an) | 7 | -1.60 | 0.187/0.293 | 1993 World Cup (wrong) |

Note: entity labels are alphabetically-first label of the KB (often odd aliases such as "AU" for Australia); the description gives the true identity.
