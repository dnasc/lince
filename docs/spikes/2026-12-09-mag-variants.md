# Spike: can Lince replicate the MAG variants?

Question: which candidate and ranking variants of MAG (Moussallem et al., K-CAP 2017, the
multilingual successor of AGDISTIS) does Lince lack, what did each buy MAG, and is any worth
porting? Answer: `classic` is level with MAG on the three shared corpora; config D is 10 to 34
points above it. No MAG variant is likely to move config D; what MAG still teaches is candidate
recall for `classic` and the multilingual, no-training story. Status: done, desk study (nothing
run). Date 2026-12-09. Issue #37.

## Setup

- Paper: arXiv 1707.05288 (v3), "MAG: A Multilingual, Knowledge-base Agnostic and Deterministic
  Entity Linking Approach". Text read from the PDF.
- Code: github.com/dice-group/AGDISTIS. Tag `v1.0-mag` = commit `d8f6287`; `master` HEAD =
  `effa04b` (both read from the clone's refs). Code claims below were read at HEAD.
  github.com/dice-group/AGDISTIS_DEMO is a web front end that detects the language and forwards
  the request to a per-language AGDISTIS endpoint; it holds no linking logic.
- Benchmark: GERBIL D2KB, strong annotation match, DBpedia as KB (paper section 4.2; the
  prebuilt index the wiki points to is `dbpedia_index_2016-04`). 23 datasets: 17 English, 6
  multilingual (Table 2). Paper settings: trigram threshold σ = 0.87, BFS depth d = 2.
- GERBIL experiment pages saved on 2026-12-09 (the paper's footnotes 16 to 19):

| GERBIL id | annotator | what it is |
|---|---|---|
| 201701230012 | `AG_IMP_NEWSF_CONTEXT_ACR_POPULAR_2016` | Table 2 "MAG + HITS": context, acronyms, popularity |
| 201701220014 | `AG_IMP_NEWSF_CONTEXT_ACR_2016` | the same without popularity (footnote 17) |
| 201701240030 | `AG_NEW_PAGERANK` | PageRank run (footnote 18); its other settings are not on the page |
| 201701270035 | `AG` | Microposts2014-Test with context search off (footnote 19) |
| 201701260017 | the other 11 systems | competitors in Table 2 |

- Reachability, checked 2026-12-09 with `curl`: the prebuilt English index redirects from
  hobbitdata.informatik.uni-leipzig.de to files.dice-research.org and is served
  (`indexdbpedia_en_2016.zip` 2,749,360,123 bytes; `index_bycontext.zip` 35,897,681,694 bytes).
  The per-language demo endpoint `akswnc9.informatik.uni-leipzig.de:8113` did not answer.
- Lince numbers: `classic` from `docs/spikes/2026-12-08-aida-prior-ranker.md` and
  `docs/spikes/2026-12-08-java-equivalent-accuracy.md`; config D from
  `experiments/ablation_d/results.md` (2 seeds, in-KB accuracy).

## Results: comparable numbers

GERBIL micro-F1 counts NIL mentions; with the gold mentions given and every one annotated, P = R
= F1 (true for all six cells below on the GERBIL pages). GERBIL also prints InKB micro-F1,
the closer match to Lince's in-KB accuracy. The KBs differ (DBpedia 2016-04 vs Wikidata5M), so
read the rows as level or not level, not as exact deltas.

| corpus | MAG + HITS (pop) F1 / InKB F1 | MAG no pop F1 / InKB F1 | Lince `classic` in-KB (all) | Lince config D in-KB, points |
|---|---|---|---|---|
| AIDA testb | 0.566 / 0.577 | 0.569 / 0.563 | 0.590 (0.582) | 90.11 ± 0.35 |
| KORE50 | 0.236 / 0.288 | 0.292 / 0.295 | 0.291 (0.285) | 57.80 ± 1.50 |
| Reuters-128 | 0.690 / 0.694 | 0.699 / 0.691 | 0.674 | 79.97 ± 0.46 |

Sources: GERBIL 201701230012 and 201701220014; `aida_testb_wd5m_hits_k0.json`,
`kore50_wd5m_hits_k0_mem.json`, `reuters128_wd5m_hits_k0.json` (via the two spikes above);
`experiments/ablation_d/results.md`, row `base`.

## Results: variants

| variant | MAG implementation | MAG reported effect | Lince today | how to replicate | data | cost | worth it |
|---|---|---|---|---|---|---|---|
| label / surface-form trigram | Lucene label + altLabel search, trigram ≥ σ | core of MAG | ported (`threshold_trigram` 0.87, `src/lince/disambiguate.py`) | done | KB labels and aliases | none | done |
| stemming fallback | stem the mention when label search finds nothing (`Stemming`, `CandidateUtil`) | not isolated | not ported (`docs/decisions.md`, 2026-12-09, departure 1) | retry with a stemmer after the "'s"/"s" retries | none | small | for `classic` only, #41 |
| acronym search | all-caps mention of ≤ 4 chars looked up in `dbp:acronym`, expanded through `rdfs:label` | +0.05% F1 on average over all datasets (paper 4.2.1) | not ported (departure 6) | acronym→label table from KB properties (Wikidata short name, P1813) | KB property | small | for `classic`, #41; #45 tests an LLM for the same gap |
| popularity | fetch 500 label hits, sort by the context index's `URI_COUNT`, keep 100 | on vs off (GERBIL): testb −0.3, KORE50 −5.6, Reuters-128 −0.9, ACE2004 +3.9, IITB +10.4, N3-RSS-500 +5.1 | not in `classic`; in-degree is a ranker feature (`popularity` group) and orders the cut in departure 4 | order and cap `classic` candidates by global PageRank | PageRank over the KB | small | test on `classic`, #40; config D already has it as a feature |
| context index (CBD) | `TripleIndexContext` over CBD literals; searched only when label search adds nothing | Microposts2014-Test: 0.451 with it, 0.481 without popularity, 0.550 with context off | not ported; D has its own dense context features | lexical CBD feature group for the ranker | CBD literals (MAG's English index: 35.9 GB) | medium | as a feature group, #43 |
| person-name permutations | paper only: all word permutations of person labels | not isolated | no; Wikidata5M aliases, `--partial-names-k` in `bench/evaluate.py` raised KORE50 recall but not accuracy | n/a | none | n/a | no: no code to port, and the partial-name spike already measured the idea |
| rare references | paper only: POS-tagged noun phrases from the first line of `rdfs:comment` | not isolated | no | n/a | descriptions | n/a | no code to port |
| HITS vs PageRank | `algorithm=hits` or PageRank, 20 HITS iterations | testb HITS 0.569 (no pop) / 0.566 (pop) vs PageRank 0.515 | both exist; `classic` testb HITS 0.590, PageRank 0.591 | done | none | none | no: a tie on Lince |
| per-language KBs | one DBpedia index per language, PageRank per language for popularity | Table 2 multilingual rows, e.g. N3 news.de 0.76, Italian abstracts 0.80 | one Wikidata5M KB, English labels | per-language label KB over the same graph | Wikidata labels per language | medium | spike, #44 |
| Wikidata KB | wiki page 6 builds an English Wikidata index; not evaluated in the paper | none reported | Lince's default KB | n/a | n/a | n/a | already there |

Effects in the popularity row are F1 differences in points between GERBIL 201701230012 and
201701220014.

## Measured

Read from the code at `effa04b` (`CandidateUtil.java`, `TripleIndexContext.java`,
`TripleIndexCreatorContext.java`); where it disagrees with the paper:

1. Context search is a Lucene query whose document-entity part is parsed with the AND operator
   (`setDefaultOperator(AND)`, `Occur.MUST`); Lucene's scoring only chooses the top hits, which
   are then re-sorted by `URI_COUNT`. The paper calls it TF-IDF retrieval.
2. The context trigram filter compares the label with the candidate URI's local name and drops
   it below 0.3, not σ.
3. The direct-link test keeps a candidate with at least one link (`linkedsbyContext.size() < 1`
   skips it); Algorithm 1 writes `≥ 0`, which keeps everything.
4. Context search runs only when label search added no candidate (`!added`); the paper describes
   it as a third search for every mention.
5. The index creator writes `URI_COUNT` as `"1"` for every document, so the popularity values
   behind the GERBIL runs were produced outside the repository.
6. Acronyms come from `http://dbpedia.org/property/acronym`, not the STANDS4 index the paper
   names; the code takes ≤ 4 upper-case characters, the paper ≤ 5.
7. HITS and PageRank are not comparable at equal settings on GERBIL: the PageRank page does not
   say whether popularity was on.

## Guessed

- Popularity needs the context index: `searchCandidatesByScore` calls `indexByContext`, which is
  created only when `context=true`. Inferred from the code, not run.
- MAG's numbers sit level with `classic` because both are the same candidate rules plus HITS;
  the 10 to 34 point gap to config D comes from the prior and the learned ranker, not from any
  candidate rule MAG has and Lince lacks. Popularity hurt MAG on AIDA testb, KORE50 and
  Reuters-128, the three corpora Lince reports, so porting it should not be expected to lift D.
- The paper's case is portability: no training data, one index per language. That is the part
  of MAG Lince cannot claim today (#44).

## Decisions asked

None.

## Follow-up issues

#40 (popularity on `classic`), #41 (acronym and stem fallback), #42 (GERBIL-style metric and the
extra datasets), #43 (`cbd` feature group), #44 (multilingual spike). Related: #45, LLM mention
expansion after Vollmers et al., arXiv 2510.18888.

## Claim check

| claim | reported | found | status | source |
|---|---|---|---|---|
| arXiv id | 1707.05288 | `arXiv:1707.05288v3` | confirmed | `mag.txt` line 102 |
| `v1.0-mag` commit, HEAD | `d8f6287`, `effa04b` | same | confirmed | clone `refs/tags/v1.0-mag`, `refs/heads/master` |
| `CandidateUtil` logic same at the tag and HEAD | same | not diffed here | unverified | research pass |
| prebuilt index unreachable | unreachable | served via files.dice-research.org | wrong, corrected above | `curl -I -L`, 2026-12-09 |
| demo endpoint unreachable | unreachable | no answer in 15 s | confirmed | `curl`, 2026-12-09 |
| D2KB, DBpedia, 23 datasets | 17 + 6 | 17 + 6 | confirmed | `mag.txt` section 4.1, Table 2 |
| σ, d | 0.87, 2 | 0.87, 2 | confirmed | `mag.txt` section 4.2.1 |
| Table 2 MAG+HITS = POPULAR run | testb 0.57, KORE50 0.24, Reuters 0.69 | 0.5662, 0.2361, 0.6898 | confirmed | GERBIL 201701230012 |
| no-pop run | 0.569, 0.292, 0.699 | 0.5693, 0.2917, 0.6989 | confirmed | GERBIL 201701220014 |
| InKB F1 pop / no pop | | testb 0.5767 / 0.563; KORE50 0.2881 / 0.2947; Reuters 0.6944 / 0.6908 | confirmed | GERBIL pages above |
| popularity deltas | −0.3, −5.6, −0.9, +3.9, +10.4, +5.1 | ACE 0.6928/0.6536, IITB 0.5188/0.4151, RSS 0.6857/0.6346 and the three above | confirmed | GERBIL 201701230012 vs 201701220014 |
| PageRank testb | 0.515 | 0.5153 | confirmed | GERBIL 201701240030 |
| Microposts context off | 0.45 / 0.48 → 0.55 | 0.4514 / 0.4809 → 0.5502 | confirmed | GERBIL 230012, 220014, 270035 |
| acronym effect | +0.05% | "0.05% F-measure on average" | confirmed | `mag.txt` section 4.2.1 |
| acronym length | ≤ 4 code, ≤ 5 paper | `label.length() <= 4`; "5 uppercase letters or less" | confirmed | `CandidateUtil.java`, `mag.txt` |
| popularity 500 → 100 | 500, 100 | `search(..., 500)`, `subList(0, 100)` | confirmed | `CandidateUtil.searchCandidatesByLabel` |
| `URI_COUNT` = "1" | always | two `TextField(..., "1")` writes | confirmed | `TripleIndexCreatorContext.java` |
| `classic` testb HITS / PageRank | 0.590 (0.582) / 0.591 | 0.5898 (0.5815) / 0.5907 | confirmed | `docs/spikes/2026-12-08-aida-prior-ranker.md` |
| `classic` KORE50, Reuters-128 | 0.291 (0.285), 0.674 | 0.2908 (0.2847), 0.6737 | confirmed | `docs/spikes/2026-12-08-java-equivalent-accuracy.md` |
| config D | 90.1, 57.8, 80.0 | 90.11, 57.80, 79.97 | confirmed | `experiments/ablation_d/results.md` |
| popularity needs the context index | yes | code path only | unverified (not run) | `CandidateUtil` constructor |
