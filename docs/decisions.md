# Decisions

Each entry: the decision, the evidence behind it, a `Status:` line (`active` or `superseded by
<date> <title>`) and what would reopen it. The format is in `docs/writing.md`. Do not relitigate
a recorded decision without new evidence; add a dated entry and mark the old one superseded.
Open work never lives here; it lives in issues.

Paths cited as evidence under `bench/results/`, `experiments/` (all but two YAML files),
`docs/spikes/`, `docs/reviews/`, `research/` and `results/`, and the spike-only bench and script
files, left this repository in #286. They are kept in the private research archive, which holds the full history.

## 2026-12-23: Apache-2.0 for the project; `gold_wikidata.tsv` untracked

Status: active. Supersedes 2026-12-09 "`data/corpus/gold_wikidata.tsv` is tracked despite the
no-data rule". Reopen if code that follows the AGDISTIS Java code is found in the tree, if the
owner withdraws the acceptance of the residual similarities recorded in the two 2026-12-22
clean-room entries, or if a dependency or a vendored table turns out to carry a licence that
Apache-2.0 cannot redistribute.

Decision (#256, owner, 2026-12-21 and 2026-12-22): lince is licensed under Apache-2.0, copyright
"Daniel Ramos". The first commit chose `AGPL-3.0-only` because parts of the classic profile
followed the AGDISTIS Java code (AGPL-3.0), which plausibly made them a derivative work. Of the
four options in #256 (keep AGPL, ask dice-group to relicense, clean-room rewrite, mixed per-file
licences), the owner chose the clean-room rewrite, then Apache-2.0.

Evidence that no AGDISTIS code remains:
- #270 removed the AGDISTIS API compatibility: `POST /AGDISTIS`, marks and the AGDISTIS wire
  names (2026-12-21, "Annotation requests carry JSON offsets only").
- #271 (PR #283, 393b37f) reimplemented the label rules and lookup in a clean room, with the
  resource files `corporationAffixes.txt` and `whiteList.txt` deleted (2026-12-22, "Candidate
  generation's label rules reimplemented in a clean room, same behaviour").
- #281 (PR #284, 92516c2) did the same for the graph stage (2026-12-22, "The classic graph stage
  reimplemented in a clean room, same behaviour").
- The owner accepted the residual similarities those entries record: the four short functions of
  #283 and `bfs_subgraph`'s closeness to lince's own earlier Python (#256 State comments of
  2026-12-22). They are not rewritten again.
- `grep -rnE 'AGPL|line by line|\.java|ported from' src rust tests scripts` finds nothing at
  this commit. AGDISTIS stays named as the origin, the paper behind `classic` and a baseline.

What is credited in `NOTICE`:
- The Lancaster rule table and the acceptability test in `src/lince/core/stem.py` come from NLTK
  3.10.4 `nltk/stem/lancaster.py` (Apache-2.0, no NOTICE file of its own); the 115 rules match
  NLTK's `default_rule_tuple` one for one. The header no longer names smile's
  `LancasterStemmer`, the Java library AGDISTIS calls; nothing was taken from it.
- The AGDISTIS paper (Usbeck et al., ISWC 2014) as the source of the classic profile's approach
  and behaviour, with the statement that no AGDISTIS code remains.

`LICENSE` is the canonical text (sha256 `cfc7749b96f63bd3…`, as served by
https://www.apache.org/licenses/LICENSE-2.0.txt). `pyproject.toml` (`license = "Apache-2.0"`),
`rust/lince_core/Cargo.toml` and `CITATION.cff` agree. The cargo-deny allow-list
(`rust/lince_core/deny.toml`) is unchanged: MIT, Apache-2.0, BSD-2-Clause and Unicode-3.0, plus
the two build-time exceptions of 2026-12-15, are all compatible with Apache-2.0.

`data/corpus/gold_wikidata.tsv` (KORE50 and Reuters-128 DBpedia golds mapped to Wikidata QIDs,
420 rows, 415 with a QID) is no longer tracked: the `.gitignore` exception is gone and the file
was removed from the index only. `scripts/map_gold_wikidata.py data/corpus/kore50.ttl
data/corpus/reuters128.ttl` rebuilds it through the enwiki API, whose redirects change over
time. The copy behind the published numbers, committed in c777c67 and identical in the main
checkout, has sha256 `1bfc7a70540f55e081b7df05452574ded51c95cabec1d0f4368d28d38a065515`. It
stays in old commits (no history rewrite, owner).

Untracking it made a fresh clone's KORE50 and Reuters-128 numbers on Wikidata silently wrong:
`lince.features.cache.load_docs` skipped the mapping when the file was absent, so every DBpedia
gold counted as out of KB. Now a Wikidata-keyed KB without the file is an error that names the
script and the sha256 above (`read_gold_map`); a DBpedia KB keeps its golds and needs no file.
- `FeatureStore` decides from the KB: Wikidata-keyed when most of its first 1,000 entities have
  Wikidata URIs (`wikidata_keyed`). Under the KB lock that gives wd5m 1,000 of 1,000, and
  `dbp_kore50` 0 Wikidata against 996 DBpedia. `dbp_full_2016-10` has neither prefix in its first
  1,000 ids and counts as DBpedia.
- A NIF split's cache key holds the map's hash only on a Wikidata-keyed KB; other keys are as
  before, so Wikidata5M keys do not move. A DBpedia KB's entries made while the map was present
  are re-extracted: they had mapped golds to Wikidata.
- `bench/evaluate.py --wikidata` and `bench/train_cross_encoder.py` raise the same error instead
  of a bare `FileNotFoundError`.
- Callers that use `load_docs`' default (`wikidata=True`) need the file whenever they read
  KORE50 or Reuters-128, even on a DBpedia KB. They are unchanged here:
  - `scripts/cleanroom_equiv.py`, including its `dbp` profiles; classic predictions do not read
    golds;
  - `bench/error_split.py`;
  - `bench/gated_rerank.py`;
  - `bench/combo_eval.py`;
  - `scripts/pem_leak_stats.py`;
  - `scripts/spike_coref_pairs.py`, whose splits are AIDA only today.

  With the file present they map DBpedia golds to Wikidata as before, which is wrong on a DBpedia
  KB: those golds can never match.
- `tests/test_gold_map.py` covers both sides on synthetic NIF and toy KBs. Before the fix, the
  two Wikidata tests failed with "DID NOT RAISE".

## 2026-12-22: The classic graph stage reimplemented in a clean room, same behaviour

Status: active. Reopen if a classic prediction differs from the code it replaced on any corpus,
or if the owner judges the structural closeness of the subgraph expansion insufficient for
#256's licence.

Decision (#281): the classic profile's graph stage came from the AGDISTIS Java code. It is now
reimplemented with identical predictions. It covers the document subgraph (`csr.bfs_subgraph`),
HITS (`csr.hits`), PageRank (`csr.pagerank`) and the per-algorithm scores
(`ranking.classic.classic_scores`). The classic path has no Rust side. The test-only Rust export
of the expansion was removed with the ranker's `bfs` mode (entry below).

Method, as in #271:
1. The spec writer, an agent that knew the old code, wrote a behaviour specification of 330
   lines in prose. It names no old private method or variable and prescribes no step order. It
   cites the papers the algorithms come from:
   - Kleinberg (1999), "Authoritative Sources in a Hyperlinked Environment", *JACM* 46(5),
     pp. 604–632;
   - Page, Brin, Motwani and Winograd (1998), "The PageRank Citation Ranking: Bringing Order to
     the Web", Stanford;
   - Usbeck et al. (2014), "AGDISTIS: Graph-Based Disambiguation of Named Entities Using Linked
     Data", ISWC 2014, LNCS 8796, pp. 457–471.
2. The spec states each choice that departs from the papers or fills what they leave open as a
   requirement. These are AGDISTIS behaviours the spec required, not choices the implementer
   made:
   - expansion to depth 2 along out-edges, where only nodes below the maximum depth contribute
     edges;
   - HITS with a simultaneous update, L1 normalisation instead of Kleinberg's L2, 20 iterations
     and no convergence test;
   - PageRank with damping 0.85, at most 50 iterations, a stop at L1 distance ≤ 0.1 measured
     against the unnormalised update, and uniform redistribution of dangling mass.

   Two requirements come from lince's own earlier code, not from AGDISTIS:
   - the hub cap `max_out_degree`;
   - the node order and summation order that make scores equal bit for bit. These include the
     out-degree reciprocal rounded through float32, an artefact of the old float32 adjacency.
3. The baseline was dumped from the old code (e9b2ae4) with `scripts/cleanroom_equiv.py classic`.
   It covers 10 profiles:
   - on Wikidata5M with hub cap 200: `hits`, `pagerank`, `coherence`, `hybrid`, `prior` and a
     depth-1 `hits`;
   - on DBpedia 2016-10: `hits`, `pagerank`, `coherence` and `hits` with `common_entities`.

   Each profile was dumped on AIDA train, testa and testb, KORE50 and Reuters-128. The dump holds
   every mention's ranked candidates with exact scores, and each document's subgraph size.
4. The derived code was replaced by stubs with the same signatures (387f106). The test
   references that followed the Java code line by line were deleted.
5. A fresh agent that had not seen the old code implemented the four functions from the spec
   alone (e806b13). Its statement, summarised:
   - It read only the spec, and the baseline through the compare tool.
   - It never opened the main checkout's `src/`, `rust/`, `tests/` or `scripts/`, any other
     branch or worktree, any commit up to the stubs, or any AGDISTIS or Java code.
   - Its git use was `status`, `diff --stat` of its own work, `log -3` and one commit.

   It reported three gaps in the spec, recorded as amendments to it:
   - §8 and §5 disagreed on whether the dangling mass sums all entries or only the dangling ones;
   - §9 listed a hub-cap profile that does not exist;
   - §6 did not name the logarithm.

   Its first run matched the baseline.

Evidence:
- The implementer's compare gave 50 files and 0 rows differing. An independent rerun by the spec
  writer, `classic` dumps of e806b13 under the KB lock with `compare` against the baseline, also
  gave 50 files and 0 rows differing.
- The config D feature hashes are still identical: 4 files, 1,340 documents.
- Speed, timed in the same lock session over 946 AIDA train documents: the graph stage takes
  1.7 s against 1.6 s before, and the totals are within noise.
- The scores match bit for bit, not within a tolerance.
- The gate does not run the KB comparison, so `tests/test_classic_graph.py` pins the spec's
  worked examples. They cover the expansion with and without the cap, depth 0 and the levels,
  HITS, PageRank (dangling mass, the float32 reciprocal, the stop rule), and each classic
  algorithm on a toy graph.
- Mutations run against these tests:
  - 12 are killed: `<` for `<=` in the cap, the float64 reciprocal, no dangling mass, the
    distance taken after normalising, half the threshold, the hub from the updated authority,
    one depth too many, no authority in `coherence`, no division in `hybrid`, and both 10⁻⁶
    weights changed.
  - 2 survive: the coherence maximum over mentions replaced by the last mention, or by the
    minimum. They are equivalent mutants. A shared candidate reaches itself in two hops, so each
    of its mentions sees the others, and its count is the same under every mention; with no
    neighbour it is 0 under all. A property test on 200 random graphs pins that equality, and it
    fails when `coherence` reaches one hop only. If it ever fails, the maximum needs a test of
    its own.

Structural comparison, old against new, read side by side by the spec writer:
- `classic_scores` is structured differently. It returns early per algorithm, takes the maximum
  coherence through a dict instead of an indexed array maximum, and computes coherence once for
  both algorithms that use it.
- `hits` has the shape the mathematics and the spec fix: start vectors, two products from the
  previous vectors, then the L1 normalisation, with that last step in a helper.
- `pagerank`'s whole loop body follows the old statement sequence: the dangling share, the
  update, the distance, the normalisation, then the stop test. The spec required that order of
  effects, since the distance compares against the unnormalised update. It also fixed the
  update's grouping for bit equality, so that expression is the old one with other names. The
  differences are the out-degree read from the CSR row pointers, an explicit float32 reciprocal
  where the old code got float32 implicitly, and the jump term computed once.
- Review (#284) then removed the two `hits` weight parameters, which nothing passed, and made
  `hits` work on a copy instead of sorting its caller's matrix in place.
- `bfs_subgraph` is a near-restructuring of the old Python function. 12 of the new function's 31
  body lines appear verbatim in the old one; one of them differs only by a trailing comment. The
  shared parts:
  - the first-occurrence de-duplication idiom;
  - the per-level lists of nodes and levels, initialised the same way;
  - the sorted visited set, grown with a set union;
  - the `for depth … if not len(frontier): break` loop;
  - the argsort and searchsorted mapping of global to local ids before `build_csr`, with other
    names.

  The hub-cap test and the ordering of new nodes are written differently. Neither version has
  the Java code's structure (a queue that re-queues nodes over a JUNG graph): the old Python was
  already a vectorised, level-synchronous rewrite. The likely causes of the closeness are three:
  - the spec's level-synchronous description and its exact node order leave little room;
  - these NumPy idioms are common;
  - the implementer is a language model of the same family as the one that wrote the old
    function.

  Its self-report cannot exclude the last one.
- So the claim matches #271's: "reimplemented by an agent that was not shown the old code,
  behaviour-identical". For the subgraph expansion, the claim is not "no shared structure".
  Whether that suffices for the licence is the owner's call (#256). If it does not, the
  expansion can be rewritten in another form, for example as sparse-matrix frontier products,
  and checked against the same baseline.

What the clean rooms leave: nothing from the AGDISTIS code in candidate generation (#271) or in
the graph stage. The Lancaster stemmer (`core/stem.py`, the `stem_fallback` option) follows
published stemmer rules and is outside both.

## 2026-12-22: The ranker's `bfs` graph mode is removed; `graph_mode` defaults to `fast`

Status: active. Reopen if a config D feature table differs from the one before the change, or if
a shipped card turns out to need the `bfs` columns.

Decision (#281, part 1): the ranker no longer builds a local subgraph. `graph_mode` has one value,
`fast`, which is now the default. Coherence comes straight from the global CSR. `hits_auth` and
`local_pagerank` keep their positions in the column list as zeros, as they already were in `fast`
mode. The Rust export of the subgraph expansion, used only by a test, is removed with that test.
`Settings(graph_mode="bfs")` raises with a retrain message, and so does any card trained in `bfs`
mode, including a card that predates the field (`bfs` was then the default).

One exemption: a `bfs` card whose features include none of `coherence`, `coherence_gap`,
`hits_auth` and `local_pagerank` serves unchanged. That covers the stage-1 cards
(`prune_potion*.cbm`), which run before the graph step. `graph_mode` is no longer in the stage-1
ignore list, so this rule is the only way a stored `bfs` passes. Tests cover both sides
(`tests/test_graph_mode.py`).

Evidence, from `scripts/cleanroom_equiv.py` under the KB lock:
- The sha256 of every document's config D feature matrix, without the feature cache, is identical
  before (393b37f plus the harness) and after: 1,340 documents of AIDA train and testa, KORE50 and
  Reuters-128.
- Classic predictions are identical: 10 profiles (hits, pagerank and coherence on both KBs; hybrid,
  prior, depth 1 and a hub cap on Wikidata5M), 5 splits.

Cost:
- The cards refused are `ranker_minilm_kge`, `ranker_p10_bfs`, `ranker_potion`,
  `ranker_potion_kge` and `ranker_types`. None is shipped.
- The golden feature fixture's unpruned table was in `bfs` mode. Its digest moved, so
  `FEATURE_VERSION` is 2 and the cached feature tables re-extract once.
- That bump is mechanical: the fixture's table was renamed (the digest hashes table names) and
  its `hits_auth` and `local_pagerank` columns are now zero. No config D table changed: 1,340
  documents hash equal. The re-extraction is a cost of the fixture, not of any changed output.

The classic profile keeps its own subgraph, HITS and PageRank. Their clean-room rewrite is #281's
second part.

## 2026-12-22: Candidate generation's label rules reimplemented in a clean room, same behaviour

Status: active. Reopen if a candidate list differs from the code it replaced on any corpus, or if
the owner judges the structural closeness below insufficient for #256's licence.

Decision (#271): the label rules and lookup that came from the AGDISTIS Java code are
reimplemented in Python and in the Rust engine, with identical behaviour. They are label
preprocessing, corporate-affix removal, heuristic name expansion, the n-gram similarity, the type
whitelist, and the lookup passes with their retries, redirect and filters. The affix list and the
whitelist are constants in `lince.core.text`. Old model cards keep serving unchanged: the
candidates, and so the features, are the same, so no retrain is needed.

Method:
1. One agent, which knew the old code, wrote a behaviour specification. It holds prose, data and
   worked examples, no code. The n-gram similarity is defined from Kondrak (2005), "N-Gram
   Similarity and Distance", SPIRE 2005, LNCS 3772, pp. 115–126, with the variant that reproduces
   the old scores.
2. That agent dumped a baseline from the old code with `scripts/cleanroom_equiv.py`:
   - candidate lists in order, with flags, similarities and priors, for AIDA train/testa/testb,
     KORE50 and Reuters-128;
   - 7 settings profiles: 4 on Wikidata5M (classic, config D lookup, config D with coref, the
     MAG rules), 3 on DBpedia 2016-10 (classic with the whitelist filter, classic common, the MAG
     rules);
   - the raw label table of both search passes;
   - 9,485 pinned string-function values in Python and Rust.

   The baseline was dumped from be433b0 (the old lookup code; the rejected `mention_norm` draft
   was present but off), with the harness as committed in 0c4d366. The label tables were then
   sorted and their truncated queries marked, as 9e06d7d does. A second dump of the old code
   matched it. The token search
   orders tied rows arbitrarily, and 19 queries are cut at its 2,000-row limit; neither affects
   candidates.
3. The derived code was then removed on `feat/cleanroom-271` (8156268): stubs with the same
   signatures, the resource files deleted, the comments citing the Java rewritten.
4. A second agent implemented from the specification and the dumps (15f8e92).

The spec, the dumps and the implementer's statement are in the main checkout's
`.tmp/cleanroom/` (not committed).

Evidence:
- `cleanroom_equiv.py compare` prints OK on all 38 files: 35 candidate dumps, both label tables,
  and the pins, with 0 Python/Rust differences.
- `LINCE_REQUIRE_KB=1 make check` passes under the lock, including the Rust engine's parity on
  AIDA testb.
- The one difference found along the way was an implementer's misreading of the specification.
  It read the disambiguation and type flags from the label's entity instead of its redirect
  target, which DBpedia exposed. Fixing it brought the dumps to OK.

The implementer's statement, in its own words. It is self-reported: `main` and other branches
still held the old code, so the isolation relied on the implementer following the rules.

> I followed the rules. Outside the worktree I opened only these, nothing else: `.tmp/cleanroom/spec.md`;
> the baseline dumps under `.tmp/cleanroom/baseline/` (the compare read them, and I inspected the
> dbp candidate and label rows for the DIFF); main-checkout data the harness and tests read (the
> `data/` symlink for the corpus and KB, and `.tmp/kb.lock` through `bench/kb_lock.py`). I never
> opened the main checkout's `src/` or `rust/`, any other worktree, other branches, `origin/main`,
> history before 8156268, AGDISTIS, Lucene or any Java. My only git use was status, `git diff` of
> my own uncommitted work against HEAD, `log -2`, commit and push. `make check`'s diff-cover
> compared against `origin/main` by itself; it reports only coverage percentages, not code.

One behaviour was undefined in the old code and is now defined. In the n-gram similarity, an
n-gram pair that is padding on both sides (inputs starting with U+0000) raised a division by zero
in Python and gave not-a-number-tainted scores in Rust. It now costs 0. No corpus or KB string
reaches it. `tests/test_text_rules.py` pins `("\0abc", "\0abd")` at 0.9166666666666666 and
`("\0ab", "\0ab")` at 1.0 in both languages. The old code could not pass either: Python raised,
and Rust gave 0.41666666666666663 and 0.33333333333333337.

What the clean room gives, and what it does not:
- The behaviour is identical to the removed code.
- The bulk of the code is written anew: the n-gram dynamic programme, the lookup fallbacks, the
  popularity cap, the acronym search, the all-ids order, Rust's `search_fallback` and
  `preprocess_impl`.
- The short functions are structurally close to the removed code, because the specification
  fixed their steps in order and §11 named the old private methods. They are:
  - `heuristic_expansion` in Python and `expand_impl` in Rust;
  - `clean_corporation_affix` in both languages;
  - `preprocess`'s three re-casing steps;
  - the n-gram cost rule for padding, which is Lucene's idiom;
  - `Candidates._labels`, in the old step order;
  - `Candidates._accept`, its statements in the old order, including the running maximum of the
    similarity.

  The function decomposition and names also come from the stubs.
- The implementer is a language model whose training data may include Lucene's `NGramDistance`;
  its self-report cannot exclude that.
- So the claim is "reimplemented by an agent that was not shown the old code, behaviour-identical",
  not "no shared structure". Whether that suffices for the licence is the owner's call (#256).

What remains derived as written: the graph stage (BFS, HITS, PageRank in `graph/csr.py` and the classic
pipeline in `ranking/disambiguate.py`), in #281. The KB search code (exact key, conjunctive token
query, single-redirect rule) was written for DuckDB and the index. It is kept: it only implements
the same behaviour.

## 2026-12-22: Our own mention normalisation failed its testb rule; #271 becomes a clean-room reimplementation

Status: active. Reopen if the clean-room reimplementation cannot reproduce the current candidate
lists (the equivalence dumps), or the owner accepts a normalisation that changes behaviour.

Decision (#271, owner): the normalisation designed for #271 (`mention_norm: lince`: NFKC labels,
no re-casing, no corporate-affix strip, exact matches on the folded key, Kondrak's n-gram
similarity over folded forms, only a possessive retry) is not adopted. The AGDISTIS-derived
normalisation and lookup are reimplemented in a clean room, with the same behaviour. One agent
writes a behaviour specification from the current code. Another agent implements it from the
specification alone. The specification gives prose, data and worked examples, and no code. The
implementation must reproduce the candidate lists the current code dumps for AIDA, KORE50 and
Reuters-128, including their order.

Before the design, a select-only testa ablation (`experiments/norm_ablation.yaml` and its results,
with a dry-run pin in `tests/test_config.py`) switched each inherited step off. It used config D
without the prune model. Only name expansion mattered (−0.48). The others were within noise:
affix +0.06, preprocessing −0.07, fuzzy pass +0.02.

Evidence: two runs, each with its rule posted on #271 before it ran. The testa run
(`experiments/norm_lince/results.md`) compared both normalisations without the prune model:
91.88 ± 0.15 against 91.81 ± 0.23, recall 99.11 for both. That met the rule for becoming the
default. The testb run (`experiments/norm_lince_testb/results.md`, seeds 0 and 1, one run)
compared config D with coref as shipped against the same configuration under lince's
normalisation with a refitted prune model. Rule: lince ≥ base − 0.20 on testb. The two run
configs (`experiments/norm_lince.yaml`, `norm_lince_testb.yaml`) and the `mention_norm` setting they
used were removed with the design; they are in commit d23930f.

| variant | testa | testb | KORE50 | Reuters-128 | OOD pooled | recall testb / Reuters |
|---|---|---|---|---|---|---|
| D + coref, shipped | 92.41 ± 0.26 | 90.55 ± 0.27 | 60.64 | 77.79 | 74.61 | 97.96 / 86.43 |
| lince normalisation, refitted prune | 91.67 ± 0.03 | 90.05 ± 0.13 | 60.64 | 71.97 | 69.87 | 97.87 / 81.58 |

- Testb was 90.05 against a bar of 90.35, so the rule failed. Out of domain the change loses
  4.74 points pooled. Reuters-128 loses 5.82, with 4.85 points less candidate recall.
- The prune model refitted for lince's candidates did not recover the prune gain: 91.67 on testa
  with it, 91.88 without. Base gains 0.60 from its prune model.
- No step was redesigned after testb, and testb is not read again for #271.

Alternative not taken: diagnosing which dropped step loses the Reuters-128 candidates and
redesigning it. That would choose on report-only splits.

## 2026-12-22: Name expansion by a pairwise coreference model, confirmed on testb

Status: active (supersedes 2026-12-21 "Provisional (testa only, testb in #274): name expansion by
a pairwise coreference model"; out of domain it loses 1.25 points pooled, #279)

Decision (#272): #271's normalisation does not rewrite a mention into a longer one. A pairwise
CatBoost over 17 pair features links mentions of the same entity; the short mention borrows the
linked mention's candidates and the ranker reads the link probability (`coref_p`). #274 ships it:
the Rust engine computes the links and columns (parity on testb), `lince train --coref` fits the
pair model into the bundle with a card pinning the pair features, and serving checks its hash.

Evidence on testa (#272): the model's pairwise F1 is 0.906, the AGDISTIS substring rule's 0.825 and
a token-suffix rule's 0.805. End to end (config D without prune, seeds 0 and 1) the model scores
91.96 ± 0.05 against 91.70 ± 0.17 for the AGDISTIS rewrite and 91.63 for the token rule, recall
unchanged (99.11). The rule was fixed before the run: docs/spikes/2026-12-21-mention-coreference.md.

Evidence on testb (#274, `experiments/coref_ship/results.md`): full config D, seeds 0 and 1, both
variants in one run. The rule, posted on #274 before the run: the model's mean testb is at least
the AGDISTIS rewrite's. It is: 90.55 against 90.11.

| variant | testa | testb | KORE50 | Reuters-128 | OOD pooled | recall testb / Reuters |
|---|---|---|---|---|---|---|
| D, AGDISTIS rewrite, shipped prune | 92.07 ± 0.29 | 90.11 ± 0.35 | 57.80 ± 1.50 | 79.97 ± 0.46 | 75.86 ± 0.09 | 97.85 / 89.34 |
| D, pair model links, refitted prune | 92.41 ± 0.26 | 90.55 ± 0.27 | 60.64 ± 1.50 | 77.79 ± 1.03 | 74.61 ± 1.12 | 97.96 / 86.43 |

- Out of domain this is not a win: OOD pooled is −1.25 (75.86 → 74.61). KORE50 gains 2.84, but
  Reuters-128 loses 2.18 with 2.9 points less candidate recall (89.34 → 86.43), so the loss is in
  candidate generation (#279: the rewrite's candidates or the refitted prune cut).
- The pair model reads its top-prior feature from the serving KB's prior. Refitted on the
  AIDA-free Wikipedia prior (2026-12-17) its testa pairwise F1 is 0.900, against 0.906 on
  ReFinED's: the spike's pairwise numbers were not inflated by ReFinED's prior. Config D runs the
  ReFinED-prior refit (`data/kb/coref_pair.cbm`), so the model is trained and served on one prior.
- With NER tags coded as numbers (the Rust GBDT has no categorical features) the testa F1 maximum
  moved from 0.45 to 0.35; 0.35 was fixed on testa before testb.
- Which prior config D uses (ReFinED's `pem` or an AIDA-free one) is config D's question, recorded
  on 2026-12-15 and 2026-12-17, not this model's.

Alternative not taken: the token-suffix rule proposed for #271. It misses acronyms and demonyms
(pairwise recall 0.779 against 0.871) and is no better than the rule it would replace.

Reopen if: a later testb run of config D (two seeds) puts the AGDISTIS rewrite above the model; the
Rust engine stops matching Python on the coreference columns; or #279 traces the Reuters-128 loss
to the links themselves and borrowing cannot recover it.

## 2026-12-21: Provisional (testa only, testb in #274): name expansion by a pairwise coreference model

Status: superseded by 2026-12-22 Name expansion by a pairwise coreference model, confirmed on testb

Decision (#272): #271's normalisation does not rewrite a mention into a longer one. A pairwise
CatBoost over 17 pair features links mentions of the same entity; the short mention borrows the
linked mention's candidates and the ranker reads the link probability (`coref_p`).

Evidence: on testa the model's pairwise F1 is 0.906, the AGDISTIS substring rule's 0.825 and a
token-suffix rule's 0.805. End to end (config D without prune, seeds 0 and 1) the model scores
91.96 ± 0.05 against 91.70 ± 0.17 for the AGDISTIS rewrite and 91.63 for the token rule, recall
unchanged (99.11). The rule was fixed before the run: docs/spikes/2026-12-21-mention-coreference.md.
The pair model's prior feature used the shared KB's ReFinED `pem`; #274 refits it on the
AIDA-free prior. Unexplained: keeping the AGDISTIS rewrite and adding the model (`base_model`)
scores 0.18 below the rewrite alone.

Alternative not taken: the token-suffix rule proposed for #271. It misses acronyms and demonyms
(pairwise recall 0.779 against 0.871) and is no better than the rule it would replace.

Reopen if: testb under #274 (full config D, refitted prune model, two seeds) does not keep the
model at or above the AGDISTIS rewrite, or the Rust port cannot match Python.

## 2026-12-21: Annotation requests carry JSON offsets only; marks and `/AGDISTIS` are removed

Status: active

Decision (#270, the owner's): `/disambiguate`, each document of `/disambiguate/batch` and
`lince disambiguate` take `{"text", "mentions": [{"start", "end"}]}`. `mentions` is required
(`[]` is a document without mentions); offsets are zero-based code points with exclusive ends,
nonempty, disjoint and within the text (`400` otherwise, per document in a batch); a mention with
an unknown key is a schema error (`422`), so fields can be added to mentions later on purpose. An
answer entity is `{"start", "end", "surface", "entity", "score"}` in the request's mention order,
`entity: null` for NIL; `kb_version`, batch `id` and `error` are unchanged. The CLI takes the same
JSON as an argument, a file or stdin and prints the same answer, so its own `uri`, `candidates`
and `ms` keys are gone. Removed: `POST /AGDISTIS` (now
`404`), `<entity>` parsing (`Document.from_annotated`, API and CLI), the no-marks warning and its
`warnings` key, and the AGDISTIS wire names `namedEntity`, `offset` and `disambiguatedURL`. NIF
and `/disambiguate/nif` stay.

Why: two request forms meant two parsers, a warning for the form that silently linked nothing,
and HTML or XML text that could not be sent with marks. Offsets carry the text once and are what
NER models and spotters produce. The response keeps `surface` and both ends so an answer can be
read without the request; `offset` (a length) and `disambiguatedURL` were AGDISTIS's names, kept
only for its form API.

Evidence: `tests/test_api.py::test_request_validation` (missing or null `mentions`, an unknown
key, a missing or string offset, out of range, empty, overlapping) and `test_api_roundtrip` (the
full answer for mentions out of text order, `/AGDISTIS` 404). Both engines answer the same in
request order: `tests/test_single_rust.py::test_toy_project_single_routes_on_rust_equal_python`
sends every document with its mentions reversed to the Rust and Python apps, before and after a
delta. Tests still write mentions inline for readability; `tests/marks.py` converts them, and
`src` has no parser (`git grep "<entity>" -- src` is empty). Breaking change: there is no
compatibility path; clients send offsets.

Reopen if: a client needs mentions in another unit (bytes, UTF-16, as NIF has), or optional
per-mention fields (a type hint, a candidate list) are wanted: they go in the mention object.

## 2026-12-21: A killed cross-fit leaves `prior/fold.active`; a writable open restores the full prior, a read-only open refuses

Status: active

Decision (#246): cross-fitting and the dev prior without the dev documents (#249) replace the KB's
`pem` table with temporary priors. `prior.full_prior_after` writes `prior/fold.active` before the
first one and, in `finally`, reloads `prior/prior.parquet` and deletes the marker. So an exception
or `KeyboardInterrupt` always leaves the full prior. A killed process leaves the marker. The next
writable `Project.kb` (`lince train`, refresh) restores the full prior and deletes the marker. A
read-only open (`lince serve`, `lince annotate`, `lince evaluate`, experiments) raises
`ProjectError` naming the marker, so nothing serves a temporary prior. `lince prior` does not
restore first: it replaces `pem` and then deletes the marker. That makes it the way out when
`prior.parquet` is gone, a case where every other writable open stops with an error naming
`lince prior`.

Evidence: the 2026-12-18 audit (Discussion #255, A3). An exception injected into feature
extraction during cross-fitting left the fold prior persisted: two 0.5 entries for "Santos" became
one 1.0 entry, also after reopening. `tests/test_crossfit_restore.py` pins the exception path
(fold prior and dev prior), the killed-run refusal and restore, and the `lince prior` recovery
without `prior.parquet`.

Not taken: fold priors in a scratch table, or in a copy of the KB, so that `pem` is never
replaced. The in-memory index reads `pem` by name through its own cursor (`MemIndex.build`), and
a DuckDB transaction is not seen across cursors, so that path needs the index to take the table
name. A copy of the 5 GB Wikidata5M KB per training run is too large.

Reopen if: `MemIndex.build` can read a prior table by name (then fold priors move out of `pem`),
or the read-only refusal blocks serving in practice (for example, a project copied while a
training run was in flight).

## 2026-12-21: The Dev Kit integration is optional and lives outside the repo

Status: active (supersedes the installation part of 2026-12-14 "Agent merges pass the Dev Kit merge
guard, pinned with the planner to one commit")

Owner decision, 2026-12-17 (#243): `dnasc/dev-kit` stays private, so nothing tracked here may need
it. A reader of a public lince could not install the plugin or fetch the planner. Removed:
the marketplace and plugin keys of `.claude/settings.json` (its permissions stay),
`.codex/config.toml`, `.agents/plugins/marketplace.json`, `.copier-answers.yml`, the plugin
install steps in the README and the planner fetch in AGENTS.md. The development flow moved from
the README to `CONTRIBUTING.md`.

The merge rule itself does not change: review of the exact head, `ci-local` on that head, a State
comment and the pinned squash command (AGENTS.md, Process). A maintainer who wants the hook to
enforce it enables the plugin in their own, untracked settings (user settings or
`.claude/settings.local.json`).

Evidence: `git grep -i dev-kit` matches only this file.

Reopen if: the Dev Kit becomes public, or the merge rule needs a guard that every contributor
runs (then a server-side check, not a local plugin).

## 2026-12-21: A delta committed but not published is published by the next writer open or delta

Status: active (amends 2026-12-09 "A delta is replayed by every worker from a log beside the KB, not
re-read from DuckDB")

The 2026-12-09 entry said a crash between commit and publish makes a worker reload. It did not:
the worker reloads only when HEAD is ahead of it, and that crash leaves HEAD behind. The
2026-12-18 execution audit (Discussion #255, finding A4, issue #247) reproduced it: a writer killed
after the commit left the durable version at 1 and every follower at 0; a retry with the same
`batch_id` answered `duplicate` and changed nothing; only an unrelated later delta healed the
followers. An injected `ENOSPC` in the publication marked the job `failed`, which the docs read as
"KB unchanged", while the delta was committed.

Chosen (`src/lince/kb/publication.py`):

- `repair_publication` moves HEAD up to the committed version (`max(version)` in `versions`) when it
  is behind. It runs under the writer's file lock when a writer opens the KB and at the start of
  every `apply_delta`, before the `batch_id` check, so a retry of the same batch repairs it too.
  No record is written for the missing versions; a follower finds none and reloads from DuckDB,
  the path it already takes for a pruned record.
- A publication that raises after the commit is returned, not raised: `published: false` and
  `publish_error` in the result, job status `done`; `lince delta` prints it on stderr and exits 4.
  `failed` means the KB is unchanged, with one exception: an error in the in-memory steps between
  the commit and the record (`_gone`, `index_parts`, the graph and index swap) still ends the job
  `failed` with the delta committed. The same repair publishes it on the next delta, retry or
  writer open; `lince refresh DIR` rebuilds derived artefacts a crash may have left stale.

Evidence: `tests/test_kb_delta.py::test_a_writer_that_dies_between_commit_and_publish_is_repaired_on_restart`
(a child process exits with 73 inside `publish`; after a writer reopens, the follower refreshes to
version 1 and finds the label) and `::test_a_failed_publication_reports_the_commit_and_a_retry_publishes_it`
(injected `OSError(28)`; the job is `done` with `published: false`; the duplicate retry moves HEAD
to 1). Both fail on 2fd0b29.

Rejected: rebuilding the lost record from DuckDB (it needs the pre-delta state the record
diffs against); a transactional outbox table in DuckDB (followers cannot read DuckDB while a
writer holds it, so they would still need the file).

Reopen if: a follower must catch up without any writer activity after a crash (it would need to
compare against DuckDB itself), or reloads after repairs show up as latency spikes.

## 2026-12-21: Trained models live in per-run bundles; the previous bundle is kept one run

Status: active

Decision (#253): `lince train` writes the prune model, ranker and their cards to a new
`models/<UTC time>Z-<6 hex>/` directory and publishes them by saving the manifest (an atomic
replace). A failed or interrupted run deletes its directory and leaves the manifest, and the
bundle it names, untouched. After a successful run the bundle the manifest named before is kept,
because a server started on it may still read its files: the Rust engine reads the ranker lazily.
Older bundle directories (by name pattern) and the legacy flat `models/{prune,ranker}.cbm[.json]`
files are deleted then. Nothing else in `models/` is deleted.

Evidence: the 2026-12-18 audit (Discussion #255, A10). A failure after the new prune model was
written left it paired with the old ranker and card, and inference refused the project ("stage-1
pruning model differs"). `tests/test_retrain_atomic.py` injects failures at every boundary:
before pruning, after the prune model, `KeyboardInterrupt`, and after both cards before the
manifest save.

Limit: retention is one generation. A server that started on bundle N-2 and is still running
when two more trainings finish can lose the ranker file its Rust engine reads lazily. It falls
back to Python under `LINCE_BATCH_ENGINE=auto`, or fails under `rust`, until it restarts.

Reopen if: servers reload models while running, or long-lived servers routinely outlast two
retrainings; either calls for reference counting or an explicit `lince gc`.

## 2026-12-21: `lince train` reads the prior's sources and stops when one is missing or changed

Status: active

Decision (#249): to keep held-out labels out of every prior a training run measures with,
`lince train` must know which documents built the prior. It reads every source the manifest
records (`prior.sources`: absolute path and sha256) and matches documents by content
(`lince.project.corpora.doc_key`). A source whose sha256 equals the training or dev file's is
taken from that file. Any other source that is missing, or whose fingerprint changed, stops
training with a `ProjectError` naming `lince prior DIR CORPUS...` as the recovery. This holds for
sources unrelated to the training corpus too, and for projects moved to another directory or
machine, because paths are absolute.

Evidence: the 2026-12-18 audit (Discussion #255, A6). With the automatic split, the eight held-out
mentions scored 100% because their own labels were in the prior, and 0 of 8 had a candidate
without them. A file fingerprint missed a subset of the prior corpus, so cross-fitting turned off.
`tests/test_training_leakage.py` pins the fixed behaviour. Before, a missing or changed source
was read only when cross-fitting (the train file's fingerprint matched), and a missing one failed
there with a bare file error.

Cost: every training run reads and hashes each prior source once more. A run with dev documents
in the prior also builds one more prior per feature stage (prune and ranker).

Reopen if: the manifest stores per-document keys at `lince prior` time, so training no longer
needs the source files; or projects are expected to move between machines, which would call for
paths relative to the project.

## 2026-12-18: The execution audit of 2fd0b29 found ten defects that the gate passes; each has its own fix issue

Status: active

Finding: `make check` passes on 2fd0b29 (1,015 passed, 1 skipped, 96.24%), but an hour of
targeted runs on synthetic KBs reproduced ten defects. Review:
`docs/reviews/2026-12-18-execution-audit/report.md` (research archive), with each claim checked
in `claims.md` beside it. Discussion #255 has the summary.

Measured defects, each with a fix issue. Each fix PR must add a synthetic regression test and
show it failing on 2fd0b29 before the fix:
A1 stats and delta writes share a DuckDB connection (#244); A2 a stale cached index after the
prior weights change (#245); A3 a fold prior left after a cross-fitting failure (#246); A4 a
committed delta never published (#247); A5 a memory-mapped Rust snapshot changes under a file
rewrite (#248); A6 the automatic holdout leaks through the prior (#249); A7 a response reports
an older KB version than its labels (#250); A8 retention deletes running job records (#251);
A9 malformed path fields return 500 (#252); A10 a failed retraining breaks the previous model
(#253).

Hypotheses, not adopted: graph, index and artefact generations should be captured as one state
(A5, A7); multi-file state changes should be staged and published atomically (A4, A10). A6 does
not estimate any inflation of the published AIDA scores, which use the fixed AIDA splits.

Accepted limits, not defects: a job record left `running` by a killed process stays `running`
(`docs/own-kg.md`); a KB with a higher version than the model card passes the card check with a
warning (this file, model card entry). Open for a product decision: `delete_entity` keeps the
entity's prior row, so a prior-based linker can still return it.

Checks that found nothing: 779 stateful seeds (35,037 SQL/index comparisons), 784,900
documents of Python/Rust candidate parity, 4,012,800 parser triples, and HTTP soaks of 757,604
(Python) and 1,034,013 (Rust) entity results with deltas committed during the load. All had 0
failures.

Reopen if: a fix issue closes without its regression test, a later audit reproduces any of
A1 to A10 on a revision after its fix, or real AIDA numbers turn out to depend on the A6 leak.

## 2026-12-17: ReFinED's prior is worth at most about 0.7 points of config D's testb over a Wikipedia one

Status: active

Finding (#215): config D was trained on a KB copy whose p(e|m) comes from the anchor links of the
English Wikipedia dump of 2026-12-01 (`scripts/build_wiki_prior.py`, the three files' sha1 in its
`SHA1` table; title -> Q-id from the dump's own `page_props`; no AIDA, YAGO or ReFinED file read).
After `load_pem` the prior holds 15,866,176 (key, entity) pairs over 11,864,981 keys (ReFinED's:
16,081,769 pairs). Seeds 0 and 1, `experiments/prior_wiki/results.md` against the control
`experiments/prior_refined/results.md`:

| variant, prior | testa | testb | KORE50 | Reuters-128 | OOD pooled |
|---|---|---|---|---|---|
| `base`, ReFinED | 92.07 ± 0.29 | 90.11 ± 0.35 | 57.80 ± 1.50 | 79.97 ± 0.46 | 75.86 ± 0.09 |
| `base`, Wikipedia | 91.16 ± 0.06 | 89.89 ± 0.00 | 63.83 ± 1.00 | 80.21 ± 0.34 | 77.17 ± 0.09 |
| `noprune`, ReFinED | 91.70 ± 0.17 | 90.33 ± 0.34 | 62.06 ± 0.50 | 79.08 ± 0.11 | 75.92 ± 0.00 |
| `noprune`, Wikipedia | 91.06 ± 0.02 | 89.65 ± 0.05 | 63.83 ± 2.01 | 81.50 ± 1.26 | 78.22 ± 0.65 |

Rule fixed before the run (#215 comment 7777319651), on `base`: a testb gap within 2 pooled seed
sd of 90.11 lifts the caveat of the 2026-12-15 entry for the headline. Pooled sd
sqrt((0.354² + 0²) / 2) = 0.25, band 0.50, gap 0.22: inside the band, so by the rule the caveat
is lifted for `base`.

That verdict is narrower than it reads. `base` keeps the prune model fitted with ReFinED's prior.
Without it (`noprune`) the testb gap is 0.68 against a band of 0.49 (pooled sd
sqrt((0.34² + 0.05²) / 2) = 0.24), outside the band, and the testa gap is 0.64 (0.91 on `base`).
The prune model is not what lowers testa. The wiki `base` sd of 0.00 is a coincidence: both seeds
score 3973 of 4420, while they differ on testa (4278 vs 4282), KORE50 and Reuters-128. That halves
the pooled variance; with a pooled sd of 0.35 the band would be 0.70 and hold the `noprune` gap too.

Conclusion: ReFinED's prior, whatever its "AIDA means" source holds, is worth about 0.2 to 0.7
points of config D's testb and 0.6 to 0.9 of testa over an AIDA-free Wikipedia prior. Published
AIDA numbers carry that bound instead of an open caveat. Out of domain the Wikipedia prior does
no worse: KORE50 +6.03 and OOD pooled +1.31 on `base` (reported only, nothing chosen on them).
The generated note about ReFinED's prior in `experiments/prior_wiki/results.md` was replaced by
hand, since that KB copy does not use ReFinED's prior; the other notes and the README carry this bound.

Reopen if: a later dump or another anchor normalisation moves the `noprune` testb gap past 0.7,
three or more seeds put the `base` gap outside its band, or the prior is shown to see AIDA text
some other way (Wikipedia articles quoting the CoNLL news are not excluded).

## 2026-12-16: The refresh path streams `fine_type_rows` on the bounded instance when it needs every row

Status: active

Question (#230): does the refresh path's `fine_type_rows` fit in memory when a refreshed entity
is a class and every row is needed? Decided: not as it was. It fetched every `types` row as a
tuple and built a set per entity, and on 41.3M synthetic rows the guard stopped it at 6.57 GiB
after 3.2 s. That path now uses `InstanceTypes` on a `Bounded` instance next to the KB file:
every row comes back as a CSR from Arrow batches (`TypeRows.csr`), and the refresh finds the
changed rows by comparing it with the stored CSR in numpy (`refresh._changed_rows`, about 32
bytes per stored index while it runs, after the bounded instance has closed; measured with
tracemalloc at 200k indices in review, so about 1.3 GB at 41M). When no touched id is a class,
the common case, the rows are read on the KB connection as before: the class `DISTINCT`, a join
with the class entities and the touched ids' rows. Each of those holds the classes or the
touched rows, never a full table. A bounded instance fed by streams was tried for this case and
took 3.6 s at 2.12 GiB against 0.13 s at 0.38 GiB for the old queries at 41.3M rows
(`bench/results/type_ids_bounded.json`), so it was dropped. Unlike the old queries, a `NULL` in
`types.type` no longer empties every row.

Evidence: `tests/test_type_stream.py` compares `fine_type_rows` with the old tuple version (a
frozen reference, as is `old_rows` in `bench/type_build.py`) on the synthetic KB under three
vocabulary settings and on the toy KB. It covers instance ids, no ids, untyped ids, a class among
the ids, and all rows. Rows match, and the CSRs match byte for byte. A `NULL` type leaves the
rows as they were. `_changed_rows` is checked against a row-by-row comparison, including rows
past the old end. The refresh tests in `tests/test_incremental_refresh.py` pass unchanged.
`bench/type_build.py --builds rows-old,rows-new` (every row, root class touched, own lock, 6 GiB
guard; `bench/results/type_rows.json`):

| `types` rows | old s | old peak GiB | new s | new peak GiB |
|---:|---:|---:|---:|---:|
| 11.5M | 7.68 | 3.69 | 1.70 | 1.42 |
| 41.3M | stopped by the guard at 6.57 GiB after 3.2 s | | 6.13 | 4.04 |

At 11.5M rows both wrote the same digest. With every DuckDB connection capped at 3GB, the guard
stopped the old path at the same point (7.0 GiB after 3.2 s, `type_rows_capped.json`); the likely
reading is that the Python tuples, not DuckDB, set its peak. The few-ids case with the shipped
code (`--builds ids-old,ids-new`, five touched instances, `bench/results/type_ids.json`): 0.06 s
at 0.26 GiB against 0.05 s at 0.21 GiB at 11.5M rows, and 0.17 s at 0.58 GiB against 0.12 s at
0.38 GiB at 41.3M, with the same digests. A first run, whose class filter lacked a `DISTINCT`,
took 0.53 s at 0.80 GiB at 41.3M.

Reopen if: a refresh that touches a class on the real DBpedia KB passes about 5 GiB, or a
touched class changes so many rows that the published patch itself no longer fits, or the
few-ids queries on the KB connection pass about 1 GiB on a real KB.

## 2026-12-16: Bounded DuckDB steps run on an instance of their own, not on the KB connection

Status: active (amends the two entries below on where the 4GB, 2-thread bound applies)

Question (#231): may the prior merge and the fine-type build bound DuckDB by setting
`memory_limit` and `threads` on the KB connection and restoring them? Decided: no. DuckDB keeps
both settings per instance, so during the step every connection to the KB, serving included,
ran with 4GB and 2 threads; two overlapping steps restored each other's saved values; and the
restore was approximate ("3GB" reads back as "2.7 GiB"). `kb.limits.Bounded` now opens a
file-backed DuckDB instance in a temporary directory with its own limit, 2 threads and a spill
directory, and the joins, sorts and aggregates run there. The KB file cannot be attached by a
second instance in the same process (DuckDB refuses: "Unique file handle conflict"), so KB
tables arrive as Arrow streams of plain scans run on the KB connection. Nothing is set on the KB
connection, so there is nothing to restore. The prior's `pem` rows are computed on the bounded
instance (`ingest.pem_query`) and streamed into the KB (`ingest.store_pem`).

One step stays on the KB instance: `CREATE INDEX idx_pem_key`, run after the bounded instance
has closed. An ART index build cannot spill, so a limit on it only turns a large index into an
error. `bench/pem_index.py` (`bench/results/pem_index.json`, DuckDB 2.0.1, synthetic keys of 10
to 17 bytes, 2 threads, own lock):
- 3M keys under a 100MB limit fail with "failed to pin block".
- 12.5M keys (the `pem` size of the 5M synthetic KB): 2.2 s, 1.15 GiB over the peak before the
  index.
- 24M keys (Wikidata5M's `pem` size): 4.5 s, 2.23 GiB.

Not measured: the peak with a real KB loaded. The KB instance keeps its own limit (DuckDB's
default, 80% of RAM) next to the bounded instance's 4GB, so the two add rather than share one
bound. The bounded instance's disk use is not capped (no `max_temp_directory_size`) or recorded;
it holds a copy of `types` and `entities` for the type build. A process killed during a step
leaves a `.bounded*` directory beside the prior or the type index; nothing removes it.

Evidence: `tests/test_kb_limits.py` checks that the KB connection and a second cursor keep their
own settings while a bounded instance runs, that an exception leaves no files and closes the
instance, and that overlapping and concurrent instances keep their own limits.
`tests/test_type_stream.py` and `tests/test_prior.py` read the settings inside the build from both
sides: on the code before this change the KB connection saw `('3.7 GiB', 2)`, now its own
`('5.5 GiB', 3)`. `tests/test_prior.py` also compares the `pem` table with `KnowledgeBase.load_pem`
on the same Parquet (p to a relative 1e-12, a parallel sum). Benchmarks, each holding the KB lock:
- `bench/type_build.py --rows 36000000 --builds new` (41.3M rows): 13.1 s, 4.24 GiB peak, the same
  digest as before (`bench/results/type_build_instance.json`; 14.7 s, 4.14 GiB on the KB connection).
- `synth_scale.py prior` at 1M (2.50M alias pairs), one run per side per round
  (`bench/results/prior_instance.json`). First round (`514f15f`): merge 2.45 s at 1.89 GiB,
  against 2.95 s at 1.84 GiB on main. Second round (`ca83ddc`, the index after the instance
  closes): 3.67 s at 1.81 GiB, against 8.92 s at 1.50 GiB on main. Timings move a lot between
  rounds on this shared machine. The peak is 0.06 to 0.31 GiB higher than main's. In both rounds
  `bench/prior_parity.py` finds the same 2,500,795 prior and pem rows, with the largest p
  difference 5.1e-16 and 5.7e-16.

Reopen if: DuckDB gains per-connection memory or thread limits, or allows a second instance to
read the KB file, or the `pem` index build on Wikidata5M passes about 3 GiB (the 2.23 GiB of 24M
synthetic keys plus a third, since real keys are longer and less regular), or a step with the
real KB loaded pushes the 16 GB machine into swap.

## 2026-12-16: Config D's out-of-domain gap is recall on Reuters-128 and short documents on KORE50, not NER tags

Status: active

Finding (#216): on Reuters-128, 10.66 of the 20.03 error points are golds that never reach the
ranker (testa: 1.11); with the gold scored, D ranks it wrong in 10.5% of mentions against 6.9% on
testa. KORE50 loses 17.02 points to recall and ranks 30.3% wrong. The share of mean |SHAP| per
feature group moves by at most 1.5 points except `gnn_coh` on KORE50 (+4.4) and `mention` (-2.3
on KORE50, -2.8 on Reuters-128: the NER tag, which testa with its tags hidden reproduces, -3.3).
KORE50's golds have lower collective support than testa's (`ppr` -1.93 sd, `gnn_coh_w` -1.82 sd).
Hiding every NER tag on testa costs 0.32
points, so the tag-free OOD input is not the cause. Evidence:
`docs/spikes/2026-12-16-config-d-ood-transfer.md`, `bench/results/ood_shift/report.md`
(`bench/ood_shift.py`). Follow-ups #237 (short training windows) and #238 (company-suffix retry).

Reopen if: a change to candidate generation or the prior moves Reuters-128's recall misses, or a
model other than config D becomes the default.

## 2026-12-16: The exact-match key is `KEY_SQL` / `sql_key`; `label_key` is removed

Status: active

Question (#229): `core.text.label_key` (NFKD) and `KEY_SQL` (DuckDB `strip_accents`, canonical
NFD) disagree on compatibility characters: "ﬁsh", "m²", "Ⅻ", fullwidth "ＡＢＣ１", "™", "ǅ".
Which is right? Decided: `KEY_SQL`, computed in Python by `sql_key` and in Rust by
`duck_key_impl`. Every stored key already uses it: `labels.key` (ingest and versions), the `pem`
table (`load_pem`), the alias prior (2026-12-16 entry below) and the index hashes the Python and
Rust lookups probe. After #228 nothing called `label_key` but its own parity test, so it is
removed from `core/text.py` and from `lince_core` (`py_label_key`, the binding and the stub),
not changed. No stored key changes and nothing needs a rebuild.

Evidence: `tests/test_text_key.py` checks `sql_key` and `sql_tokens` against DuckDB's `KEY_SQL`
and `TOKENS_SQL` on those characters ("ﬁsh" stays "ﬁsh", "™" gives "", "ǅ" gives "ǆ"). The same
test with the old `label_key` in place of `sql_key` fails on ﬁsh, m², Ⅻ, ＡＢＣ１, ™, Acme™ and ǅ.

Reopen if: lookup should fold compatibility characters (a query "fish" finding a label "ﬁsh").
That changes `KEY_SQL`, so `labels.key`, `pem`, the prior and the index must all be rebuilt.

## 2026-12-16: The fine-type index is built by streaming a DuckDB join, not from row tuples

Status: active (the bound is amended by 2026-12-16 "Bounded DuckDB steps run on an instance of
their own, not on the KB connection")

Question (#190): does `build_type_index` fit in 16 GB on the full DBpedia KB (36.4M `types`
rows)? Decided: yes on a synthetic table of that size; no real DBpedia build was measured.
`InstanceTypes` (`artefacts/types.py`) keeps only the
class hierarchy in Python (classes and their parents, a few thousand rows), registers the
ancestor closure as a DuckDB table and joins it with `types` in SQL. Class counts come from one
`GROUP BY`, and the CSR is filled from Arrow batches of (entity, vocabulary index) sorted by
entity. The old build fetched every row as a tuple, then built a second list and a set.
`choose_vocab` picks the vocabulary in both paths, so the rule is unchanged. The step runs
under `kb.limits.bounded` (moved there from `project/prior.py`): DuckDB 4GB and 2 threads on the
KB connection, restored afterwards. A `NULL` in `types.type` is ignored; before, it made the
instance filter's `NOT IN` match nothing and emptied the vocabulary.

Evidence: `tests/test_type_stream.py` compares `vocab.json`, `indptr.npy` and `indices.npy` byte
for byte with the tuple-based build (kept in the test) on the toy KB and on a synthetic KB with a
cyclic class hierarchy, a class typed as an instance of another class, untyped entities and a type
that is not an entity, under four vocabulary settings (size, min count, max fraction, hops).
Mutants that widen the index dtype, drop the instance filter or reverse the index order fail it.
Other tests check the bound during the build, the restored settings, and a `NULL` type.
`bench/type_build.py` builds a synthetic `types` table with no KB: 760 classes in a 4-ary tree,
instances typed with a class and all its ancestors, about 5.7 rows per instance. Each build runs
in its own child, stopped at 6 GiB RSS or 15% free memory. The table below
(`bench/results/type_build.json`) ran the code of PR #232 at `936291a`, before the bound, with
every DuckDB connection capped at 3GB by the bench (`--duckdb-memory 3GB`). Both builds wrote
identical files at every size.

| `types` rows | instances | old s | old peak GiB | new s | new peak GiB |
|---:|---:|---:|---:|---:|---:|
| 1.15M | 0.2M | 1.67 | 0.85 | 0.67 | 0.43 |
| 11.5M | 2.0M | 45.5 | 5.30 | 1.85 | 1.68 |
| 41.3M | 7.2M | 511.5 | 5.18 | 12.9 | 3.19 |

The old build at 41.3M rows did not reach the guard (5.18 GiB) but took 511 s with free memory
down to 29%. It used less memory there than at 11.5M, so it was probably paging. The new build's
peak follows the DuckDB limit and the CSR arrays (7.2M entities, int16 indices). The shipped
code at `f9591a2` (its own 4GB bound, no bench cap) at 41.3M rows: 14.7 s, 4.14 GiB peak, the same
digest (`bench/results/type_build_bounded.json`).

Reopen if: a real DBpedia build (`lince build` with types; unmeasured, the numbers above are
synthetic) passes about 5 GiB on this step, or the
refresh path needs the full set of rows: `fine_type_rows` in `artefacts/build.py` still fetches
tuples, and every row when a refreshed entity is itself a class (#230).

## 2026-12-16: The alias prior is merged in DuckDB, keyed by `labels.key`

Status: active (the bound is amended by 2026-12-16 "Bounded DuckDB steps run on an instance of
their own, not on the KB connection")

Question (#187): must the alias prior be built in Python dicts? Decided: no. `load_prior` writes
the alias part (one row per label and entity, `labels.key` as the key) to Parquet with DuckDB.
One query then merges it with the corpus counts and writes `prior.parquet`. Cross-fitting
writes the alias file once and reuses it for every fold (`fold_priors`). Keys are `KEY_SQL`, the
key `load_pem` stores and queries compute (`sql_key`). The dict merge keyed by `label_key`, which
applies NFKD and so also folds compatibility characters: "ﬁsh" to "fish", "m²" to "m2", "Ⅻ" to
"xii", fullwidth forms to ASCII, "™" to "tm". For labels and surfaces with those characters the
new prior differs from the old one: they keep their own key, and a "™"-only surface is dropped.
`KEY_SQL` is the right key, because lookup matches on it; under `label_key` such a group got one
mention, which `load_pem` then re-keyed, so the other surfaces found no prior at all. Ties for
the representative surface of a key go to the smallest string, compared on the summed count
rounded to 1e-9 so a parallel sum cannot break a tie. `load_pem` keys by the same `KEY_SQL`, so a
tie never changes the `pem` table. The merge runs under a DuckDB limit of 4GB and 2 threads
(`lince prior --memory-limit`, also on the build and cross-fitting paths), then restores the
connection's settings; DuckDB's default is 80% of RAM and every core.

Evidence: `tests/test_prior.py` compares the output with a dict merge keyed by `sql_key` (kept
in the test) on the toy KG with accents, punctuation-only surfaces, a URI outside the KB, an exact
tie, compatibility characters ("ﬁsh", "™") and alias weight 0. Counts agree to a relative 1e-12,
the mention is the smallest of the tied top surfaces, and `pem` sums to 1 per key. Mutants that
flip the tie order, change the `log1p` weight or drop the empty-key filter fail it. On synthetic
1M and 5M KBs (ASCII labels, where both keys agree), `bench/prior_parity.py` finds the same prior
and pem rows as the old code (largest p difference 5.7e-16) and the same mention for every key.
`synth_scale.py prior` (bench/results/synth_scale.md, "Prior"):
- 1M: 1.9 to 2.3 s and 1.86 to 1.89 GiB peak, against 8.8 to 9.0 s and 2.98 to 2.99 GiB.
- 5M, DuckDB limit 2 GB: merge 31.5 s at 3.08 GiB, against 124.9 s at 4.80 GiB.
- 5M, DuckDB limit 5 GB: 20 to 31 s, against 60 to 256 s for the old merge, with one old run
  stopped at the 8 GiB guard.
- 5M with no flags (the 4GB, 2-thread default): merge 37.6 s, phase 38.8 s, 3.65 GiB peak.
With a 5 GB limit the new merge peaked at 5.9 to 6.4 GiB. DuckDB fills the budget it is given,
which is why the merge sets its own. Wikidata5M (24M labels) under the default is unmeasured.

Reopen if: a 24M merge under the 4GB default passes about 6 GiB RSS or spills too slowly, or
lookup stops keying by `KEY_SQL`.

## 2026-12-16: `lince annotate --mmap` maps the KB on request; the heap load stays the default

Status: active

Question (#208): should `lince annotate` memory-map the KB as `serve --mmap` does, and is it
slower when it does? Decided: `--mmap` (or `LINCE_MMAP=1`) maps the index, CSR and dense vectors;
the default stays the heap load. Use `--mmap` when the 6 GiB heap load would not fit beside
other processes, such as a served KB, where AGENTS.md keeps a second process under 4 GiB. On an
otherwise idle machine, use either one.

Evidence: `bench/annotate_cost.py --modes heap,mmap_ballast,mmap --rounds 3` (results in
`bench/results/annotate_mmap.json`), base `9b37f73` with this change uncommitted, KB
`data/kb/wd5m.duckdb`, card `ranker_combo_D_s0`, Rust engine, `annotate` defaults (batch 256, 10
threads). `mmap_ballast` is mapped with 4 900 MiB of random bytes held by helper processes (the
heap-minus-mapped peak footprint of #207), so the system has as much free memory as in a heap
run. Mode order is rotated between rounds. The URI digests are equal in all nine runs per
corpus, and `tests/test_annotate.py` checks Python and Rust predictions with and without
`--mmap`. That test's Rust run has no dense stage (the toy project has no local model2vec
encoder), so a mapped dense stage under Rust is covered only by the bench digests. Values are
per round.

| corpus | KB | lowest free memory | wall s | user CPU s | sys CPU s | major faults | peak footprint |
|---|---|---|---|---|---|---|---|
| AIDA testb x100 (23 100 docs) | heap | 31, 58, 33% | 35.0, 30.0, 30.3 | 194, 197, 193 | 6.8, 4.2, 6.4 | 21k, 12k, 21k | 6.0 GiB |
| same | mmap + ballast | 31, 32, 33% | 39.2, 38.5, 33.4 | 197, 197, 192 | 8.9, 8.8, 5.8 | 290k, 380k, 242k | 1.1 GiB |
| same | mmap | 69, 66, 72% | 32.6, 31.8, 28.0 | 194, 194, 192 | 3.1, 3.1, 2.3 | 94k, 37k, 83k | 1.2 GiB |
| synthetic, 200 000 short docs | heap | 33, 33, 56% | 77.9, 71.8, 53.1 | 388, 383, 381 | 26.4, 24.7, 8.1 | 69k, 55k, 61k | 5.8 GiB |
| same | mmap + ballast | 32, 33, 32% | 89.1, 83.0, 87.0 | 388, 388, 383 | 40.4, 45.2, 46.7 | 1.64M, 1.27M, 1.59M | 1.0 GiB |
| same | mmap | 70, 74, 64% | 55.8, 52.9, 54.9 | 386, 386, 385 | 5.3, 6.6, 6.9 | 108k, 339k, 243k | 1.0 GiB |

Measured: the engine does the same work in every mode (user CPU within 2%). At equal free
memory, about 32%, the mapped KB was slower in every pair: 12 and 10% on testb (rounds 0 and
2) and 14 and 16% on the synthetic corpus (rounds 0 and 1). In the other round of each corpus,
heap had 56 to 58% free and the gap was 28% and 64%. The lowest free memory was matched in
those pairs, but the mean ran 6 to 10 points lower with the ballast (35 to 41% against 42 to
50%), which biases against mmap: 10 to 16% is an upper bound. The cost shows as major page
faults and sys CPU: on the synthetic corpus 1.3 to 1.6 M faults against 55 to 69 k and 40 to 47
s against 25 to 26 s, on testb 242 to 380 k faults against 12 to 21 k. Under pressure the OS
drops mapped pages and reads them again. Without the
ballast, the mapped run left 64 to 74% free and was as fast as heap or faster (synthetic 53 to
56 s against heap's 72 to 78 s at 33% free, and 53 s at 56% free). Heap itself slowed by
about 40% between 56% and 33% free. The host was shared: the mean one-minute load average was
14 to 23 on 10 cores (`mean_load_1m`), which is why wall times are compared within a round and
next to CPU seconds. An earlier run of the same comparison, before the CPU and load columns
existed, had loads of 16 to 26 and walls from 53 to 275 s for one mode
(`bench/results/annotate_mmap_contended.json`). It is not used for the numbers above.

Reopen if: mapped runs need to match heap under memory pressure (a prewarm with `MADV_WILLNEED`, as
`serve --mmap` does, was not measured here), or the default should follow free memory.

## 2026-12-16: The gated cross-encoder second stage is not adopted over config D

Status: active

Decision (#7): no gated cross-encoder on top of config D. The `quality` profile
(`RerankingDisambiguator`, opt-in per project, default off) stays as it is, and no threshold or
weight for config D is recorded for it.

Evidence: the rule was posted before the run
(https://github.com/dnasc/lince/issues/7#issuecomment-7768381321). Adopt only if the mean testa
gain over D seeds 0 and 1 is at least +0.30 pt and the pooled KORE50 + Reuters-128 gain is not
negative. The cross-encoder is `data/kb/rerank/minilm6b`, fine-tuned on AIDA train by the code
of 2026-12-08 with no teacher; its exact command is not recorded (provenance in the results). The
grid (gate share of testa mentions by top score x weight) chose share 10% and `w` 0.5, which
fails both conditions:
- testa: +0.22;
- pooled OOD: -0.39 (KORE50 +2.83, Reuters-128 -1.13).

testb, reported once: +0.19. Throughput on testb fell from 45.6 to 5.25 docs/s.
`experiments/gated_rerank/results.md`, `bench/gated_rerank.py`. The headroom was there: #213
counts +2.81 pt of rerankable testa errors under that cut
(`docs/reviews/2026-12-16-config-d-errors/report.md`). This cross-encoder recovers under a tenth
of it.

An LLM reranker was out of scope (it sends text to an outside service and costs money). This
result alone does not show that one would clear the rule; it would face the same testa bar.

Reopen if: a cross-encoder trained on D's own candidates (not team_yeti's) or a larger local
model clears +0.30 on testa without losing OOD, or the gated path's per-document description
lookup is made cheap enough that a smaller gain is worth it.

## 2026-12-16: Under `LINCE_BATCH_ENGINE=auto` any failure to build the Rust engine falls back to Python

Status: active

Decision (#203): fallback, not refusal. `make_rust_engine` turns every exception from the engine
build into the `ValueError` its callers already treat as "cannot be built": under `auto` the
server (`Linker._snapshot`) and `lince annotate` (`open_engine`) switch to the Python
`Disambiguator` and log why; under `rust` the server still answers 500 with the cause, and
`annotate --engine rust` still refuses. `GET /health` reports `engine: "python"` and the cause in
`engine_fallback`, prefixed with the exception type. Before, only `RuntimeError`, `OSError` and
`KeyError` were converted.

Evidence: with `models/ranker.cbm` deleted after the toy project's Python disambiguator had
loaded it, the lazy build raised `_catboost.CatBoostError: Model file doesn't exist`, which no
caller caught: every `POST /disambiguate` answered 500 and retried the build, while Python could
have answered. `tests/test_single_rust.py::test_a_ranker_missing_at_the_lazy_build_falls_back_under_auto`
fails on that traceback before the change; after it, the request answers 200 on Python and
`/health` names `CatBoostError` and `ranker.cbm`. Refusal was rejected: `auto` already means
"Rust when possible", the existing artefact checks fall back the same way, and a programming
error in the build now shows in the log and in `/health` rather than as a 500 on every request.

Reopen if: a build failure must not be masked under `auto` (e.g. an operator wants Rust or
nothing; that is `LINCE_BATCH_ENGINE=rust`), or the fallback hides a defect that a test of the
Rust build would otherwise catch.

## 2026-12-15: `lince annotate` stays as it is: on config D the engine takes 95% of the loop, table and Parquet 3%

Status: active

Question (#188): what does `lince annotate` cost end to end on config D, and how much of it is
building the Arrow table (`predictions_table`) and writing Parquet rather than the engine?
Decided: neither is worth changing; the 20% threshold set in #188 for a follow-up is not reached.

Evidence: `bench/annotate_cost.py` (results in `bench/results/annotate_cost.json`), commit
`ee7d340` (clean tree), KB `data/kb/wd5m.duckdb`, card `ranker_combo_D_s0`, Rust engine, `annotate` defaults
(batch 256, 10 threads, 100 000 documents per part), two rounds, one child process per run
under the KB lock, heap and mmap order swapped between rounds. Heap is what `lince annotate`
does today (`Project.kb` loads the index with `mmap=False`, and the CLI has no option for it);
mmap maps index, CSR and dense vectors as `serve --mmap` does, which is what an annotate option
(#208) would give. Each child calls the real `annotate_corpus` and wraps `RustEngine.predict`,
`predictions_table` and `ParquetWriter.write_table`/`close`; the digest of the predicted URIs
is the same in all four runs of a corpus.

| corpus | KB | docs/s (wall) | engine | table | write | other | table+write of wall | peak footprint | peak RSS |
|---|---|---|---|---|---|---|---|---|---|
| AIDA testb x100 (23 100 docs, 561 400 mentions) | heap | 684, 601 | 95.1% | 1.7, 1.6% | 0.8, 0.9% | 2.4, 2.5% | 2.4, 2.3% | 6.0 GiB | 3.6, 3.5 GiB |
| same | mmap | 758, 668 | 95.0, 94.8% | 1.7, 1.9% | 0.9% | 2.5, 2.4% | 2.4, 2.7% | 1.2 GiB | 5.0, 4.8 GiB |
| synthetic, 200 000 short docs (998 883 mentions) | heap | 3 191, 3 190 | 94.8, 94.6% | 1.6, 1.8% | 1.2% | 2.4% | 2.7, 2.8% | 5.8 GiB | 4.6 GiB |
| same | mmap | 3 041, 3 451 | 95.1, 94.7% | 1.5, 1.7% | 1.1, 1.2% | 2.3, 2.4% | 2.5, 2.8% | 1.0 GiB | 5.7 GiB |

Engine, table, write and other are shares of the streaming loop. "Engine" is the whole
`RustEngine.predict` call, so it includes the Python-side marshalling around `annotate_batch`
(`annotate_args` per document, `eng.uri` per prediction); "other" is mostly reading the JSONL
corpus. Setup before the loop (corpus hash, KB load, engine build) took 1.1 to 2.6 s per
run. Peak footprint is `ri_lifetime_max_phys_footprint`, peak RSS `ru_maxrss`; with mmap the RSS
counts the mapped index pages the OS can drop, so the footprint is the number to compare: the
heap load holds about 6 GiB, the mapped one about 1.2 GiB, for the same URIs.

Measured, not decided here: docs/s does not separate heap from mmap. Heap was about 10% slower
on testb and between the two mmap runs on the synthetic corpus, while mmap itself moved by 12
to 13% between rounds; the heap runs left 30 to 39% of memory free against 51 to 61% for mmap.
An earlier run on `3e04734` with the bench uncommitted gave the same URI digests and the same
split (table plus write 2.6 to 3.4% of wall).

Reopen if: the engine gets about five times faster (table plus write would then pass 15% of the
loop), the output schema grows per mention (for example candidate lists), or a profile without
the Rust engine is the one in use.

## 2026-12-15: The lexical CBD context group (`cbd`) does not earn its place over config D; it stays off

Status: active

Decision (#43): the `cbd` group stays in the code, off by default (`Settings.cbd_path` is None).
It is ablatable with `lince experiment` (`+cbd`), and the Rust engine refuses it
(`rust_blockers`). No profile or card switches it on. This is a negative result.

What it is: MAG's context index (#37). For each entity, `scripts/build_cbd.py` builds a bag of
tokens from the first 400 characters of its description and the shortest main label of each
out-neighbour. On Wikidata5M that is 4.69M entities, 2.85M distinct tokens and 168M postings:
890 MB in `data/kb/cbd`, built in 14 min under 3.5 GB RSS. Its columns, all from BM25
(k1 1.2, b 0.75), score the candidate's bag against the tokens of the document's other mention
surfaces (its own surface is left out):
- `cbd_bm25`: the score;
- `cbd_rank`: its rank among the mention's candidates;
- `cbd_gap`: its gap to the mention's best.

Evidence: the rule was posted before the run
(https://github.com/dnasc/lince/issues/43#issuecomment-7742473151). Keep the group only if mean
testa(`+cbd`) − mean testa(base) ≥ 0.5 points over seeds 0–2, and the worst `+cbd` seed beats the
best base seed.

Run `experiments/cbd_context.yaml` (results in `experiments/cbd_context/`). Base is config D,
retrained on AIDA train. Testa decides; in-KB accuracy is the mean over 3 seeds. testb and the
OOD corpora were scored once per variant in this single run, and none of them was used to choose.

| variant | testa | testb (report) | OOD pooled (report) |
|---|---|---|---|
| D (base) | 91.97 (91.86 / 92.27 / 91.78) | 90.02 | 75.53 |
| D + cbd | 91.93 (92.03 / 91.88 / 91.88) | 90.34 | 75.44 |
| D − dense | 92.33 | 90.38 | 75.96 |
| D − dense + cbd | 91.80 | 90.17 | 75.35 |

- The rule fails on both counts: Δ testa is −0.04, and the worst `+cbd` seed (91.88) is below the
  best base seed (92.27). The testb change (+0.32) is within seed noise and was not used to choose.
- Ablation: with the dense columns removed, adding `cbd` lowers testa by 0.53, so the lexical
  context does not replace the dense one on AIDA. The same table shows D − dense 0.35 above D on
  testa. That is under the 0.5 noise floor and it was not a decision variant here. Any decision
  about the dense columns would need its own rule.
- Cost if switched on: a 890 MB mmap artefact, a Python-only engine, and three more columns in the
  feature cache.

Reopen if: a KB with richer descriptions or neighbour labels than Wikidata5M's (for example DBpedia
abstracts, the text MAG indexed) is the target. Also reopen if a corpus where dense context is
unavailable (no encoder) needs a context signal.

## 2026-12-15: Project priors run dense retrieval for every mention (no `dense_gate`)

Status: active

Decision (#175): `lince train` sets `dense_gate` to 1.01 (`TrainConfig.dense_gate`). Because
p(e|m) <= 1, the gate never closes, and a project with `dense_k` > 0 retrieves densely for every
mention. With the project default `dense_k: 0` the setting does nothing. `Settings.dense_gate`
stays 0.9, so config D on ReFinED's `pem` is unchanged. The Rust engine already takes any
`dense_gate`, and the model card pins it. `config_hash` leaves `dense_gate` out at its default,
so an existing project does not look changed, but retraining it moves its gate from 0.9 to none
unless its config sets `train.dense_gate: 0.9`.

Why: the gate closes when a mention's best p(e|m) reaches 0.9. ReFinED's p(e|m) is calibrated.
The alias term of `lince prior` is not: it gives p = 1 to every key that only one entity
carries, so the gate closes without evidence.

Evidence: the rule was posted before the runs
(https://github.com/dnasc/lince/issues/175#issuecomment-7737433258). Config D, no stage-1 cut,
ranker retrained on AIDA train. Cells are AIDA testa in-KB accuracy over seeds 0 and 1, with gold
among the ranker's candidates in brackets. G0 is the 0.9 gate and G1 has no gate. G2 is a gate
keyed on counts: it closes only when a `pem` entry with p >= 0.9 has count >= 1. G2 was a
Python-only prototype (`Settings.dense_gate_count`, commit 5eef1e2) and was not kept.

| prior (Wikidata5M KB copy, `scripts/prepare_prior_kb.py`) | G0 gate 0.9 | G1 no gate | G2 count gate |
|---|---|---|---|
| alias only | 70.82 ± 0.00 (72.1%) | 82.19 ± 0.06 (88.3%) | 75.57 ± 0.12 (77.9%) |
| alias + AIDA train, not cross-fitted | 89.78 ± 0.21 (94.1%) | 89.81 ± 0.26 (97.4%) | 89.56 ± 0.06 (95.2%) |

- The rule kept G2 only if it beat G1 by 0.3 testa on the alias-only prior. G2 is 6.6 points
  below.
- The alias + train row cannot separate the options. Its train rows see their own gold in the
  prior, and all three are within seed noise.
- The rule also promised the share of mentions whose dense retrieval G2 skips. It was not
  recorded: the extraction log counts candidate pairs, not gate decisions, and G2 had already
  failed the accuracy rule, so latency could not change the choice.
- As a proxy, the candidate pairs G2 adds over G0 on testa are 24% of what G1 adds on the alias
  prior (15,485 / 21,857 / 41,682 pairs for G0 / G2 / G1) and 10% on alias + train (21,685 /
  23,954 / 43,386).
- In the toy project (`examples/toy_kg`, cross-fitted alias + corpus prior, `dense_k: 10`, dev
  98 linked mentions) all three options score 96.94 on both seeds. p50 latency is 1.4 ms for G0,
  1.6 ms for G1 and 2.8 ms for G2, which falls back to Python.
- With ReFinED's prior, removing the gate changes testa by +0.07 (#8: `noprune` 91.70,
  `gate_off` 91.77). The gate saves latency and adds no accuracy.

No testb was computed for this decision. The nearest number is config D with G1 on the
alias-only Wikidata5M copy: testb 83.01 ± 0.03 (#8, `experiments/prior_alias/results.md`). That
is evidence by analogy. It is not a measurement of the project default, which has `dense_k: 0`,
`prune: auto` and a cross-fitted corpus prior. Results:
`experiments/gate175_alias{,_train}/results.md`.

Reopen if: a project prior is calibrated (a large annotated corpus that outweighs the alias
term), dense retrieval dominates a project's latency, or a customer KG with an annotated corpus
gives a different ordering.

## 2026-12-15: `/disambiguate` and `/AGDISTIS` run on the batch route's Rust engine

Status: active for the engine choice; `/AGDISTIS` and the response field names superseded by 2026-12-21 "Annotation requests carry JSON offsets only; marks and `/AGDISTIS` are removed"

Decision (#181): the single-document routes link through the same engine snapshot as
`/disambiguate/batch` and NIF (`lince.serving.linking.Linker`), as a one-document
`annotate_batch`. They fall back to the Python `Disambiguator` under the batch route's conditions,
decided once by `project_batch_engine` (`LINCE_BATCH_ENGINE=python`, profile `quality`, no
in-memory index, any `rust_refusal`) or at the first request when the engine cannot be built
under `auto`; with `rust` that is a 500. An engine fault on one document is that request's 500,
as a Python fault is; there is no Python retry, as on the batch route. Response shapes and the
OpenAPI snapshots are unchanged; `kb_version` is the snapshot's version.

Evidence: `bench/worker_scale.py --engine rust|python --orders "1,4;4,1"` on commit `2b2ef23`,
config D card, Wikidata5M mapped, under the KB lock (free memory never below 40%). The AIDA testb
answers (231 documents, `disambiguatedURL` per mention) hash to `f6123c7162a5…` on both engines,
at every worker count and concurrency. docs/s, two rounds each:

| Engine | Workers | 1 client | 16 clients |
|---|---|---|---|
| Python | 1 | 67.5, 67.8 | 93.4, 87.3 |
| Python | 4 | 58.5, 53.4 | 178.1, 181.9 |
| Rust | 1 | 91.9, 157.3 | 419.9, 444.4 |
| Rust | 4 | 151.4, 140.4 | 468.7, 446.6 |

At 16 clients Rust is about 4.7x Python at one worker and 2.5x at four; p99 falls from 588-629 ms to
99-122 ms at one worker. One Rust worker nearly matches four (4 clients: 548-556 docs/s at one
worker, 327-426 at four), so the HTTP layer, not linking, bounds a worker. The first round's
91.9 docs/s at one client is a cold start (157.3 in the second). Files:
`bench/results/worker_scale_single_rust.json`, `bench/results/worker_scale_single_python.json`.
The toy-project test (`tests/test_single_rust.py`) checks equal answers and scores before and
after a delta.

Reopen if: the Rust engine and Python disagree on a single-route answer, a route needs a field
the engine does not return (candidates, trace), or a client needs the Python retry of a failing
document.

## 2026-12-15: Tests that load the real KB take the KB lock, never wait, and fail in the merge gate

Status: active

Decision (#178): the `real_kb_db` / `real_kb` fixtures in `tests/conftest.py` load the main
checkout's `data/kb/wd5m.duckdb`, and only while holding its `.tmp/kb.lock` (`tests/kb_lock.py`).
That is the lock the benches and agents take. Both paths come from `git rev-parse
--git-common-dir`, so a gate run from a worktree tests the same KB under the same lock.
`LINCE_DATA_ROOT` (the directory holding `data/`) and `LINCE_KB_LOCK` override them. Tests that
read `data/...` run with the data root as working directory (fixture `main_data`), so relative
paths inside ranker cards and `read_aida` resolve there too.

The fixtures never wait. A wrapper that holds the lock around `make check` (agents and ci-local
do) is an ancestor of the test process, and `flock` is not reentrant across processes, so
waiting would deadlock the gate on its own wrapper. The fixture instead tries a non-blocking
`flock`. When that fails, it asks `lsof` which processes have the file open and proceeds when one
of them is an ancestor. Any other holder, memory pressure above normal
(`kern.memorystatus_vm_pressure_level` is not 1), or a missing KB, corpus or artefact refuses the
test:

- by default the test skips, and a terminal-summary line says why;
- with `LINCE_REQUIRE_KB=1` it fails. The merge gate sets it, because a green gate with the
  parity tests skipped proves nothing about the "Python and Rust predict the same thing"
  invariant.

Accepted limits:

- An ancestor holder admits every KB loader under that wrapper. Two loaders started by one
  wrapper (two pytest runs, or a bench next to a test run) both pass, so a wrapper must run one
  KB job.
- Without `lsof` no holder can be identified: the fixture refuses with "another process (lsof
  names none)", even when the holder is the wrapper, so strict mode fails there.
- Off macOS there is no memory check.
- With no git, or outside a checkout, the paths cannot be found: the tests are refused with a
  message asking for `LINCE_KB_LOCK` and `LINCE_DATA_ROOT`, not a collection error.

Evidence: `tests/test_kb_lock.py`. It shows that a foreign holder is refused, that a wrapper
holder counts as ours, that the lock is exclusive, and that a missing KB skips by default and
fails under `LINCE_REQUIRE_KB=1` (end to end through pytest). Each was seen failing with its check
removed.

Reopen if: a CI runner with the KB replaces the local gate, a platform without `lsof` runs the KB
tests, or a wrapper must run several KB jobs at once.

## 2026-12-15: Without ReFinED's prior, config D loses 7 to 11 testb points

Status: active

Finding (#8), a measurement: only the KB's `pem` table changes, config D's ranker is retrained
on AIDA train, the variant is chosen on testa by the rule posted before the runs
(https://github.com/dnasc/lince/issues/8#issuecomment-7733736821), seeds 0 and 1. testb:
ReFinED's prior 90.11 ± 0.35; no prior 78.86 ± 0.05 (-11.26); the alias-only prior of
`lince prior` with dense retrieval for every mention 83.01 ± 0.03 (-7.10); the alias prior plus
AIDA train's links, not cross-fitted, 80.90 ± 0.03 (-9.21). Neither alias prior closes half of the
no-prior gap (the rule's threshold). OOD pooled: 75.86, 70.99, 75.46, 67.11. With config D's
`dense_gate` 0.9 the alias prior is worse than none (testa 70.88 against 78.31; recall 72.1%
against 83.9%), follow-up #175. The no-prior and alias-only numbers cannot hold AIDA test gold
through the prior, the open question of the entry below. Commands and recall per split:
`docs/spikes/2026-12-15-no-prior.md`, `experiments/prior_*/results.md`.

Reopen if: `lince experiment` can cross-fit a corpus prior, a prune model is refitted per prior,
or a customer KG with its own annotated corpus is available to measure on.

## 2026-12-15: MAG's acronym-first lookup and stem fallback stay off in `classic`

Status: active

Finding (#41): `Settings.acronym` and `Settings.stem_fallback` (MAG's candidate rules, the
"departure 1" stem retry and the acronym search of departure 6 in the 2026-12-09 entry) exist,
default off, and are refused by the Rust engine. Neither passes the rule fixed in PR #174 before
the runs (AIDA testa in-KB accuracy +0.3 pt or more, recall not down more than 0.1 pt, Reuters-128
not down more than 0.5 pt, KORE50 not down more than one mention), so `classic` keeps them off.

| Wikidata5M, `classic` HITS | testa acc / recall | KORE50 acc | Reuters-128 acc | testb acc / recall |
|---|---|---|---|---|
| baseline | 0.5823 / 0.5876 | 0.2908 | 0.6737 | 0.5898 / 0.5941 |
| `acronym` | 0.5823 / 0.5876 | 0.2908 | 0.6737 | 0.5898 / 0.5941 |
| `stem_fallback` | 0.5834 / 0.5887 | 0.2908 | 0.6737 | 0.5898 / 0.5941 |
| both | 0.5834 / 0.5887 | 0.2908 | 0.6737 | 0.5898 / 0.5941 |

- `acronym` changes nothing on Wikidata5M although testa has 301 acronym-shaped mentions ("US"
  113, "UN" 14): every alias there is an `rdfs:label`, and the exact pass already keeps only names
  whose trigram similarity to the mention is 1.0, which is case-sensitive, so it accepts the same
  all-caps names the acronym lookup does. It can differ only on a KB with a separate alias kind
  (DBpedia altLabels), not measured here.
- `stem_fallback` adds the gold for 5 testa mentions (+0.11 pt) and 6 fewer mentions without a
  candidate; on testb and the out-of-domain corpora it changes no answer (Reuters-128: 3 fewer
  mentions without a candidate). As in Java the stemmed hits must still match the unstemmed
  label, which leaves little to add.

Evidence: `uv run python bench/evaluate.py data/kb/wd5m.duckdb aida:testa --wikidata --memindex`
with `--acronym`, `--stem-fallback` or both (the numbers above came from one KB load running the
same `Settings`); commit of PR #174; `uv run pytest tests/test_mag_candidates.py`.

Reopen if: a KB with a separate alias kind (the DBpedia adapter) is used with `classic`, or the
stem retry is changed to accept hits by stem equality instead of similarity to the mention.

## 2026-12-15: Python files are limited to 500 lines, functions to 50 lines, complexity 10 and 5 arguments

Status: active (amends 2026-12-09 "File and function sizes are gated, with exceptions that only shrink")

#162 lowers the Python limits in `tests/test_layout.py` to the values the 2026-12-09 entry named
for later: 500 lines per `src/lince` file (was 600) and 50 per function (was 60). The
violators did not reach zero first; each one is listed at its size, and an entry may only shrink,
as before; no entry is above its size on `main` before this change. Two functions were split
instead (behaviour unchanged, their tests pass): `_add_serve_parser` 59 -> 29 lines and
`build_type_index` 52 -> 44, whose type-table read moved to `artefacts/types.py:instance_types`,
which takes `artefacts/build.py` from 505 to 497 lines, under the limit. The tables hold 4 files
(largest `index/memindex.py`, 600) and 24 functions (largest `Disambiguator.run`, 107).

The same test now ratchets McCabe complexity (limit 10) and arguments per function (limit 5,
`self` and `cls` not counted) in `src/lince`: 8 functions and 37 functions are listed at their
values (worst `Disambiguator.run` 19, `fit_catboost` 15 arguments). Ruff measures both (`C901`,
`PLR0913`, run by the test with `--isolated --ignore-noqa`), so the numbers match `ruff check`.
Ruff alone cannot hold these ceilings: a threshold is global, per-file ignores and `# noqa`
switch a rule off for a file or function rather than pinning it at its value, so an excepted
function could grow without limit. Outside `src`, ruff's `max-complexity = 22` stays the
ceiling. `PLR0915` (50 statements) keeps its `# noqa` exceptions.

Evidence: `uv run pytest tests/test_layout.py`. A 510-line `src/lince/_probe.py` fails
`test_python_files_within_limit` (`510 lines, limit 500`); a probe with a 52-line function, a
complexity-12 function and a 6-argument function fails `test_functions_within_limit` and
`test_complexity_and_arguments_within_limit`. All pass with the probes removed.

Reopen if: the tables empty (then lower the limits again), or ruff gains per-function ceilings
(then move the complexity and argument tables into `pyproject.toml`).

## 2026-12-15: Whether ReFinED's `pem` holds the AIDA CoNLL annotations is not shown

Status: active. Owner decision, 2026-12-15: keep publishing AIDA testa/testb numbers, each
with a note linking this entry (#169). Whether the file leaks is still not shown, but its effect
on config D is bounded: ReFinED's prior is worth about 0.2 to 0.7 points of testb and 0.6 to 0.9
of testa over an AIDA-free Wikipedia prior (2026-12-17, "ReFinED's prior is worth at most about
0.7 points of config D's testb over a Wikipedia one").

Finding (#159), inconclusive: it is not known whether the KB prior p(e|m) leaks AIDA testa/testb
gold through ReFinED's "AIDA means" source. No evidence was found either way, and one count-1
pair is unexplained. Without the source file a leak can be neither shown nor ruled out. The
published testa and testb numbers are kept, with this caveat.

Source. ReFinED (amazon-science/ReFinED, commit `7f57bd2`), `offline_data_generation/
generate_pem.py`, `build_pem_lookup` (lines 46-170), reads `aida_means.tsv.bz2`, downloaded
from `resources.mpi-inf.mpg.de/yago-naga/aida/download/` (`preprocess_all.py` lines 65-66 and
218-219). It adds 1 per (surface form, Wikipedia page) line, next to Wikidata labels and
aliases, Wikipedia hyperlinks, titles and redirects, then normalises per surface form. The AIDA
paper (Hoffart et al., EMNLP 2011, D11-1072, section 3) says the YAGO means relation "is
harvested from Wikipedia disambiguation pages, redirects, and links". Section 6.1 says the CoNLL
data was hand-annotated against YAGO2. The downloads page calls `aida_means.tsv` "an extension
of the YAGO2 means relation" without saying what the extension is. The file is dated
2011-08-08, after the annotation, so the source alone leaves the question open.

The file is not available, so it cannot be checked pair by pair:

- MPI answers 403 to a plain GET.
- ReFinED's S3 resources (`resources_constants.py`, bucket `refined.public`) do not list it, and
  listing the bucket is denied.
- The deep-ed mirror on Hugging Face (`niobures/deep-ed`) holds only `persons.txt` under
  `p_e_m_data`.

The cap. `data/kb/pem.parquet`, converted from ReFinED's published `pem.lmdb`, keeps at most 30
candidates per key (40,252 keys hold exactly 30). `generate_pem.py` writes every candidate, so
the cap was applied when the lmdb was built. An added AIDA-means pair (+1) can be cut on a key at
the cap. A first rule (https://github.com/dnasc/lince/issues/159#issuecomment-7732509911)
treated every annotated pair as an expected candidate and found 2.1-2.8% of AIDA pairs missing.
All of them sit on capped keys (train 389/389, testa 107/108, testb 123/123), so that rule does
not discriminate. It was replaced by rule v2
(https://github.com/dnasc/lince/issues/159#issuecomment-7733179140, posted 11:22:53Z).

Timing of rule v2 against the data. AIDA's near-zero misses on uncapped keys were known from the
review before rule v2 was written. M2 and M3 were first computed after it was posted: the run
that computed them ended at 11:23:23Z by the local clock. M3 was later widened from the 3 golds
whose key has a top candidate of count >= 10 to all 30 single-source test golds, at review
request.

Measurement, on uncapped keys (< 30 candidates), where an added pair cannot be cut:

- Command: `uv run --with unidecode python -I scripts/pem_leak_stats.py`, under the KB lock.
- Mentions: ASCII surface and a gold QID present in `pem`, keyed by ReFinED's
  `normalize_surface_form`.
- Counts: recovered from p as the smallest total that makes every p times total an integer
  within 1e-6, as rule v2 says. That is exact when the key's smallest true count is 1.
  Otherwise counts come out divided by a common factor, which can only add false count-1 golds,
  never hide one.

| corpus | mentions | gold not a candidate (95% CI) | gold held by one source (count 1, key with >= 2 candidates) |
|---|---|---|---|
| train | 7,685 | 0 (0.00-0.05%) | 96 (1.25%) |
| testa | 1,983 | 1 (0.01-0.29%) | 16 (0.81%) |
| testb | 1,819 | 0 (0.00-0.21%) | 14 (0.77%) |
| reuters128 | 282 | 9 (1.69-5.95%) | 7 (2.48%) |

The rule's checks, as applied:

- **Leak suggested** needs two things. testb's M1 interval lies entirely below Reuters-128's (0%
  against 3.19%). But testb's single-source share is below Reuters-128's (0.77% against 2.48%),
  not more than 5 points above it, so this verdict does not apply.
- **Leak shown** needs at least 5 CoNLL-only oddities in M3. There are none:
  - The 30 single-source test golds fall on 18 keys.
  - 16 of those keys are surnames or name parts (`hollioake`, `mehrtens`, `waqar`,
    `constantinescu`, ...). On each, every candidate has count 1, gold or not. The other
    candidates are namesakes unrelated to the news, such as Effie Germon, an actress
    (1845-1914), and Gottfried Kinkel (1815-1882). That is a systematic name-part source; an
    annotation would add only the gold. Wikipedia-plausible.
  - `Mobil` -> Mobil (twice): the title gives that pair. Wikipedia-plausible.
  - `RTRS` -> Q2280893 (Radio and Television of Bosnia and Herzegovina), count 1 of 27:
    unexplained. "RTRS" is not a Wikidata alias of Q2280893 (they are BHRT, PBSBiH and others),
    and it is not among the en.wikipedia redirects to its article. The redirect "RTRS" goes to
    Radio Televizija Republike Srpske (Q366591, count 24). An odd annotation, but an abbreviation,
    not a typo or a tokenisation artefact, so the rule does not count it as an oddity.
- **Verdict:** not shown, inconclusive.

What the numbers allow:

- On uncapped keys, AIDA's gold is always a candidate, while Reuters-128's is missing in 3.19%
  (disjoint intervals). The mention's key is in `pem` for 99.96% of testb mentions against
  84.8% of Reuters-128's. Both gaps fit a leak, and also AIDA's older, more popular entities and
  surface forms. Reuters-128 has different annotators and DBpedia-era entities, so the
  comparison is confounded.
- A pair added only by AIDA means would carry count 1. On uncapped keys with two or more
  candidates, at most 0.77-0.81% of the test mentions (14 and 16) have such a gold.
- M2 does not see the rest:
  - Single-candidate keys, about 15% of mentions (train 15.60%, testa 15.59%, testb 14.84%).
    There p = 1 hides the count, and a CoNLL-only surface form would most likely sit there.
  - Pairs that AIDA means added on top of an existing source (count >= 2).
  - Capped keys.

Reopen if:

- a copy of `aida_means.tsv` becomes available; then count the CoNLL test pairs present in it
  against train and a Wikipedia-anchor baseline, and look for CoNLL-only forms;
- the `pem` is rebuilt from another source;
- an AIDA gold is found whose only `pem` support is a form no Wikipedia or Wikidata source holds.

## 2026-12-15: DBpedia's derived altLabels are a KB config flag, applied at ingest and in deltas

Status: active

Decision (#150): `Config.alt_labels_from_redirects` (set by `lince ingest --dbpedia`, the
`DBPEDIA` config in `src/lince/kb/adapters.py`, or `kb.alt_labels_from_redirects` in a project
config) makes the KB store the `rdfs:label` of each redirect and disambiguation page as a
`skos:altLabel` of its target. It is stored with the KB, so deltas keep it: a new link is paired
with the page's stored label and a new label with stored links, and a removal drops a derived
label once no remaining link and label support it (`tests/test_dbpedia_adapter.py`). It runs on
the canonical predicates, after the predicate mapping. Default off; other KBs are unchanged.

Evidence: on the full 2016-10 dump the adapter yields the spike's KB (21,957,199 labels, of which
9,111,952 `altLabel`s) and KORE50 HITS 0.2639 over 144 mentions, as the spike's driver did; with
`--nt-parser rust --threads 10 --memory-limit 5GB` the ingest takes 200 s at 4,056 MB peak RSS
(`bench/results/dbpedia_adapter_ingest.json`, `kore50_dbpedia_adapter_hits_k0.json`).

Limit: a `skos:altLabel` triple of the source equal to a derived label is the same row, so
removing the last redirect that derives it removes that triple's label too. In reverse, removing
that explicit `skos:altLabel` deletes the shared row although a redirect still supports it. The
DBpedia dumps carry no `skos:altLabel`. Behaviour pinned by tests: a link removed is matched with
its own kind (redirect or disambiguation), re-applying an added delta changes nothing, a
self-redirect makes the page's label its own `altLabel`, and redirect chains are not followed
(one hop; the dumps already resolve redirects to the final page).

Reopen if: a KB mixes explicit `skos:altLabel`s with redirect-derived ones and a removal loses an
explicit one (then labels need provenance), or the candidate search reads redirect page labels
directly (see 2026-12-14, "The DBpedia profile needs derived altLabels and transitive types").

## 2026-12-15: The two licence exceptions stand with the stub macro in the default build

Status: active (amends "cargo-deny allows CC0-1.0 and Unicode-DFS-2016 only for the two crates
that use them", 2026-12-15)

#163 made `pyo3-stub-gen-derive` a plain dependency so `dense_topk`'s stub is generated
(`remove_gen_stub` strips its attributes when `stubs` is off). Its build dependency
`rustpython-parser` now brings `tiny-keccak` and `unicode_names2` into the default build:
`cargo tree -e normal,build -i tiny-keccak` (and `-i unicode_names2`) shows
`rustpython-parser` -> `pyo3-stub-gen-derive (proc-macro)` -> `lince_core`, with no `stubs`
feature. That met the earlier entry's reopen condition. The conclusion holds: a proc macro runs
in the compiler, so neither crate is linked into the extension, and the `pyo3-stub-gen` runtime
crate stays behind `stubs`. The cost is build time: every build, the wheel's included, now
compiles `rustpython-parser`.

Reopen if: either crate appears under `[dependencies]` of a crate linked into the extension (a
path in `cargo tree -e normal -i <crate>` that is not through a proc macro), a release changes
its licence, or the `rustpython-parser` build time matters enough to put the stub override back
behind `stubs`.

## 2026-12-15: cargo-deny allows CC0-1.0 and Unicode-DFS-2016 only for the two crates that use them

Status: amended 2026-12-15 ("The two licence exceptions stand with the stub macro in the
default build")

#161. `make audit` (cargo-deny 0.22.3) rejected two licences: `tiny-keccak` 2.0.2 is `CC0-1.0`
and `unicode_names2` 1.3.0 is `(MIT OR Apache-2.0) AND Unicode-DFS-2016` (the `license` fields of
their `Cargo.toml` in the cargo registry). Both reach the tree only through
`pyo3-stub-gen-derive` -> `rustpython-parser`, a proc macro of the optional `stubs` feature that
`all-features = true` in `rust/lince_core/deny.toml` pulls into the audit; `cargo tree
--all-features -i <crate>` shows no other path. A proc macro runs in the compiler, so neither
crate is linked into the extension, and the wheel is built without `stubs`
(`rust/lince_core/pyproject.toml`: `features = ["pyo3/extension-module"]`). Both licences are
permissive and compatible with AGPL-3.0-only (CC0 is a public-domain dedication; Unicode-DFS-2016
is OSI approved and allows use, copying and redistribution with the notice).

So `deny.toml` gets one `[[licenses.exceptions]]` per crate rather than a wider `allow` list, and
the audit keeps `all-features = true` so the `stubs` tree is still checked for advisories, bans
and sources. Before: `advisories ok, bans ok, licenses FAILED, sources ok`; after: `advisories
ok, bans ok, licenses ok, sources ok`, `make audit` exits 0.

Reopen if: either crate becomes a dependency of the shipped extension (a non-`stubs` path in
`cargo tree -i`), a release changes its licence, or another crate needs one of these licences.

## 2026-12-14: Wikipedia anchor mentions are not added to the ranker's training data

Status: active

Finding (#4), for anchors as extracted here (one mention per document, no NER tag, and a prior
that is probably in-sample): appending BLINK Wikipedia anchors to AIDA train lowers config D's
testa accuracy, so the rule fixed beforehand (adopt only at +0.30 testa) keeps the base.
`lince experiment experiments/anchor_training.yaml`, seeds 0 and 1: base testa 92.07, testb
90.11; 18k anchors testa 91.51 (-0.55), testb 89.75 (-0.36); 180k anchors testa 91.55 (-0.51),
testb 89.79 (-0.33). KORE50 rose (+2.48, +4.26 on 141 mentions), a report split that did not
take part in the choice.

The KB's `pem` holds probabilities p(e|m) from ReFinED's `pem.lmdb` (no raw counts,
`scripts/build_pem.py`); ReFinED's `generate_pem.py` builds them from Wikipedia hyperlink counts
plus Wikidata labels and aliases, titles, redirects and AIDA means. So each anchor's own link is
probably counted in its prior. The gold is the top-prior candidate for 90.2-90.7% of the anchor
mentions against 75.1% of AIDA train's (`scripts/anchor_prior_stats.py` over the cached feature
tables); the gap may come from the domain (Wikipedia links favour the dominant sense, and the
capitalised-only filter keeps head entities) and/or from the in-sample prior, not separated here.
Details and per-seed numbers: `docs/spikes/2026-12-14-anchor-training.md`. The experiment key
`extra_train` stays.

Reopen if: an anchor corpus with whole documents (every link of a page or paragraph, so the
collective features see context) is available; the anchors' prior can be made out-of-sample
(a `pem` without the anchors used for training, or the anchor rows' own link subtracted); a
learned collective model needs pretraining data (#156); or a selection split other than testa
(an out-of-domain one) is adopted.

## 2026-12-14: `POST /disambiguate/nif` follows GERBIL: UTF-16 offsets, a URI for every phrase

Status: active

#72. GERBIL's NIF annotator client (`NIFBasedAnnotatorWebservice`, dice-group/gerbil) posts one
document as Turtle with `Content-Type: application/x-turtle;charset=UTF-8` and parses the answer
as Turtle; its wiki ("How to create a NIF based web service", "D2KB", "Document Markings in
gerbil.nif.transfer") sets the rest of the contract:

- Offsets are Java `String` positions, UTF-16 code units, not the code points the JSON routes and
  `read_nif` use. The route converts them, rejects an offset inside a surrogate pair with `400`,
  and never rewrites the input literals, so the answer carries the offsets GERBIL sent. The two
  counts differ only for characters outside the Basic Multilingual Plane (emoji, some CJK).
- The answer is the request graph with one `itsrdf:taIdentRef` per phrase, replacing any sent.
  The D2KB page warns that a phrase without a URI "might be counted as an error" and asks for a URI
  outside the KB namespace; a mention lince leaves unlinked gets
  `http://aksw.org/notInWiki/<anchor>`, the namespace GERBIL corpora use for NIL gold
  (`scripts/prepare_ood_corpora.py` reads it as NIL).
- A separate route, not content negotiation on `/disambiguate`, keeps that route's JSON schema and
  OpenAPI contract unchanged.

The route has its own byte cap, `LINCE_NIF_MAX_BYTES` (default 2 MiB), checked while the body is
read and before rdflib sees it; then the caps of the other annotation routes apply: contexts
(`LINCE_BATCH_MAX_DOCS`), characters (`LINCE_BATCH_MAX_CHARS`) and phrases per context
(`LINCE_MAX_MENTIONS`), after the graph is parsed. Parsing is what the post-parse caps cannot
avoid: with only the 16 MiB body cap, a 14.2 MB request with 60,000 phrases (scratch script, two
runs) took 3.53 s and grew the peak RSS by 414 MiB before its `413`, against 0.1 s and 148 MiB for a
16.6 MB JSON request ("Annotation limits are checked before the costly parsing"). At the 2 MiB cap the worst request the script builds, 2.09 MB
with 9,401 phrases in one context, took 0.56 to 0.58 s and +55 MiB (three runs). The same writer
puts a 5,000-character document with 160 phrases (the mention cap) in 38.6 KB. rdflib's Turtle parser fetches nothing
and has no entity expansion; nesting past the recursion limit is a `400`.

Other choices, held by `tests/test_nif_api.py`:

- Relative IRIs are refused with `400`, not resolved against a made-up base, so every IRI in the
  answer is one the client sent. A phrase without `nif:beginIndex` or `nif:endIndex`, or with an
  overlapping or empty span, fails the whole request with `400`: GERBIL would otherwise count the
  missing answer as an error without saying why.
- Answers carry `; charset=utf-8` for both content types: Starlette adds a charset to `text/*`
  only, and a Java client may read `application/x-turtle` without one as ISO-8859-1.

Reopen if: a GERBIL corpus document needs more than 2 MiB, the route serves untrusted clients at a
rate where 0.6 s of parsing per request matters, or GERBIL changes its offset unit.

## 2026-12-14: A delta goes through the same predicate mapping as ingest

Status: active

Finding (#147): the project's `predicates` and `language` were applied only at ingest
(`project/sources.py`), so a delta stored its triples as written. On the toy KB,
`<Clube> rdfs:subClassOf <Pessoa>` reported `added_triples: 1` and left `types` unchanged, and
removing `<Clube> rdfs:subClassOf <Organizacao>` changed nothing. Every other mapping was skipped
too: renamed label, alias, type, redirect and disambiguation predicates, `exclude` (an excluded
predicate in the relation namespace became a graph edge), the language filter (an `@en` label
reached `labels` in the `pt` toy project) and the drop of non-text literals. Wikidata KBs had the
same gap: a delta `P31`/`P279` triple became a graph edge, not a type fact.

Now the mapping lives in `kb/mapping.py` and the KB `Config` carries it (`predicates`); ingest and
`apply_delta` build their SQL from the same function. A project KB gets it from the project config,
`WIKIDATA` maps `P31`/`P279` to `rdf:type`. Ingest stores the config in the KB (table `kb_meta`),
and a KB opened with the default `Config()` reads it back, so `lince delta --kb <project kb>`, the
`--kb` server and experiments apply the project's namespaces and mapping too; a KB ingested before
this change has no row and keeps its delta triples as written. Persisting was chosen over refusing
such deltas: it is one row written where the config is known, and every caller gets it.

Added triples are renamed and filtered; description literals stay in the delta (in the configured
language) because the version log keeps them for the dense refresh. Removed triples are renamed,
and text literals in another language are dropped: labels match on (entity, kind, label) without a
language, so removing `"Madrid"@en` would otherwise delete the stored `"Madrid"@pt`. Other
filters are not applied to removals, so a removal can still delete any row that matches. Because the
KB keeps no source predicate, removing a subclass triple deletes the type row even when the source
also states the same pair with `rdf:type`, as it would with two label predicates mapping to one
label row.

Evidence: `tests/test_incremental_refresh.py::test_a_subclass_delta_is_stored_as_a_type_fact_like_ingest`
adds the subclass triple (the fine-type refresh republishes the 40 clubs with `Pessoa`) and removes
the `Organizacao` one (the 40 clubs lose it); `test_a_delta_keeps_only_labels_in_the_project_language`
and `tests/test_kb_delta.py::test_delta_applies_the_ingest_predicate_mapping` cover the other
mappings and `WIKIDATA`; `test_removing_a_label_in_another_language_keeps_the_stored_one` and
`test_a_bare_kb_path_gets_the_mapping_the_kb_was_built_with` cover removals and `lince delta --kb`; `tests/test_rust_engine.py::test_rust_matches_python_after_a_subclass_delta`
checks that both engines score the same after the refresh. All failed before the fix. No stored KB
needs migrating: `data/kb/wd5m.duckdb` is at version 0 with no delta log.

Reopen if: the KB starts keeping source predicates (then a removal could spare a pair another
triple still states), or a source needs a mapping that ingest applies outside `kb/mapping.py`.

## 2026-12-14: Annotation limits are checked before the costly parsing, on every route

Status: active; the mentions of `/AGDISTIS` and of marks superseded by 2026-12-21 "Annotation requests carry JSON offsets only; marks and `/AGDISTIS` are removed"

Refines the limits of 2026-12-10 (batch) and 2026-12-11 (bodies and mentions), #133.
A `mentions` array longer than `LINCE_MAX_MENTIONS` is counted in a wrap validator of the request
model and its items are never validated; the cap reaches the model through a context variable
that `serving.limits.AnnotationBodyLimit` sets for the annotation routes. On the synthetic test KB,
one `/disambiguate` request of 16.56 MB with 690,000 mention objects (scratch script, three runs
each) took 0.84 to 0.91 s and grew the peak RSS by 531 MiB before its `413` on main, and 0.10 to
0.12 s and 148 MiB with the check (the rest is FastAPI's JSON decode). Items past the cap may be
malformed and still answer `413`, not `422`. `LINCE_BATCH_MAX_CHARS` now bounds the text of a
single `/disambiguate` or `/AGDISTIS` request too, which had no character cap. Offsets mode takes
the text literally: `<entity>` in an HTML or XML source is text, not a `400`. The settings class is
`core.env.AnnotationEnv` (was `BatchEnv`); the variable names did not change.

Reopen if: FastAPI's JSON decode itself becomes the bottleneck under the body cap, or a client
needs malformed items past the cap reported as `422`.

## 2026-12-14: The DBpedia profile needs derived altLabels and transitive types

Status: active

Finding (#25): a KB built from the DBpedia 2016-10 English dump files as published does not
reproduce the `classic` DBpedia profile. Two inputs must be added at ingest: the `rdfs:label` of
each redirect and disambiguation page as a `skos:altLabel` of its target (the fuzzy candidate
search reads only `altLabel`s when not on Wikidata), and `instance_types_transitive_en`, because
`instance_types_en` holds only the most specific class and the type whitelist names
superclasses (`dbo:Organisation`, `dbo:Person`, `dbo:Place`). KORE50 HITS over all 144 mentions:
0.264 with both, 0.090 with the `altLabel`s but no transitive types, 0.014 with neither
(`bench/results/kore50_dbpedia_full_{hits,notrans_hits,noalt_notrans_hits}_k0.json`; recipe and
commands in `docs/spikes/2026-12-14-dbpedia-full-dump.md`). The removed SPARQL subset script
derived both implicitly. Shipping the recipe as an adapter is #150.

Reopen if: the candidate search starts reading `rdfs:label`s of redirect or disambiguation pages
directly, the whitelist check walks the ontology hierarchy, or a later DBpedia release ships
surface forms and transitive types in the files the profile already loads.

## 2026-12-14: A fine-type refresh publishes only touched rows, unless a touched entity is a class

Status: active

Finding (#138): before this fix, `_refresh_fine_types` compared every typed entity with the rows
returned by `fine_type_rows`. That function returns only the touched instances unless one of them is
a class, so every untouched row was published as empty. Now `fine_type_rows` also says whether its
rows are complete, and the refresh only compares the stored typed rows when they are.
`tests/test_incremental_refresh.py::test_refreshing_one_instance_keeps_the_other_fine_type_rows`
adds an alias to one instance in the toy KB. Before the fix the refresh published 275 rows and the
other typed rows were emptied; after it, 0 rows. In the same file, removing Santos's only type
publishes exactly its row, empty (265 rows before the fix), and so does deleting Palmeiras. Adding a
parent to the class `Clube` recomputes every row (`fine_type_rows` reports them complete) and
publishes exactly the 40 clubs, each with the new parent added. On an APFS clone of Wikidata5M with
an alias added to Q42, the old code published 3,800,640 rows (the #127 measurement); with the fix it
publishes 1, and 3,800,639 of the 3,800,640 typed rows are byte-identical.

The one published row is Q42 itself, emptied: the script-built index (`scripts/build_types.py`) uses
bare Q-ids and LMDB P279 ancestors, while the refresh looks up full URIs and has only the `types`
table. That is #144, and fine types stay out of `bench/refresh_worker_memory.py` until it is fixed.

Amended (#144): an index built by `scripts/build_types.py` (its `card.json` `source` names a P279
file) is not refreshed. The incremental and the full refresh (`lince refresh --full`) publish no
fine-type row and report `{"rows": 0, "stale": N, "status": "kept: ..."}`, where `N` counts the
entities touched since the KB version the index was built for (an upper bound: an alias-only edit
counts too). `lince build` skips it as well, even with `--force`, instead of replacing it with
`build_type_index`'s URI vocabulary when the KB fingerprint has moved. Supporting it was rejected:
the ancestors come from ReFinED's `subclasses.lmdb`, an untracked download under `.tmp/refined-data`
that the `lmdb` package (not a project dependency) reads, and storing the closure next to the index
would mean rebuilding `data/kb/types`. The script also types every entity with a P31 fact, not only
instances, so a second row rule would live in `fine_type_rows`. The cost: an entity whose classes a
delta changes, or a new entity, keeps its old (or empty) row until the script is rerun. On an APFS
clone of Wikidata5M with an alias added to Q42, the refresh publishes 0 rows, Q42 keeps its 14
classes, and `indptr.npy` and `indices.npy` are byte-identical (3,800,640 typed rows). Tests:
`tests/test_incremental_refresh.py::test_refresh_keeps_the_rows_of_a_script_built_fine_type_index`
(1 row published, the instance emptied, before the fix) and
`::test_full_refresh_keeps_a_script_built_fine_type_index` and
`::test_build_keeps_a_script_built_fine_type_index` (vocabulary replaced before the fix). Reopen if:
Wikidata5M deltas start changing P31 facts, or the closure is stored with the index.

No committed result or model is affected. `data/kb/types` was last written by the build on
2026-12-08, and `data/kb/wd5m.duckdb` is at version 0 with no delta log. The trained models and AIDA
numbers were produced from that build. The only refresh that ran on Wikidata5M with fine types was
the #127 scratch copy, and the #141 bench then left fine types out of the refresh.

Reopen if: a touched class makes the full recompute show up in delta latency on Wikidata5M (the
class branch reads every typed instance).

## 2026-12-14: An online refresh refuses what the offline refresh would rebuild in full

Status: active (amends 2026-12-09 "Derived features are refreshed for the touched entities, approximately, with a bounded staleness")

`Refresher` (the `apply_delta` hook behind `lince delta --refresh` and `POST /kb/delta?refresh=true`)
now applies the same rule as `plan_refresh` (`artefacts.refresh.full_reason`): entities touched since
the last full build past the threshold (5%), a pending delta without a touched log, or artefacts that
describe a newer version than the KB. In those cases it raises `RefreshRefusedError` instead of
refreshing. The delta commits, the HTTP job still ends `done` with `refresh.error` (ending in
`run lince refresh --full`) and `refresh.needs_full: true`, `lince delta --refresh` exits 3, the
watermark stays where it was, and the manifest records the reason (`lince info`: `derived.full_required`,
`full_recommended: true`) until the next refresh succeeds. It does not run the full rebuild itself: that work holds the write lock
and the KB file lock inside the request, and a catch-up over a 30% backlog re-encodes dense vectors,
FastRP, PageRank and fine types for all of it (issue #130). Before this, the online path skipped the
threshold, and both paths treated artefacts newer than the KB (`last > head`) as logged with nothing
touched, so they recorded an incremental refresh that changed no rows.

The stale fraction counts from `refresh.full_version`, which `lince build` now records when it rebuilds
every KB-derived artefact (and on a project's first build); manifests without it count from the build
version instead of 0. Otherwise a project built after deltas would count the deltas before its build,
and a one-entity delta could be refused. Once the fraction passes the threshold, every later online
refresh is refused until a full rebuild: the fraction only grows between full builds.

Evidence: `uv run pytest tests/test_incremental_refresh.py tests/test_cli.py -k "threshold or restored
or stale_count or exits_3"`. On the code before this change, the online test fails with `KeyError: 'error'`
(the catch-up ran), the restored-KB test with `'incremental' == 'full'`, and the built-after-deltas test
with the one-entity refresh refused. On the first version of this change (`9d000ca`), the online test
fails with `KeyError: 'needs_full'` and the CLI test with `DID NOT RAISE SystemExit`. All pass now.

Known limit: a restored KB is detected only while the artefacts' version is above the KB's. After enough
new deltas bring the KB back to that version number, the restore goes unnoticed: version numbers do
not identify content. Run `lince refresh DIR --full` after restoring a KB.

Reopen if: online callers need the rebuild to happen without an operator (run it as a background
job with its own lock), the 5% threshold changes (see the 2026-12-09 entry), or restored KBs become
routine (compare a KB content fingerprint, not the version).

## 2026-12-14: A project's team flags are refreshed by each delta; script-built flags are not

Status: active (supersedes 2026-12-09 "Team flags are not refreshed by a delta; ids past the file read as no flag")

#109 (closes #59) met that entry's reopen condition: team flags became a project artefact.
`artefacts.team: true` makes `lince build` write `team/flags.npy` and record its path and rule
(`TEAM_PATTERN`) in the manifest (`ProjectBuilder._team`). After a delta, `refresh_rows`
recomputes the flag of every touched entity from the merged descriptions
(`artefacts/refresh.py::_refresh_team`), replaces the file atomically and names it in the
delta's patch record; a full refresh rebuilds it (`project/refresh.py::rebuild_derived`). Both
engines refuse a card whose flag rule differs from the project's.
`tests/test_team_refresh.py::test_team_flags_build_refresh_and_move` adds a football club by a
delta, checks that the refreshed file equals a fresh `build_team_flags` over the same KB, that
Python and Rust return the same entity and score, and that removing the description clears the
flag. Not covered: Python re-reads the file when it is replaced rather than when a worker adopts
the version, and a full refresh with no descriptions left skips the rebuild (#131).

Amended by #131: a process adopts refreshed flags with the KB version, never by noticing the file.
The delta record carries the touched rows (`patch["team"] = {dir: {"ids", "flags"}}`, as for
PageRank); `apply_patch` folds them into a new array and bumps `generation`, so the Python path and
the next Rust snapshot switch on the same record. `team_flags` reads the file only on first use
(no `stat` per document). A record in the old list form drops the cached flags. A full refresh
rebuilds the flags even with no descriptions file left (all zero). Test:
`test_followers_adopt_team_flags_with_the_kb_version` runs two follower processes at v1, a writer
publishes v2 (a description that makes an entity a team): the follower that replays scores it with
flag 1 in both engines (1.5895 = 1.5895), the one still at v1 keeps flag 0 in both (-1.5878 =
-1.5878); before the fix it read flag 1 in Python (1.5895) while Rust held 0 (-1.5878). Still
not covered, as for the other artefacts: a worker that loads the flags for the first time while
behind the head reads the newest file; and an offline `lince refresh`, incremental or full,
publishes no record, so running workers keep their flags until they restart (the old per-document
`stat` did pick those up). Reopen if offline refreshes must reach running workers: publish a record
from the offline path.

Flags built outside a project by `scripts/build_team_flags.py` (the Wikidata5M `data/kb/team`)
are still not refreshed by a delta. Python keeps reading ids past the end of that file as no
flag (`ColumnResources.team_at`), as Rust does.

Reopen if: the team group ships in a served profile that uses script-built flags, or a project
refresh leaves a touched entity's flag different from a fresh build.

## 2026-12-14: Agent merges pass the Dev Kit merge guard, pinned with the planner to one commit

Status: active for the merge rule; superseded on how the guard is installed by 2026-12-21 "The Dev
Kit integration is optional and lives outside the repo" (amends 2026-12-09 "main is guarded
locally; PRs merge only after ci-local passes")

Both clients load `github-flow@lince-dev-kit` from Dev Kit commit `dc19eab` (#126). Its
PreToolUse hook (`plugins/github-flow/runtime/guard_policy.py`) refuses `gh pr merge` unless the
PR is open, mergeable, not behind `main`, has a milestone, `Closes #N`, a `**State**` comment, no
unresolved review threads and a favorable review of the exact head. The command must use
`--squash --match-head-commit <head> --body-file <file>`, and the file must contain
``Gate: `ci_local.py run <N>` passed on <head>.`` while Actions is unavailable, with a `ci-local`
success status on the head; when Actions runs it wants ``Gate: `gh pr checks <N>` passed on
<head>.`` instead. The rule had lived only in agent memory before
this; the hook makes it hold for any agent session. The planner fetch moved to the same commit
(its `plan_backlog.py` is byte-identical at `c0e8176` and `dc19eab`), so the plugin and the planner fetch pin
the same Dev Kit commit. `core@dev-kit` stays unpinned: it carries no merge rule.

Evidence: the requirements above are read from `check_review`, `check_gate` and `check_squash`
in `guard_policy.py` at `dc19eab`. The 26 upstream merge cases and 4 smoke cases (a merge with a
successful `ci-local` status but no independent review was denied) are reported in #126's State
comment of 2026-12-14; they ran in Dev Kit with a fake `gh` and are not reproducible from this
repo. The first merge through the hook is PR #135 itself.

Limits, accepted: the hook sees only commands an agent runs through its shell tool, so a terminal,
the web UI or a client without the plugin bypasses it. Every account here is the owner's one `gh`
login, so `Independent review: yes` is self-attested: the reviewer is a separate agent run, not a
separate person or credential.

Reopen if: a merge lands without the gate line or review, the repo gains a second reviewer login
or a server-side guard (Actions, rulesets), or Dev Kit changes the merge contract.

## 2026-12-14: A standalone ranker card is served only on its own KB, with its settings and paths as written

Status: active

The post-merge review of #98 (issue #129) found four problems with `serve --model-card`. It ignored
the card's `kb.fingerprint`. It dropped settings unknown to `Settings`. It resolved artefact paths
against the working directory. On a read-only mount it re-exported the CatBoost JSON on every engine
rebuild. The rules are now:

- **KB fingerprint.** A card without `kb.fingerprint` is refused. Deltas raise the KB version and
  change the counts, while a re-ingest restarts at version 0. So a KB version lower than the card's is
  refused, and so is the same version with any count different. A higher version is the training KB
  plus deltas: it is served with a warning. `--allow-kb-mismatch` (`LINCE_ALLOW_KB_MISMATCH=1` in
  Docker) serves the refused cases with a warning.
- **Settings.** Unknown settings are refused.
- **Paths.** Relative paths resolve against the nearest of the card's directory and its parents that
  holds every artefact the card uses. `--card-root` (`LINCE_CARD_ROOT`) names another directory for a
  card copied away from its artefacts. `lince serve` prints the chosen root to stderr once.
- **Export.** The JSON export is made once per process and model file version.

Evidence: `tests/test_serve_card.py` spawns `lince serve --model-card --workers 2` from a directory
where the card's relative paths do not resolve, with the model directory read-only. The workers are
wrapped by `tests/card_worker_app.py` to report their pid. The test requires two distinct workers to
answer, and their single and batch answers (Rust engine) to equal the in-process Python reference
on the toy project. On the code before #129 that test fails: the server does not start
(`data/kb/kge/vectors.npy` not found relative to the cwd). The real config D card loads through
`serving_settings` and `check_model_card` from an unrelated cwd.

The #98 PR body cited a native and Docker comparison against in-process config D on 231 AIDA testb
documents (5,614 mentions). Its output was never committed and it was not re-run here (it needs the
Wikidata5M KB), so that comparison is not evidence for this decision.

Limits of the version rule: the fingerprint is the version and row counts, not content. A KB
re-ingested and then given one delta has a higher version than a card trained at version 0, so it is
only warned about, not refused. A re-ingest with identical counts at the same version passes
unnoticed.

Reopen if deltas that only delete rows (version up, counts down) must be told apart from another KB,
or if a re-ingest that keeps the version or the counts must be refused (that needs a content hash
in the fingerprint).
Also reopen if the parent-directory search picks the wrong root, which happens when two trees both
hold every named artefact.

## 2026-12-14: GERBIL micro-F1 is reported next to in-KB accuracy; the OOD corpora's Wikidata mapping is regenerated, not tracked

Status: active

`bench/evaluate.py` and `bench/combo_eval.py acc` report GERBIL D2KB micro-F1 next to in-KB
accuracy, with its InKB and EE columns, so numbers compare with MAG and the DICE paper. GERBIL's
score for a mention lince leaves unlinked depends on what an adapter sends, so both variants are
reported. In the first, the span is sent with a NIL URI and matches a NIL gold. In the second,
`strict`, the span is omitted and counts only as a false negative. Both follow from GERBIL's
`AbstractMeaningMatchingsSearcher` and `MatchingsCounterImpl`, cited at commit `63b92e1`. The
definitions and the config D numbers are in `docs/spikes/2026-12-14-gerbil-micro-f1-ood.md`.
In-KB accuracy stays the selection metric of the accuracy protocol. Unlike
`data/corpus/gold_wikidata.tsv`, the title-to-QID mapping of MSNBC, AQUAINT, ACE2004 and RSS-500
(`data/corpus/ood/title_qids.tsv`, 1420 titles) is not tracked: `scripts/prepare_ood_corpora.py`
writes it once and reuses it, and the spike records its sha256 (`096cc261…86998`) so a number
can be tied to the mapping that produced it. The same change fixes `titles_to_qids`, which
credited only one of several requested titles redirecting to the same page (MSNBC unmapped
golds 87 -> 75, AQUAINT 6 -> 0); `gold_wikidata.tsv` was not regenerated.

Reopen if: an OOD number is used to choose a configuration (then the mapping must be tracked
like `gold_wikidata.tsv`), or a second machine needs the same OOD numbers.

## 2026-12-13: Token frequencies remain a snapshot for SQL lookup planning

Status: active

The index chooses a posting list by snapshot frequency and checks every query token on live rows.
Unknown snapshot tokens get a zero estimate and are probed too. This preserves conjunctive lookup
after a delta introduces a new term. Counts affect work, while the live posting intersection determines
the answer. In-memory lookup chooses from its live posting lists.

`uv run python bench/token_df_drift.py` compares a 2,400-alias fixture after 1, 5, 10 and 20 deltas to
a fresh rebuild at each checkpoint. Each delta adds 80 aliases and deletes 50. At 20 deltas 41 token
counts differ and the old shortcut would drop 40 of 61 queries. The fixed SQL plans return the same
results as all four rebuilds. At 20 deltas the median posting count is unchanged, and the deliberately
skewed query visits 1,600 extra postings (23.86× the fresh choice). This bound describes the fixture.
For arbitrary updates the extra work is the difference between the chosen and shortest live posting
lists, which can grow with the corpus.

Reopen if SQL fallback latency is material after sustained label churn. Use live posting estimates or
refresh touched token counts if measured lookup costs justify the write cost.

## 2026-12-10: Out-of-fold stage-1 scores come from a fold bundle that the guard accepts; the stage1 group stays off pending the owner

Status: active (extends 2026-12-10 "The stage1 ranker group stays in the code, off, ...")

#87 (`docs/spikes/2026-12-10-prune-s1-oof.md`):

- `scripts/train_prune_oof.py` refits the shipped prune model's recipe on 4 of 5 document folds of AIDA
  train, with a fixed 1280 trees and no early stopping on testa. It writes `data/kb/prune_potion_oof/`, whose
  `card.json` declares `oof_for: [train]` and `parent_sha256`.
- An experiment variant with `prune_oof:` takes each training document's rows (the `prune_k` cut and the
  stage1 columns) from the fold model that held it out. `check_stage1_training` accepts such a variant only
  if the bundle was fitted for the variant's prune model. The bundle card pins each fold model's sha256 and
  the train table's tag dropout.
- Result, `experiments/prune_s1_oof.yaml`: the rule chooses `prune_k=10 oof +stage1` on testa (92.38 ± 0.10
  against 91.97 ± 0.26). Its testb is 89.10 ± 0.27 against 90.02 ± 0.30, lower in every seed. The in-sample
  cost of #85 (-1.86 testb) is halved, not removed.
- Fold models and the shipped model score on the same scale (`experiments/prune_s1_oof/scales.json`), so
  scale drift between training and evaluation rows does not explain the remaining cost. Selection on testa is
  not clean for this group: testa chose the prune model's tree count and early-stops the ranker.
- The shipped default stays config D without the group until the owner decides.

Reopen if: the owner ships the group, or a stage1 variant wins on testa without losing testb.

## 2026-12-11: Bound annotation bodies and mentions before engine dispatch

Status: active (evidence qualified 2026-12-14, #132: the MiB peaks are not backed by committed output)

Per-document coherence and personalised PageRank allocate working memory that grows with
mentions and candidates. All annotation routes share a configurable cap of 160 mentions per
document and a 16 MiB limit on the raw request body. The common route code rejects excess
mentions before either the Python or Rust engine sees the document. A rejected document is
a 413 item in a batch. The byte cap applies while reading the stream, before decoding.

`bench/serving_limits.py` sends a synthetic document with 1,000 repeated marked names to the
toy project with KGE enabled and one batch thread. The peaks below are `unverified`: they are
quoted from the body of PR #96, and the script's output was not committed (#132). Fresh
processes on macOS arm64 peaked at 1,223 MiB (Python) and 654 MiB (Rust) when the cap was
raised to admit the document. With the default cap both answered 413 for that document and
peaked at 265 MiB (Python) and 267 MiB (Rust). The peaks include the toy project build, training
and a warm-up request. This measures the serving behavior on the toy profile; memory for
admitted documents still depends on candidate width and graph degree. The 160-mention cap
admits every AIDA testb document (maximum 140, also from PR #96);
`tests/test_batch_api.py::test_default_mention_cap_admits_the_longest_testb_document_size`
checks that the default admits a 140-mention document.

Reopen if: a representative workload needs more than 160 mentions per document, or documents
admitted by the cap exhaust the worker memory budget. Recheck coherence and PageRank allocation
before raising the default cap.

## 2026-12-10: `POST /disambiguate/batch` links a list of documents in one request, on the Rust engine when the profile allows it

Status: active; the request schema, marks and `/AGDISTIS` superseded by 2026-12-21 "Annotation requests carry JSON offsets only; marks and `/AGDISTIS` are removed"

Issue #70. Route and schema: `{"documents": [{"id"?, "text"}]}` in, `{"kb_version", "results"}`
out. Results are positional (the k-th result is the k-th document); `id` is echoed as given,
duplicates allowed, and defaults to the position. Each result is the `/disambiguate` answer plus
`id`, or `{"id", "error": {"status", "detail"}}` with the status the single route would have given
(400 for malformed marks, 500 for an engine exception in that document). The batch answers 200
whenever its body is valid, so one bad document never costs the others. `/disambiguate`, `/AGDISTIS`
and their OpenAPI schemas did not change: compared against `main` before the change, and pinned since
in `tests/test_snapshots.py::test_openapi_of_the_link_routes`, which pins the batch schema too.

Parallelism: with `--project` (one process or `--workers N`) the server uses a `RustEngine`
(`engines/annotate.py`, the one `lince annotate` uses), and a batch is one `annotate_batch` call
on the engine's rayon pool of `LINCE_BATCH_THREADS` threads. The engine is built on the first
batch, not at startup, and rebuilt after a delta by one caller while the others wait
(`VersionedEngine`, single-flight). A dense stage needs the local model2vec directory, as for
`lince annotate`: `serve --model-dir` (`LINCE_MODEL_DIR` for the workers). If `annotate_batch`
raises, the batch is retried one document at a time on the same engine, so only the documents that
fail get a 500 item. Startup runs the cheap checks only (extension installed, profile and settings
the engine runs, model directory, in-memory index): with `LINCE_BATCH_ENGINE=rust` a refusal is a
startup error; with `auto` it, or a failed first build, leaves the batch on Python. Otherwise
(`--kb`, profile `quality`, a setting the engine refuses, `LINCE_BATCH_ENGINE=python`) the
documents run on one thread pool
over the Python `Disambiguator`, shared by every batch so concurrent batches cannot multiply the
threads. With `--serialize` or `--no-index` they run one at a time: the read lock, and DuckDB
refuses concurrent calls on its one connection (a test hit `connection is busy`). Versions: the
Rust path takes one `VersionedEngine.snapshot()`, a consistent snapshot of graph, index and
artefact rows for the whole batch. The Python path calls `kb.refresh()` once and pins that graph
version for every document; the index and the artefact overlays follow live state, as a single
request does. The version is reported once and in every result.

Throughput, `bench/batch_throughput.py` (one process, uvicorn on localhost, httpx, batches of 64,
10 cores, best of 3 (toy) or 2 (testb)). There is no Wikidata5M project, so `lince serve --project`
cannot serve config D, and `--kb` has no flags for its groups: the testb app is built in the bench
process with `create_app` and a `RustEngine` over the card's settings, the same route code. Every batch mode returned the single requests' answers
(URIs and scores to 6 decimals):

| corpus | N sequential `/disambiguate` | batch, Python pool | batch, Rust | file |
|---|---|---|---|---|
| toy project, 220 docs, no KB | 694.5 docs/s | 1299.5 (1.9x) | 34858.2 (50x) | `bench/results/batch_toy.json` |
| toy, `--threads 1` | 628.4 | 1311.6 (2.1x) | 33836.4 (54x) | `bench/results/batch_toy_t1.json` |
| AIDA testb, 231 docs, wd5m KB, config D | 67.3 | 77.4 (1.15x) | 766.3 (11.4x) | `bench/results/batch_testb.json` |

The toy numbers moved by a factor of 2 between runs on the shared machine (single 302 to 694
docs/s); compare the ratios within a run. On the Python path a batch saves the HTTP round trips
(the same gain with one thread as with ten), but its threads do not help: the request path holds
the GIL, as in `docs/spikes/2026-12-08-http-concurrency.md`. The Rust path is where the gain is.

Limits (`core.env.BatchEnv`, read at startup, `413` when exceeded): `LINCE_BATCH_MAX_DOCS` (256)
and `LINCE_BATCH_MAX_CHARS` (1,000,000 characters, not bytes, over all texts). They are checked
after FastAPI has parsed the JSON body and before any `<entity>` markup is parsed, so they bound
the linking work, not the request size: a cap on body bytes belongs in a reverse proxy, and the
per-document bound of issue #80 (memory per long document) in this same class, where the single
route can read it too. A body that does not fit the schema answers FastAPI's `422`.
`LINCE_BATCH_THREADS` defaults to all cores; with `--workers N` the server sets it to the per-worker
cap (`--threads-per-worker`, default 1) unless the user set it.

Reopen if: the Rust engine's memory next to the Python disambiguator in a server is too much for
a deployment (`LINCE_BATCH_ENGINE=python` is the way out today), or clients need streaming
results for batches larger than the limits.

## 2026-12-10: A new optional feature group gets its own `GROUP_DIGESTS` fingerprint, not a `FEATURE_VERSION` bump

Status: active (amends 2026-12-09 "The feature cache keys on `FEATURE_VERSION`...")

A group that only adds columns, is off by default and changes no existing value (first case:
`stage1`, #85) is pinned on its own:

- its switch is a `SLICE_FIELDS` entry, so cache keys and extraction groups do not move. The dry
  run of `experiments/prune_width.yaml` still gives `4970f6ceac` and `a72b734cb1`, pinned in
  `tests/test_config.py`;
- the golden tables do not switch it on, so `FEATURE_DIGESTS` stays at version 1. A separate
  test pins a digest of the group's columns in `GROUP_DIGESTS[name]` (`features/cache.py`), and
  perturbation tests check that a changed computation moves it;
- each cache entry stores that digest as the group's fingerprint (`group_fps`). A changed group
  re-extracts only the entries that hold it;
- `test_stage1_group_only_adds_columns` checks the claim the rule rests on: the same rows and
  existing values with the group on as with it off.

A version bump instead would have moved every cache key and re-extracted every cached table for a
group that no cached table holds.

Cost: adding a group to an existing entry extracts the union into the same file, and the entry's
`group_fps` grows. A run's identity (`runner.run_ident`) includes the tables' ids (`_tab_id`:
key and `group_fps`), so runs cached on the old entry miss and are refitted. This is a refit with
the same result (prune_s1's control reproduced `bench/results/combo/eval.json` D@0/1/2 exactly from
the union tables), not a wrong result.

Reopen if: a group changes rows or existing values (then it is a `FEATURE_VERSION` bump), or a
stale group is traced to a change its digest did not catch.

## 2026-12-10: The stage1 ranker group stays in the code, off, and training refuses it without out-of-fold prune scores

Status: active

`stage1` (`Settings.stage1_score`: the prune model's score and its gap to the mention's best) cost
about 2 testb points at `prune_k` 10 and 30 (`docs/spikes/2026-12-10-prune-s1.md`). The prune model
(`data/kb/prune_potion.cbm`) was fitted on AIDA train, so its score may be in-sample on the ranker's
training rows. The data are consistent with that but do not isolate it (#87).

- The group stays: both engines compute it and it is covered by the parity tests.
- `ranking.prune.check_stage1_training` refuses to train with it (`lince experiment`, through
  `run_experiment`) unless the prune model's card has `oof_for`: a list of the split names (as
  `splits.train` gives them) on which its scores are out-of-fold.
- `run_experiment(allow_in_sample_stage1=True)` lifts the check. Only `bench/prune_s1.py run` sets
  it, to reproduce #85.
- Serving a model whose card lists the columns is not checked. No shipped model has them.

Reopen if: #87 gives out-of-fold scores that win on testa, or the group is removed.

## 2026-12-09: The feature cache keys on `FEATURE_VERSION`, pinned by a golden-output test, not on source text

Status: active

The feature-cache key (`features.cache.key_parts`) had a `source` part: a hash of 23 whole files
(`SOURCE_FILES`). Every refactor moved it (#51, #60, #65, #67), and since a run's identity
(`runner.run_ident`) includes the tables' keys, every cached table and run was thrown away and
the next experiment re-extracted Wikidata5M (hours, about 5 GB held). The list was also
incomplete: it left out `index/memindex.py` (candidate lookup), `artefacts/patches.py`
(`overlay_pagerank`, read by the `pr` columns) and the Rust kernel that `memindex` calls
(`lince_core.postings_and`), so real changes there were silent stale reads (#68).

The key now carries, in place of the source hash:

- `FEATURE_VERSION` and its digest from `FEATURE_DIGESTS` (`features/cache.py`), an append-only
  table of version to golden digest. `tests/test_feature_golden.py` fails when the output
  differs from the current digest; the fix is to append version N+1 with the new digest.
  Because the key holds the digest itself, overwriting the current entry instead of appending
  still moves every key; a test checks that versions run 1..N and no digest repeats.
- `kb.ingest.INGEST_VERSION`, bumped by hand when ingest stores something different for the
  same input. The KB fingerprint (`KnowledgeBase.fingerprint`) is row counts only, and the
  golden sees only the ingest paths the toy KG takes. A content hash of the KB would mean
  reading the 5 GB DuckDB file. Changing the fingerprint itself would make every stored copy
  of it stale (the graph card's `kb_fingerprint`, the `<db>.index` and `<db>.csr` caches, the
  project manifest's per-artefact `kb`), which forces rebuilds. So it is a version constant.

The golden test builds `examples/toy_kg` plus `golden.ttl`, written by the test: 40 `Ouro`
clubs with equal descriptions and in-degree (ties), 30 `Prata` clubs with distinct descriptions
and in-degrees, and 3 clubs sharing the label `Esporte Unido Clube`. It adds synthetic artefacts
(fine types with 0 to 3 classes per entity and a typer, a GNN index and tower, team flags, a
dense copy with 20% of descriptions removed, and a 10 KB stage-1 pruning model in
`tests/fixtures/prune_toy.cbm`, made by `scripts/make_prune_fixture.py`). Then it extracts the
toy train split plus three documents in four tables:

- `bfs`: BFS graph step with every group on, `dense_k=20` and `dense_pool=30`;
- `fast_pruned`: the fast graph step with pruning;
- `plain`: no heuristic expansion, partial names, prior or dense retrieval, `coref_k=1`, hub
  caps and tag dropout;
- `cheap`: the stage-1 table.

It also computes the second-pass columns. The pin is a digest of columns, values rounded to 6
decimals, labels, candidate ids and order, and counts.

Evidence (`uv run pytest tests/test_feature_golden.py`, 20 tests, about 20 s):

- every column of every leaf group in `features/registry.py` and every `SECOND_COLUMNS` column
  takes more than one value in the fixture (a test asserts it; it failed on `coref_added` until
  the `plain` table was added). Groups covered only this way, with no perturbation test of
  their own: prior, string columns other than the similarity, popularity, mention, hits, kge,
  coref columns, doc_context and the GNN coherence columns;
- monkeypatching one computation moves the digest for: string similarity (candidate
  generation), CSR coherence, fast coherence, `pr`, `mw`, `ppr`, `tc`, types, GNN, dense query
  vectors, team flags, the second-pass relation, pruning (`keep_best`), the dense popularity
  weight, the coreference borrowing slice, and sort order under ties (`argsort` with
  `quicksort` instead of `stable`, both in `index/candidates.py` and in the `mw` top-k of
  `features/columns.py`);
- by hand, each of these source edits fails the pin: `mention_tokens + 1`; `0.5 * dense_pop`
  and `np.log(deg + 2)` in `_add_dense`; `ranked[: coref_k + 1]` in `_add_coref`; `quicksort`
  in each of the three stable sorts (dense ranking, dense pool cap, `mw` top-k). Renaming
  `_team_columns` and adding a comment passes;
- the digest is the same with `LINCE_NO_RUST=1`, so the Python and Rust candidate lookups agree on
  the fixture.

Why not an AST-normalised hash of the extraction code (strip docstrings, comments, imports,
annotations; hash per function by qualified name): it keys on what the code says, not on what it
computes. It still moves on a renamed local variable, a reordered expression or an extracted
helper; it needs a hand-kept list of functions that misses callees the same way `SOURCE_FILES`
did, and it cannot see the Rust kernel or a dependency upgrade (numpy, scipy, catboost) that
changes output. A combination would add that machinery to catch only what the golden misses,
and the golden's gaps (below) are fixture gaps, which an AST hash of the same code would cover
only by chance.

Not covered by the fixture, so a change there needs a version appended by hand (or
`INGEST_VERSION` for ingest):

- corpus readers other than JSONL (`corpus/aida.py`, `corpus/nif.py`) and the NIF gold map;
- the `Config` the KB is opened with (`kb.adapters.WIKIDATA`, `wikidata: true`), redirects and
  disambiguation pages (the toy KG has none), the DBpedia type whitelist
  (`common_entities=False`: it filters every toy entity) and KB deltas (patches, overlays);
- real encoders: dense, types and GNN all use the offline `hash:256` encoder;
- scale-only branches whose output equals the general path (`mw_hub_cap`, `search_limit`):
  exercised but not distinguishable;
- the stable sorts in `graph/csr.py` (BFS frontier order): no perturbation test;
- the Rust engine (`rust/lince_core/src/engine/`): it serves predictions and never writes the
  feature cache; its parity with Python is `tests/test_rust_engine.py`. The only Rust code on the
  extraction path is `postings_and`, covered by behaviour when the extension is built from the
  current source (`make sync`).

These key parts predate this change and stay as they are. `graph_dir` and `tcoh_path` enter
the key as path strings through `Settings`: rebuilding `graph/` or the class index in place is
not seen, except that `GraphAux` checks its card against the KB fingerprint. Dense, FastRP and
the pruning model enter by card or file hash.

Changing the fixture (the toy KG, `golden.ttl`, the fixture settings or the pruning model)
changes the digest too. It needs a new version, and that invalidates real caches once.

A cache entry pickles the fields of `Table` as a dict, not the class, so moving `Table` to
another module keeps entries readable. A test unpickles an entry and checks no `lince` module is
named; it failed with the old pickling. An entry that is truncated, is not a pickle or has other
fields is logged as unreadable and re-extracted, not a crash (tested).

This change invalidates every existing table and run once: the key's `source` part is replaced
by `feature_version`, `feature_digest` and `kb_ingest`. `Settings`, model cards, the
default-`Settings` hash, `config_hash` and the run-identity pins in `tests/test_config.py` are
unchanged.

Found on the way: the toy project's `graph/card.json` records the KB fingerprint before the
`pem` table exists (`pem: 0` in the card, 482 in `kb.fingerprint()` right after `build`), so
`GraphAux.load` refuses it ("built for another KB") and `graph_extra` columns cannot be extracted
on a freshly built toy project; the fixture rewrites the card. Not fixed here.

Reopen if: a stale table is traced to a change the golden did not catch (then widen the fixture
first), or the golden fails without any feature change (platform or library noise beyond the 6
decimals it rounds to).

## 2026-12-09: Config files are pydantic models with unknown keys forbidden; `Settings` stays a dataclass

Status: active

The project config (`lince build config.yaml`) and the experiment config (`lince experiment`) are
frozen pydantic models with `extra="forbid"` (`src/lince/project/config.py`,
`src/lince/experiments/config.py`, base in `src/lince/core/configmodel.py`), validated when the
file is read (#63). Nested sections are nested models, closed choices are `Literal`s, and each
field default is the value the old `dict.get` / `DEFAULTS` gave. An error names the file and the
dotted key (`config.yaml: train.iteratons: unknown key`). Before, the project reader caught
unknown keys but not wrong types, and the experiment reader caught only top-level keys:
a typo inside `catboost:`, a variant or `profiles:` was ignored. `tests/test_config.py` validates
every config in `examples/` and `experiments/` and checks typos and wrong types.

Numbers keep the type they were written with: integer fields take only ints (`fastrp.dim: 64.0`
fails) and float fields take an int or a float and store it as given (`Int` and `Number` in
`core/configmodel.py`). So `learning_rate: 1` stays `1` in the project `config_hash`, in
`results.json` and in the experiment run identity (`runner.run_ident`), and cached runs keep
their names.

Opening a project is lenient where `build` is strict: `Project` reads the stored config with
`ProjectConfig.from_stored`, which drops keys this version does not know (with a warning) and
coerces numbers, so a project built before the models (for example with `profiles: {fast: {}}`)
still opens.

On disk: the resolved project config the manifest stores is `model_dump(mode="json")`. Its
`config_hash` for `examples/toy_kg` is the same as before (`581d041a…`, pinned in the test),
and the per-artefact `params` compared for freshness are equal, so an existing project is not
rebuilt. The experiment `config_hash` still hashes the raw YAML. `lince experiment --dry-run`
prints the same for both configs in `experiments/`, and so does the run identity; both are
pinned in `tests/test_config.py` against a fixture holding the settings of their model card.
`make -C examples/toy_kg all` gives the same accuracies (classic 0.759, fast 0.968) and the
same served URIs.

The feature cache is invalidated by this change. Its key hashes the contents of
`features.cache.SOURCE_FILES`, which include `ranking/disambiguate.py`, `core/settings.py` and
`index/dense.py`; `source_hash()` goes from `f88c1c2f…` to `13e59052…`. The next
`lince experiment` re-extracts its tables from the KB, and since a run's identity includes the
tables' ids, every run is retrained once. Only the `Settings` part of the key is unchanged.

Behaviour that changed:

- project: a typo or a wrong type at any level fails (before, only unknown keys did);
  `profiles.quality` set in part is filled with the defaults (the old reader replaced the whole
  section and the code fell back to the same values); `profiles` takes only `quality`;
- experiment: unknown keys fail at every level, including `catboost` (only its six keys),
  variants and `Settings` overrides (names and types); a key with no value (`catboost:`) means
  its default; `seeds` must be integers;
- environment: see below.

`LINCE_*` environment variables are read through `pydantic-settings` classes in
`src/lince/core/env.py`, one per use and only when used, never at import: `PREDICT_THREADS`,
`MMAP`, and the `serve --workers` hand-over (`KB`, `WIKIDATA`, `PROJECT`, `PROFILE`, `SETTINGS`,
`WRITABLE`). Booleans accept `1/true/yes/0/false/no` and an empty value means unset. An invalid
value fails only the command that reads it, with one line naming the variable
(`error: LINCE_MMAP: Input should be a valid boolean ..., got '2'`). `LINCE_NO_RUST` stays a raw
`os.environ` read: it is an import-time switch in `index/memindex.py`, used to force the Python
path in tests.

`Settings` stays a frozen dataclass. Its field names and defaults are the feature-cache key
(`features.cache.key_parts` uses `dataclasses.asdict`) and model cards bind them; 19 places in
`src` (30 more in tests, scripts and bench) use `dataclasses.replace`. A pydantic model would
turn ints given for float fields into floats and change the key; nothing would be gained. The
experiment config checks `Settings` overrides against the dataclass (field names, and types
through a pydantic `TypeAdapter`) but keeps the values as written. For the two experiment
configs, the `Settings` of every variant, its cache-key settings, columns and CatBoost
parameters are byte-identical to `origin/main` (computed with the real model card). The default
`Settings` are pinned by hash in `tests/test_config.py`. `core/settings.py` no longer imports
from `kb` or `corpus`: `fuzzy_kind` defaults to the literal `1`, and a test asserts it equals
`kb.schema.ALT`. `Result` and `Trace` moved to `ranking/disambiguate.py`, which built them
already.

Reopen if: a config needs keys that third parties add (then `extra="allow"` on that section
only), or `Settings` needs validation that a dataclass cannot express.

## 2026-12-09: Packages by domain, absolute imports, no shims at the old paths

Status: active

The 40 flat modules of `src/lince` live in 13 packages by domain: `core`, `corpus`, `kb`,
`graph`, `index`, `features`, `ranking`, `artefacts`, `engines`, `serving`, `project`,
`experiments`, `cli` (#62; the layout of `docs/reviews/2026-12-09-codebase-map/report.md`,
section 5, adapted to the modules split since). A module drops the prefix its package already
says (`kb/schema.py`, not `kb/kbschema.py`; `features/cache.py`, not `featcache.py`). Package
`__init__` files hold only a docstring: re-exporting from them would make every
`import lince.x.y` load the whole stack and bring back the import cycles.

Imports are absolute (`from lince.kb.store import KnowledgeBase`), enforced by ruff `TID252`
with `ban-relative-imports = "all"`; on `origin/main` before the move that rule reported 344
relative imports, all in `src`. An absolute import names the package it depends on, so the layer
rule planned in the map can be read (and later tested) from the import lines, and moving a module
cannot silently re-point a `from .x import`.

No re-export shims at the old paths (the map proposed one per old module for a release). Every
importer is in this repository (src, tests, scripts, bench, research, examples, docs) and was
updated in the same PR, so a shim would only keep two names for one module and let new code use
the old one. Nothing on disk names a module: the feature cache pickles `Table` by module path, but
its key hashes the contents of `features.cache.SOURCE_FILES`, which changed, so no entry written
before the move is ever read; model cards, manifests and the dense, FastRP, type and GNN
artefacts are JSON and `.npy`; none of the 104 `.pkl` and `.pt` files in the owner's checkout
(`data/`, `.tmp/`) contains a `lince.` module name. The Rust crate reads `core/corporationAffixes.txt` by
relative path (`include_str!`).

Reopen if: a third party imports `lince` (then deprecate old paths for a release instead of
breaking them), or an on-disk format starts pickling `lince` classes outside the feature cache
(then map the old path in an `Unpickler.find_class`, not a shim module).

## 2026-12-09: Team flags are not refreshed by a delta; ids past the file read as no flag

Status: superseded by 2026-12-14 "A project's team flags are refreshed by each delta; script-built flags are not"

`team_path/flags.npy` is the output of `scripts/build_team_flags.py` (a regex over the base
descriptions parquet), not a project artefact: `Project` and `refresh_rows` never know its path,
and the rule lives in a script, so the incremental refresh cannot rewrite it. After a delta that
adds entities, Python raised `IndexError: index 287 is out of bounds for axis 0 with size 286`
(`Columns._team_columns`) while the Rust engine read `flags.get(e).unwrap_or(0)`. Python now
reads ids past the end of the file as no flag (`ColumnResources.team_at`, also used by the
second-pass `team_agree`), the Rust behaviour, so both engines agree
(`test_team_flags_agree_for_entities_added_by_a_delta`). The cost: a new club, or an entity whose
description changed in a delta, keeps no flag (or its old one) until the script is rerun.

Reopen if: team flags become a project artefact (built by `lince build`, path in the manifest),
or the team group ships in a served profile: then refresh the rows in `refresh_rows` and patch
them like the other per-entity artefacts.

## 2026-12-09: Changed lines need 90% coverage; tests run in random order with a timeout

Status: active

The total `fail_under = 80` ratchet (entry "The dev-kit gate is adopted...") lets new code ride on
old coverage, and the refactors queued after it (splitting `disambiguate.py` and the other files
over 600 lines) move code without adding tests. `make diffcov`, in `make check` after `make test`,
runs `diff-cover` on the `coverage.xml` that `make test` writes and fails below 90% of the changed
lines in `src/lince`: new and moved code meets the template's 90% while the total ratchets up.
The diff is `origin/main...HEAD` plus staged and unstaged changes, so on `main` itself, or on a
branch without Python changes, it reports "No lines with coverage information" and passes. A stale
`origin/main` only widens the diff (stricter): `git fetch origin` first, or pass
`DIFF_BASE=<commit>`. Seen failing: a commit adding an untested function to `src/lince/text.py`
gave `Missing lines 217-219`, `Coverage: 25%`, `Failure. Coverage is below 90%` (the commit was
dropped).

pytest-randomly shuffles test order and reseeds `random` and numpy per test. Its first runs
failed `test_project.py::test_profiles_require_artefacts` with seeds 1, 12345, 987654 and 42: the
module-scoped `trained` fixture trained into the `project` fixture's directory. It now trains a
copy; seeds 1, 12345, 987654, 42 and 2024 pass. `tests/conftest.py` prints the seed in the
summary (`-q` hides randomly's header). Replay: `uv run pytest --randomly-seed=N` (`-p
no:randomly` restores file order).

pytest-timeout fails any test after 300 s (`--timeout=300` in `addopts`); the slowest test
without the KB takes 2.2 s and the suite about 20 s. The KB-dependent parity tests in
`tests/test_rust_engine.py` skip without `data/kb` and were not timed under the limit.

Reopen if: a KB-dependent test hits the timeout (mark it `@pytest.mark.timeout(N)` with the
measured time), or diff coverage blocks a pure move of code that was already untested.

## 2026-12-09: main is guarded locally; PRs merge only after ci-local passes

Status: active

GitHub Actions is unavailable (billing) and rulesets or branch protection on a private repo
return 403 without GitHub Pro (tried on 2026-12-09). The guard is therefore local: the
`pre-push` hook refuses `main`, the `commit-msg` hook runs `scripts/process_policy.py`, and a PR
is squash-merged only after `ci-local` runs `make check` on the PR head and passes, as a separate
step (PR #22 was merged after a failed run because the merge was chained after a pipe).
`hooks-installed` accepts the main checkout's absolute `.githooks`, which agent worktree tools
write into the shared git config (#29).

Reopen if: Actions becomes available, or the repo moves to GitHub Pro or becomes public.

## 2026-12-09: Security checks run locally: offline ones in `make check`, network ones in `make audit`

Status: active

GitHub Actions is unavailable for this repo (issue #32), so no CI job scans for vulnerable code,
leaked secrets or vulnerable dependencies; every check has to run on the developer's machine.
The split follows whether a check is offline and fast enough to run on every change:

- `make check` (offline): ruff `S` (flake8-bandit) with the other ruff rules, and `make secrets`,
  `gitleaks git` over the history. The `pre-commit` hook runs `gitleaks git --pre-commit
  --staged`. Both print a skip line and pass when gitleaks is not installed (`brew install
  gitleaks`). `gitleaks dir` is not used: it ignores `.gitignore` and would walk `data/` (the
  5 GB KB) and `.venv`.
- `make audit` (network, on demand): `pip-audit` on the hashed `uv export` of the lock, and
  `cargo deny check` (RustSec advisories, licence allow-list, duplicates, sources) with
  `rust/lince_core/deny.toml`. It answers from advisory databases that change daily, so it
  is not part of the pass/fail gate.

Ruff `S` when it was turned on: 612 findings (525 `S101` asserts, almost all in tests; 59 `S608`).
Paths and config values pasted between quotes into DuckDB SQL now go through `text.sql_str`;
the 48 remaining `S608` in `src` build SQL from constants, escaped literals or fixed table
names and each carry `# noqa: S608 (reason)`. Outside `src` the rules that do not fit local
tools on local data are per-file ignores in `pyproject.toml`.

First `make audit` (2026-12-09): no known Python vulnerabilities (105 pinned packages); Rust:
RUSTSEC-2026-0176 and RUSTSEC-2026-0177 in pyo3 0.25.1, fixed in pyo3 0.29, which needs a
pyo3 and numpy upgrade (not a patch bump); licences, bans and sources pass.

Reopen if: Actions (or another CI) becomes available, so these checks can run on the server; or
`make audit` keeps being skipped, in which case it moves into `make check` with a cached
advisory database.

## 2026-12-09: The second pass (first-pass decisions as features) is not adopted

Status: active

Question (issue #5): does a second model fed the first pass's top-1 decisions (`SECOND_FEATURES`) beat config D?
Setup: `lince experiment experiments/second_pass.yaml` (commit `b90d0f0`, results in
`experiments/second_pass/results.md`). The second model trains on 5-fold, by-document out-of-fold first-stage
scores of AIDA train; early stopping and evaluation rows use the first stage trained on all of train. Selected on
testa, testb/KORE50/Reuters128 scored once, 2 seeds, mean ± sd in-KB accuracy:

| variant | testa (select) | testb | kore50 | reuters128 | OOD pooled | added p50 / doc |
|---|---|---|---|---|---|---|
| D (base) | 92.07 ± 0.29 | 90.11 ± 0.35 | 57.80 ± 1.50 | 79.97 ± 0.46 | 75.86 | 0 |
| D + second_pass (9 cols) | 92.94 ± 0.17 | 90.24 ± 0.24 | 57.09 ± 0.50 | 80.05 ± 1.49 | 75.79 | 0.89 ms |
| D + second_cheap (5 cols, no graph) | 92.67 ± 0.09 | 90.28 ± 0.24 | 56.74 ± 1.00 | 79.40 ± 0.11 | 75.20 | 0.92 ms |

The gain on testa (+0.6 to +0.9, the set the second model early-stops on) does not carry over: testb moves
+0.12 and +0.17, below the 0.3 to 0.5 point seed spread, and the out-of-domain sets are flat or lower.
The added latency is small (p50 0.9 ms per testb document on top of 0.3 ms of first-stage scoring; second columns
plus second model on the cached rows, so it does not repeat feature extraction) but buys no accuracy.
The cheap variant costs the same as the full one, so the cost is the extra model call, not the graph lookups.

Reopen if: a second pass uses decisions the first pass cannot see (a different model family or a joint
decoding step over mentions), or a larger train set makes the out-of-fold scores less noisy.

## 2026-12-09: The dev-kit gate is adopted as a ratchet over pre-existing debt

Status: active

The template gate (ruff rules, complexity 10, basedpyright, coverage 90%) did not pass on the
code written before adoption: 137 lint findings after `ruff format`, 22 functions above
complexity 10 (worst 23), 146 basedpyright errors in standard mode, 85.1% branch coverage.
Each limit is locked at today's value and may only tighten:

- ruff: the rules that fired are listed under `ignore` in `pyproject.toml` with their counts;
  max-complexity is 23.
- basedpyright: `.basedpyright/baseline.json` holds the 146 old errors; any new error fails.
- coverage: `fail_under = 80`, measured without the gitignored KB and models, where the
  KB-dependent tests skip (85.1% locally with them).
- clippy: the six lints that fired are allowed in `rust/lince_core/Cargo.toml`.

Reopen if: a ratchet blocks a change that is correct; fix the debt instead of raising a limit.

## 2026-12-15: Rust files are limited to 500 lines, nested modules included

Status: active (amends 2026-12-09 "File and function sizes are gated, with exceptions that only shrink")

#134 moved `rust/lince_core/src/engine.rs` (2,058 lines) unchanged into `engine/` (`mod.rs`,
`candidates.rs`, `dense.rs`, `features.rs`, `annotate.rs`, `bindings.rs`; largest 462 lines),
which emptied the Rust exception table. The largest Rust file is now `ntparse.rs` at 473, so
`tests/test_layout.py` limits every `rust/lince_core/src/**/*.rs` to 500 lines (`rglob`; the
old `glob("*.rs")` would not see `engine/`). The Python limits (600 per file, 60 per function)
are unchanged: four files and 26 functions are over 500 and 50 (#162).

Reopen if: a cohesive Rust module cannot stay under 500 lines without splitting one concern
across files.

## 2026-12-09: File and function sizes are gated, with exceptions that only shrink

Status: active (amended by 2026-12-15 "Rust files are limited to 500 lines, nested modules
included" and 2026-12-15 "Python files are limited to 500 lines, functions to 50 lines,
complexity 10 and 5 arguments")

Measured on `src/lince` (report `docs/reviews/2026-12-09-codebase-map/report.md`, section 5):
median file 271 lines, 5 files above 600 (max 1,222); median function 9 lines, 25 above 60
(max 361); `engine.rs` 2,159 lines. Limits: 600 lines per file in `src/lince`, 60 lines per
function, 800 lines per `rust/lince_core/src/*.rs` file, checked by `tests/test_layout.py`.
Today's violators are listed there at today's size; growing past an entry fails, and an entry
back under the limit must be deleted. Ruff `PLR0915` (max 50 statements) is on, with
`# noqa: PLR0915` on the 10 functions in `src` above it and per-file ignores outside `src`.

Reopen if: a split leaves the tables empty (then lower the limits: 500 per file, 50 per
function).

## 2026-12-09: Rust is gated by fmt and clippy; its behaviour is tested from pytest

Status: active

`cargo test` cannot link a PyO3 `extension-module` crate (undefined Python symbols), and the
crate has no Rust unit tests. The engine is tested through the pytest parity tests against the
Python `Disambiguator` (`tests/test_rust_*.py`), which run on every `make check`.

Reopen if: the crate gains pure-Rust logic worth unit tests (split it into a non-PyO3 crate).

## 2026-12-09: `uv sync` builds the Rust extension from `rust/lince_core`

Status: active

`lince-core` is a path dependency in the dev group, built by maturin on `uv sync`
(`cache-keys` rebuild it when Rust sources change). This replaces the earlier practice of
installing a hand-built wheel and running everything with `uv run`, which a plain
`uv sync` silently undid. `make sync` needs cargo.

Reopen if: building on sync becomes too slow for CI, or the crate is published as a wheel.

## 2026-12-09: Existing result folders stay where they are

Status: active

Results predate the template's `results/<id>/` layout: `bench/results/` (benchmarks, spikes)
and `experiments/<name>/` (declarative `lince experiment` runs, whose code writes there).
New experiments use `lince experiment`; moving old results would break the paths recorded in
model cards and reports.

Reopen if: a second results layout appears, or the experiment runner is changed anyway.

## 2026-12-09: Derived features are refreshed for the touched entities, approximately, with a bounded staleness

Status: active

Question: after a delta, how do dense vectors, types, FastRP, GNN z and PageRank of new or changed
entities become current without a global recompute, and how do workers see them? Chosen:

- `apply_delta` records the touched entities per version (`delta_touched`, a sentinel row marks a
  version as logged) and the description literals (`descriptions`, NULL = removed); `versions.refreshed`
  holds what was refreshed for that version.
- `src/lince/artefacts/refresh.py` refreshes touched rows only: dense re-encoded (exact), coarse and fine types
  recomputed (exact; fine types keep the build-time vocabulary), FastRP and GNN z of new or isolated
  entities as the normalised mean of the neighbours' vectors, PageRank of new and touched nodes by one
  power-iteration step from their in-neighbours. Rows of old entities whose neighbourhood changed keep
  their vectors and scores. Entities left without edges or description get zero rows.
- Staleness bound: the manifest keeps `stale_fraction` = entities touched since the last full build over
  all entities. Past 5% (`--full-threshold`), or when a delta predates the touched log, `lince refresh`
  runs a full rebuild; below it `lince info` shows `full_recommended: false`. 5% is a guess, not a
  measurement: no accuracy-versus-drift curve exists for this repository yet.
- Propagation reuses the delta record: with `refresh`, the writer computes and persists the rows after the
  commit and puts them in `v<N>.json` under `artefacts` (base64 float16 rows, coarse codes, type rows,
  PageRank values) before moving `HEAD`. A worker replaying the record overlays them on its loaded arrays
  (`artefacts.PatchedRows`), idempotently, so there is no second version counter and no window in which a
  version is visible without its rows. A missing record reloads the artefacts like the graph.
  A refresh that raises does not undo the commit; the record goes out without rows and the error is in
  the job result.

Evidence: `uv run pytest tests/test_incremental_refresh.py`: dense, coarse and fine-type rows of a new
entity equal a `--full` rebuild; FastRP is near its neighbour (cosine > 0.3, not equal: random
projections); removed entities and edges leave zero rows; two follower processes link the new entities
after one `refresh` delta, and that test fails with `IndexError: index 287 is out of bounds for axis 0
with size 287` when the record's rows are not replayed.

Reopen if: accuracy on a corpus with many new entities falls with `stale_fraction` before 5% (lower the
threshold), per-delta file rewrites show up in latency on a large KB (persist patches instead of whole
arrays), or the Rust engine (issue 13) needs the rows in another form.

## 2026-12-09: A delta is replayed by every worker from a log beside the KB, not re-read from DuckDB

Status: active (amended by 2026-12-21 "A delta committed but not published is published by the next
writer open or delta": a crash between commit and publish left HEAD behind, so no worker reloaded)

Question: after `POST /kb/delta`, how do all `serve --workers N` processes serve the new version?
DuckDB gives one read-write process or many read-only ones, never both, so workers that keep a
connection block the writer, and a worker cannot watch the file. Chosen:

- Workers load graph and index, then release the DuckDB connection (`KnowledgeBase.follow`). They
  keep serving from memory.
- Any worker (or `lince delta`) writes: it takes an exclusive `flock` on `<kb>.deltas/write.lock`,
  opens the file read-write for the length of one delta, commits one transaction (batch id in the
  `versions` row), then writes `v<N>.json` (CSR edge changes and the index overlay arguments, the
  same data the writer uses to update its own snapshot) and moves `HEAD` by atomic rename.
- Each request starts with `kb.refresh()`: one read of `HEAD`; if it is ahead, replay the missing
  records in order and publish the new graph and index by reference swap. A missing record (the
  last 50 are kept, or a crash between commit and publish) makes the worker reload from DuckDB.
- Jobs are JSON files in `<kb>.duckdb.deltas/jobs/`, so any worker answers `GET /kb/jobs/{id}`; one
  thread per process runs them in order and the file lock orders them across processes.
- `versions` gained a nullable `batch_id` column, added by `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`
  when a file is opened read-write; old files keep working and read-only opens do not need it.

Evidence: `tests/test_kb_delta.py` runs two separate processes and a `serve --workers 3` server;
each reports version 1 and links the new entity after a delta, and all three tests fail when
`refresh()` is disabled (`uv run pytest tests/test_kb_delta.py`). The poll costs one small file read
per request (not measured against request latency). Rejected: a per-worker read-only connection
(blocks the writer); a dedicated writer process (a second deployment unit, and workers still need
a way to learn the version).

Reopen if: the per-request read shows up in latency (move to a timed poll), deltas grow so large that
replaying JSON is slower than reloading, or the Rust engine (issue 13) needs the delta in another form.

## 2026-12-09: The Rust engine serves a delta by rebuilding its snapshot, not by overlaying it

Status: active

Question: how does `lince_core.Engine` serve a KB whose index has an overlay and whose CSR has
additions and tombstones (issue 13), and how does a worker's engine follow `kb.refresh()`? Chosen:
fold the delta into flat arrays in Python and build a new `Engine` per KB version.

- `MemIndex.merged()` keeps base label ids stable, drops removed rows from the key and posting arrays
  and appends new rows (ids after the base); facts and URIs grow to the new entity count.
  `GraphVersion.csr_arrays()` copies the base CSR once and rewrites only the touched rows.
- `VersionedEngine.get()` calls `kb.refresh()`, compares the `(graph, index)` objects with the ones its engine was
  built from and rebuilds on a difference; the swap is one reference assignment, so requests holding the
  old engine finish on it. `lince annotate` goes through it; the refusals for a delta are gone (the other
  refusals, e.g. `graph_mode`, stay).
- Static per-entity arrays are read as zero beyond their length (the engine already did); refreshing them
  is issue 12.

Evidence: `bench/rust_deltas.py`. Toy KG with the repo delta: 110 430 docs/s before, 112 634 after (1 thread, the
same value within noise because the engine is the same code over flat arrays); pickup 1.8 ms (whole engine,
ranker JSON included); `get()` with nothing changed 0.4 us. Synthetic 500 000 entities / 1 M labels / 2.5 M
edges, delta of 1 000 entities: index merge 6 ms, CSR patch 9 ms, in-degree 12 ms; delta of 20 000: 34, 166
and 25 ms (the CSR patch loops over touched rows in Python). Parity: `test_candidates_match_python_through_deltas`
(candidates, seeds, priors, per-candidate flags equal to `Disambiguator` after four rounds of add, remove,
`delete_entities` and compaction), `test_rust_engine_matches_python` (toy `lince annotate`, Rust equals Python after the
delta and predicts the new entities), `test_memindex_matches_sql_through_deltas` and `test_delta_equals_rebuild`
(merged arrays equal SQL and a rebuilt CSR). Rejected: a Rust-side overlay (two lookups per posting list and
key, tombstone checks in the BFS, a second code path to keep equal to Python, to save a rebuild that costs
tens of milliseconds); it would also make every query pay for the delta forever.

Reopen if: the rebuild at Wikidata5M scale (about 13 M labels, 21 M edges, not measured; the copies scale
linearly) is too slow for the delta rate, or two engine snapshots at once do not fit in memory (the merged
arrays are copies, about the size of the key, posting and text arrays while the old engine is in use).

## 2026-12-09: The Rust engine reads refreshed rows from the folded overlay, rebuilt on each patch

Status: superseded for mmap serving by 2026-12-14 Mapped workers remap refreshed artefacts and share
one delta fold on disk; active for RAM serving

Question (issue 18): after a `refresh` delta, does the engine that `VersionedEngine` rebuilds score new
entities with the rows Python overlays (`artefacts.PatchedRows`)? Mostly it already did: `make_engine`
re-reads `DenseIndex.load` (the patched cache entry) and `kb.coarse_types()` at every rebuild. Two gaps
remained:

- The rebuild key was `(graph, index)`. The writer publishes them before its refresher computes the rows,
  so an engine built in that window (a request during the refresh) was kept for the whole version with
  zero rows for the new entities. `tests/test_rust_engine.py::test_rust_picks_up_rows_refreshed_after_a_rebuild`
  failed on main with `assert <Engine 0x77b47e3100> is not <Engine 0x77b47e3100>`; without that assert,
  Python scored the new club 0.761777 and Rust 0.002253.
- Each rebuild after a patch gathered the whole array row by row (`PatchedRows.__array__`) into a copy owned
  by that engine, beside the overlay's base that Python kept.

Chosen, on the Python side (the constructor and `engine.rs` are unchanged):

- `apply_patch` and `reset` bump `artefacts.generation()`; `VersionedEngine` rebuilds when it changes, so
  an engine built before the rows arrived is replaced on the next `get()`.
- `artefacts.solid_dense` folds a dense or FastRP overlay with a block copy (`PatchedRows.materialize`)
  and puts the plain arrays back in the cache: Python reads the buffer the engine holds, the base is freed
  with the previous engine, and the fold happens once per patch, not once per engine.
- What the engine reads after a refresh: dense vectors and `has`, FastRP (`kge_vectors`), coarse types
  (rewritten whole by `apply_patch`), in-degree (from the graph). GNN z, fine types and global PageRank are
  not engine inputs: `rust_blockers` refuses `gnn_path`, `type_path` and `graph_extra` with or without a
  refresh, so the caller runs Python. Team flags are not refreshed by issue 12 for either engine.

Evidence: `uv run python bench/rust_deltas.py`. Toy pickup of a refresh delta 1.2 ms (1.6 ms for a plain
delta). Fold at Wikidata5M size (4 818 000 rows, FastRP float16 x 64 = 588 MiB): 1 000 refreshed rows
245 ms and 1 254 MiB peak extra with the gather, 40 ms and 588 MiB with the block copy; 20 000 rows 203 ms
/ 1 256 MiB against 31 ms / 589 MiB (tracemalloc). The potion dense index (x 256, 2.4 GB) folds in about
410 ms (block copy only; the gather was not run there, it would peak near 5 GB extra). Parity:
`test_rust_matches_python_through_a_refresh` (a follower process; the writer is a separate process with
`refresher`) and the test above give equal URIs and scores (6 decimals) for the new club and athlete.
Rejected: passing base and patch rows to Rust (a row lookup through the overlay in every dense and FastRP
read, a second code path to keep equal to Python, to save one copy per refresh delta).

Reopen if: the fold of the dense index (about 0.4 s and one extra copy while the previous engine lives)
shows up in latency or memory at the delta rate, or `mmap` serving (`LINCE_MMAP=1`) is used with Rust and
`refresh` deltas: the folded arrays are private RAM, not the shared page cache.

## 2026-12-14: Mapped workers remap refreshed artefacts and share one delta fold on disk

Status: active

Supersedes, for `LINCE_MMAP=1`, 2026-12-09 The Rust engine reads refreshed rows from the folded
overlay; its reopen condition (mmap serving with Rust and `refresh` deltas) was met. With config D
on Wikidata5M each worker's private footprint grew from 0.64 to 6.2–6.6 GiB after one refresh
delta, 13.1 GiB for two workers rebuilding at once (`docs/spikes/2026-12-14-worker-memory-after-refresh-config-d.md`,
#127). The 2026-12-13 spike that called this within budget read compressed memory as free.

- `patches.apply_patch`: the writer persists the rows before it publishes the record, so a worker
  serving mapped dense, FastRP or GNN files maps them again instead of overlaying, when the record
  is the head version and the files hold its rows (checked row by row; otherwise the overlay as
  before). The engine then reads the shared pages; nothing is folded. A lagging worker keeps the
  overlay until it replays the head record, since in-place writes already carry later rows.
- `engines.folded`: the index with the delta's overlay (`MemIndex.merged`) and the patched CSR are
  written once per KB state to `<kb>.deltas/folded/` under a file lock by the first worker that
  needs them; the others map them. A state is named by a digest of the mapped base files and the
  overlay content, so a worker never maps another state's arrays. Files and directory are fsynced
  before the rename and `done`, written last, lists every file's size; a state whose sizes do not
  match is rebuilt, and temps of dead writers are removed under the lock. The last 4 states per
  kind are kept; an older engine keeps its unlinked files mapped. RAM serving, a missing or
  read-only delta directory, or any write or read error fold in process as before, with one
  warning per process.
- `KnowledgeBase.fingerprint` releases a follower's connection again: config D's engine rebuild
  read it through `GraphAux.load` and kept the DuckDB file open, so no other process could write
  the next delta.

Evidence: `uv run pytest tests/test_folded.py` (two mapped followers of a refresh delta map the
same folded files, Rust equals Python, RAM serving still folds in process; a lagging worker keeps
the overlay; crashed or partial states are rebuilt, temps swept, old states evicted; a read-only
directory falls back with a warning; two processes fold one state once). Wikidata5M, config D, all workers rebuilding at once:
0.9–2.5 GiB per worker after the refresh, peak total 3.6 / 5.0 / 6.0 GiB at 2 / 3 / 4 workers,
lowest host sample 30% free (`bench/results/worker_memory_after_refresh_config_d.json`). Four
workers are the measured safe count on 16 GiB; before the fix it was one. Parity is unchanged:
the folded arrays are what `merged()` and `csr_arrays()` return, and the URI digest was the same
before and after the fix.

Reopen if: the fold of one delta (about 1.4 GB written and fsynced at Wikidata5M size) shows up
in latency at the delta rate; a request needs exact per-version rows while the files change in
place under its engine (a mapped base sees a later delta's rows of other entities, as before this
change: versioned artefact files would close it); the folded directory grows past a few states;
or the fine-type fold (#138) or the per-rebuild in-degree and PageRank copies become a large
share of a worker's footprint.

## 2026-12-09: The `classic` profile departs from the Java AGDISTIS code in six places

Status: active for the six behaviours; "ports AGDISTIS as written" and the Java-replica tests superseded by 2026-12-22 "Candidate generation's label rules reimplemented in a clean room, same behaviour" and "The classic graph stage reimplemented in a clean room, same behaviour"

`classic` ports AGDISTIS as written (the list is in `docs/architecture.md`, section 5) except:

1. `Word2num` and the final Stanford-lemma + Lancaster-stem fallback are not ported
   (`DEPARTURE` in `src/lince/core/text.py` and `Disambiguator._search_with_fallbacks`).
2. HITS on a graph without edges gives 0, not NaN; ties go to the candidate found first, because
   Java's order depends on `HashSet` iteration (`DEPARTURE` in `src/lince/graph/csr.py`, HITS).
3. Heuristic expansion keeps insertion order and the shortest containing label wins, the stated
   intent of the Java comment, instead of a `HashSet`- and reference-equality-dependent tie-break
   (`DEPARTURE` in `src/lince/core/text.py`).
4. Exact label lookup goes through a normalised key (a superset of what Java accepts), so there
   is no Lucene top-100 cut before the exact-match filter; when more than `search_limit` labels
   match, the most linked entities (in-degree) are kept, not an arbitrary 100 (comment in
   `Disambiguator._search`). With alias-rich KBs the arbitrary cut decided recall.
5. The BFS keeps a visited set; Java re-queues seen nodes. The edge set is the same
   (`src/lince/graph/csr.py`, BFS; tested against a line-by-line replica of the Java code).
6. Popularity, context and acronym search, off by default in AGDISTIS, are not ported to
   `classic`. The `fast` and `quality` profiles have their own prior, dense context and ranker.

Evidence: `uv run pytest tests/test_graph.py -k java` (`test_bfs_matches_java_semantics`,
`test_hits_matches_java_loop`, against line-by-line replicas of the Java code) and the `DEPARTURE` marks (`grep -rn DEPARTURE src`). Accuracy of `classic` on
KORE50 and Reuters-128 is in `docs/spikes/2026-12-08-java-equivalent-accuracy.md`.

Reopen if: a comparison against the Java service on the same KB needs exact output parity, or an
AGDISTIS user needs `Word2num` or the lemma fallback.

## 2026-12-09: `data/corpus/gold_wikidata.tsv` is tracked despite the no-data rule

Status: superseded by 2026-12-23 "Apache-2.0 for the project; `gold_wikidata.tsv` untracked"

The file maps the DBpedia gold URIs of KORE50 and Reuters-128 to Wikidata QIDs (420 rows, 415
with a QID, 22 kB; identifiers only, no text). It was made once by `scripts/map_gold_wikidata.py`
through the enwiki API (commit `c777c67`), whose redirects and titles change over time, so a
rerun can give a different mapping and move every KORE50 and Reuters-128 number. It is tracked
through a `.gitignore` exception (`!data/corpus/gold_wikidata.tsv`); `bench/evaluate.py`
(`--gold-map`) and the feature cache key (`src/lince/features/cache.py`) read it. The rule in
`AGENTS.md` ("never commit data") targets dumps, exports and corpora, which stay ignored.

Reopen if: the file grows past a small mapping, a test needs it (then it moves to
`tests/fixtures/`), or the corpora get Wikidata gold upstream.

## 2026-12-14: N-Triples ingest can stage through the Rust reader; DuckDB's `PARSE_NT` stays the default

Status: active

`lince_core.NtReader` (`rust/lince_core/src/ntparse.rs`) reproduces `PARSE_NT` and
`ntriples_with_lang` row for row, including their quirks (RE2's `\s`, code-point `substr`,
yyjson's string rules), rather than parsing N-Triples to the spec with a library such as
oxttl, which would change the KB (it decodes IRI escapes that `PARSE_NT` keeps, and rejects
lines `PARSE_NT` skips). It raises where `PARSE_NT` raises, and also on files that mix a bare
CR with LF, which DuckDB sometimes accepts. On the full DBpedia dump the KB is identical; at 10
threads under a 5 GB cap the DuckDB ingest runs out of memory and the Rust path fits (4334 MB,
120 s); at 4 threads the KB peak is about the same (3950 vs 3809 MB). Evidence:
`docs/spikes/2026-12-14-streaming-nt-parser.md`, `tests/test_nt_stream.py`.

Reopen if: a KB built with `parser="rust"` differs from the DuckDB one, or the Rust path is to
become the default (then `PARSE_NT`'s callers in deltas and `stage_triples` move too).

## 2026-12-21: A request reads one published (graph, index) pair, pinned for its whole run

Status: active

The 2026-12-18 audit (Discussion #255, A7) found Python inference reporting an older KB version
than its labels: `Disambiguator.run` took the graph once but candidate lookups read the live
index, which a delta can replace in between. A one-worker HTTP run with batches of 128 returned
4,608 entity results out of 298,112 with labels from a version newer than the one reported. The
Rust wrapper had the same window: `VersionedEngine._make` recorded the graph and index, then the
build read `kb.index` and `kb.graph` again, so a delta during a rebuild gave an engine on the new
version labelled with the old one (`tests/test_pinned_state.py`, failing on `2fd0b29`).

`KnowledgeBase` now keeps graph and index as one tuple, `_state`, swapped by a single assignment
wherever a version is published (delta, follower replay, reload, compaction).
`KnowledgeBase.pinned()` returns the KB's methods over one such pair; `Disambiguator.run`, a
Python batch (`Linker.many`) and every Rust engine build (`VersionedEngine(kb, build)`, where
`build` now takes the pinned KB) read only from it. SQL lookups without the in-memory index still
read the committed tables, not a pinned version.

Reopen if: serving without the in-memory index must also be version-consistent, or derived
artefacts (dense, KGE, types) need to be pinned with the same pair (A5 covers mmap-backed ones).
