# GERBIL micro-F1 next to in-KB accuracy, on four more out-of-domain corpora

How does config D score under GERBIL's D2KB micro-F1, the number MAG and the DICE LLM paper
report, and on MSNBC, AQUAINT, ACE2004 and RSS-500? It depends on how a GERBIL adapter sends a
mention lince leaves unlinked. If the adapter sends the span with a NIL URI, micro-F1 is 6.0 to
13.7 points below in-KB accuracy on the five corpora with NIL golds or golds outside
Wikidata5M, and 1.2 points below on KORE50. If it omits the span (the strict variant), micro-F1
is 4.7 to 31.8 points below on those five corpora. GERBIL's code allows both; its counting is cited below.
Out-of-domain report only: no configuration was chosen from these numbers.
Status: measured, 2026-12-14, #42.

## Metric

`bench/evaluate.py` `gerbil_d2kb`, also used by `bench/combo_eval.py acc`. One (gold, predicted)
pair per gold mention; tests: `tests/test_gerbil_eval.py`.

- **Reference KB.** Wikidata: a gold counts as an entity when it maps to a QID, whether or not
  the QID is in Wikidata5M. A gold with no QID (`*null*`, `notInWiki`, a deleted or never
  created page) is NIL. GERBIL does the same: a dataset URI that does not resolve is replaced
  by a synthetic URI outside every known KB (`EntityCheckerManagerImpl.checkMeaning`).
  `http://www.wikidata.org/entity/` is one of GERBIL's default known KBs (`gerbil.properties`,
  `DefaultWellKnownKB`).
- **How GERBIL counts D2KB** (dice-group/gerbil at `63b92e1`, 2026-06-23, read 2026-12-14;
  paths under `src/main/java/org/aksw/gerbil/`).
  - `evaluate/EvaluatorFactory.createEvaluator`, `case D2KB`: system markings whose span
    matches no gold span are dropped (`SearcherBasedNotMatchingMarkingFilter` with
    `StrongSpanMatchingsSearcher`). The rest are classified as IN_KB
    (`UriBasedMeaningClassifier`) or as EE (`EmergingEntityMeaningClassifier`).
  - A marking is IN_KB when one of its URIs starts with a known KB namespace
    (`semantic/kb/AbstractWhiteListBasedUriKBClassifier.containsKBUri`). An empty URI set is
    therefore EE.
  - `matching/impl/AbstractMeaningMatchingsSearcher.findMatchings`: a gold and a system marking
    match when both are IN_KB with overlapping URIs, or when both are not IN_KB. Any two NILs
    match.
  - `matching/impl/MatchingsCounterImpl.countMatchings`: each gold marking with a match is a TP
    and each without one is an FN. Each system marking left unused is an FP.
- **Two variants for a mention lince leaves unlinked** (`uri = None`, which happens only when
  the mention has no candidate). Both follow from the code above. Which one applies depends on
  what the adapter sends; no lince GERBIL adapter exists, so neither is the one GERBIL "uses":
  - **NIL annotation** (the top-level `micro`, `in_kb`, `ee`). The adapter returns the span with
    a non-KB or empty URI. Against a NIL gold this is a TP; against a KB gold it is an FP and an
    FN. Every gold span then has one prediction, so micro P = R = F1 = accuracy over all gold
    mentions, NIL included (`test_micro_f1_equals_accuracy_over_all_mentions_when_every_span_is_answered`).
  - **Strict** (`strict`). The adapter omits the span, so the mention is only an FN and never
    earns a TP against a NIL gold (`test_strict_variant_scores_an_unlinked_mention_as_a_miss_only`).
  - Unverified: whether a NIF phrase with no `itsrdf:taIdentRef` reaches the evaluator as an
    empty-URI meaning or is dropped. The parser lives in the separate `gerbil.nif.transfer`
    library, which was not read. An adapter can avoid the question by sending a synthetic
    `notInWiki` URI.
- **InKB / EE.** GERBIL's two side columns: InKB keeps only IN_KB markings on both sides, EE
  keeps only EE markings.
- **In-KB accuracy** (the number reported so far) keeps only mentions whose gold is in
  Wikidata5M, so a gold the KB lacks leaves the denominator instead of counting as an error.

## Setup

- Code: branch `feat/gerbil-micro-f1` (PR #140), merged with `origin/main` at `3a61248`. Host: arm64 macOS 27.2.1, 16 GiB.
- Models: config D seeds 0, 1, 2 (`data/kb/ranker_combo_D_s{0,1,2}.cbm`; settings from their
  cards), the configuration chosen in `bench/results/combo/summary.md`. Seed 0 reproduces the
  KORE50 and Reuters-128 numbers recorded there (58.87, 79.64).
- Corpora, built by `scripts/fetch_corpora.sh --ood` and `scripts/prepare_ood_corpora.py`
  (usage in its docstring), not committed:

| corpus | source | sha256 of the download | docs | mentions | NIL golds |
|---|---|---|---|---|---|
| MSNBC | Ratinov et al. ACL 2011 Wikification release (`ACL2011WikificationData.zip`) | `6a94aa1f…e9f2c` | 20 | 755 | 83 |
| AQUAINT | same zip | same | 50 | 727 | 0 |
| ACE2004 | same zip (`ACE2004_Coref_Turking/Dev`) | same | 57 | 306 | 73 |
| RSS-500 | AKSW N3 collection, `RSS-500.ttl` | `b63fbafd…cbb99` | 500 | 1000 | 482 |

  Every offset in the three Wikification sets lands on its surface form once the raw text is
  decoded (UTF-8, else Windows-1252) with CRLF kept: 0 mentions dropped. Gold titles map to
  QIDs through the enwiki API (redirects followed) into `data/corpus/ood/title_qids.tsv`
  (1420 titles, 64 without a QID; sha256 `096cc261…86998`). A rerun reuses that file; a fresh
  one can map differently (`docs/decisions.md`, 2026-12-14).

Command, from the main checkout, holding the KB lock (max RSS 3.7 GB). The first run, before the
strict variant existed, gave the same non-strict counts for every seed and corpus:

```sh
uv run --project .worktrees/gerbil-micro-f1 --no-sync python -I \
  .worktrees/gerbil-micro-f1/bench/combo_eval.py acc --lock .tmp/kb.lock \
  --models D@0:data/kb/ranker_combo_D_s0.cbm,D@1:data/kb/ranker_combo_D_s1.cbm,D@2:data/kb/ranker_combo_D_s2.cbm \
  --corpora kore50=data/corpus/kore50.ttl,reuters128=data/corpus/reuters128.ttl,msnbc=data/corpus/ood/msnbc.jsonl,aquaint=data/corpus/ood/aquaint.jsonl,ace2004=data/corpus/ood/ace2004.jsonl,rss500=data/corpus/ood/rss500.jsonl \
  --json .tmp/gerbil-ood/combo_D_v2.json
```

Raw per-seed counts: `bench/results/ood_gerbil_wd5m_D.json`.

## Measured

Points, mean ± sample sd over seeds 0, 1, 2. "In Wikidata": gold mentions with a QID; "in KB":
those whose QID is in Wikidata5M. EE is "-" where the corpus has no NIL gold.

| corpus | mentions | in Wikidata | in KB | in-KB acc | micro-F1, NIL annotation | micro-F1, strict (P / R) | InKB F1 (P / R) | EE F1 |
|---|---|---|---|---|---|---|---|---|
| KORE50 | 144 | 144 | 141 | 57.92 ± 1.08 | 56.71 ± 1.06 | 56.71 ± 1.06 (56.71 / 56.71) | 56.71 ± 1.06 (56.71 / 56.71) | - |
| Reuters-128 | 880 | 629 | 619 | 79.54 ± 0.81 | 71.40 ± 0.57 | 62.28 ± 0.63 (70.23 / 55.95) | 74.04 ± 0.76 (70.23 / 78.27) | 63.26 ± 0.00 |
| MSNBC | 755 | 672 | 643 | 93.16 ± 0.16 | 84.50 ± 0.14 | 82.00 ± 0.14 (84.84 / 79.34) | 86.94 ± 0.15 (84.84 / 89.14) | 59.09 ± 0.00 |
| AQUAINT | 727 | 727 | 675 | 83.56 ± 0.39 | 77.58 ± 0.36 | 78.83 ± 0.37 (80.11 / 77.58) | 78.83 ± 0.37 (80.11 / 77.58) | - |
| ACE2004 | 306 | 233 | 225 | 86.37 ± 0.51 | 72.66 ± 0.38 | 68.07 ± 0.40 (73.33 / 63.51) | 78.04 ± 0.46 (73.33 / 83.40) | 49.12 ± 0.00 |
| RSS-500 | 1000 | 518 | 492 | 74.73 ± 0.42 | 63.87 ± 0.21 | 42.95 ± 0.24 (51.64 / 36.77) | 59.78 ± 0.34 (51.64 / 70.98) | 70.39 ± 0.00 |

P and R are means; EE is the NIL-annotation variant (strict EE has no TP by construction).

- The gap between the two headline numbers has two sources, both visible in the seed 0
  counts: NIL golds that lince links anyway (RSS-500: 211 of 482 NIL golds get an entity) and
  Wikidata golds missing from Wikidata5M (AQUAINT: 52 of 727).
- EE does not move between seeds: lince predicts NIL only when a mention has no candidate,
  which the ranker does not decide.
- KORE50 and AQUAINT have no NIL gold; AQUAINT still has 23 NIL predictions (seed 0), all
  false positives in EE and misses in micro. On AQUAINT strict is higher than the NIL-annotation
  variant (78.83 vs 77.58): omitting those 23 spans removes their false positives.
- Strict costs most where NIL golds are many and lince leaves them unlinked: RSS-500 drops from
  63.87 to 42.95 (271 NIL golds credited in the NIL-annotation variant, seed 0), Reuters-128
  from 71.40 to 62.28 (136).

## Guessed

- A NIL threshold on the ranker score would raise RSS-500 micro-F1 most: there, linked NILs are
  211 of the 362 micro errors (seed 0). Not measured.
- Published GERBIL numbers use DBpedia or Wikipedia as the reference KB of their time; our
  Wikidata mapping of 2026 resolves some titles they counted as emerging entities, and the
  reverse. Comparisons with MAG or the DICE paper stay approximate (`unverified` by how much).

## Decisions asked

None. The corpora widen the out-of-domain report; any use of them to choose a configuration
needs its selection rule written first.
