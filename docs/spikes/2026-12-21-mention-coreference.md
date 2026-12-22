# Spike: a pairwise mention coreference model for name expansion

Question (#272): does a small model that says which mentions of a document name the same entity
beat rule-based name expansion for config D?
Answer: yes, on testa. The model finds same-entity mention pairs at F1 0.906, against 0.825 for
the AGDISTIS substring rule and 0.805 for a token-suffix rule. End to end, letting the short mention
borrow the linked mention's candidates (no rewrite), with the link probability as a ranker column,
scores 91.96 against 91.70 for the AGDISTIS rewrite, with the same candidate recall. Decision rule
branch 1: #271 takes the model; #274 ships it (Rust, bundle, prune refit, testb). Status: done,
measurement on testa only. Date 2026-12-21.

## Setup

- Code: branch `feat/mention-coref-spike`. `src/lince/index/coref.py` (pair features, the token
  rule, the model's links), `Settings.coref_links` / `coref_model_path` / `coref_threshold`, the
  `coref_model` feature group (`coref_p`), `scripts/spike_coref_pairs.py` (pairs, fit, pairwise
  scores). The ablation harness and candidate recall come from #271 (`586cb0f`, cherry-picked).
- Pairs: every mention pair of a document. Positive when both golds are equal and not NIL.
- Pair features, written from their definitions: token counts, same folded tokens, token suffix,
  token prefix, Jaccard, acronym (letters of the short one equal the initials of the long one),
  character trigram Dice, NER tags of both, mention and character distance, which comes first,
  all-caps of both, whether both have a top prior entity and whether it is the same (top-1 per
  raw surface from the shared KB's `pem`, which is ReFinED's, not the AIDA-free prior of
  decisions.md 2026-12-17). Every variant, rules included, shares that prior, so the comparison
  is relative; the absolute pair F1 may be optimistic if ReFinED's prior holds AIDA annotations.
  #274 refits the pair model on the AIDA-free prior.
- Reproduce the pair model the end-to-end run reads (`.tmp/coref/pair.cbm`), from the worktree root
  with `data/` linked to the main checkout, under the KB lock:
  `uv run python -I scripts/spike_coref_pairs.py top data/kb/wd5m.duckdb .tmp/coref/top.json`, then
  `uv run python -I scripts/spike_coref_pairs.py fit .tmp/coref/top.json .tmp/coref/pair.cbm
  results/272-mention-coref 0`.
- Model: CatBoost classifier, depth 6, learning rate 0.1, up to 1000 iterations, early stopping on
  testa (od_wait 50), seed 0. Thresholds: the testa F1 maxima, direct links and transitive
  closure separately.
- Rule baselines: `agdistis` is `heuristic_expansion` as candidate generation applies it
  (longest first, substring of a longer earlier label); `tokens` the token-suffix rule with a PER
  guard (#271's proposal). Both, and the model's closure, also link mentions with the same folded
  text, which share candidates without any rule.

## Decision rule (fixed before the end-to-end run)

End to end: config D without the stage-1 prune model (its model is bound to `heuristic_expansion`),
train on AIDA train, testa, seeds 0 and 1, mean in-KB accuracy and candidate recall.
`coref_threshold` is the pairwise direct-link threshold above, fixed before this run. Commit
`c78f827` fixed the rule, not the number: the number, 0.45, is the testa F1 maximum that
`scripts/spike_coref_pairs.py fit` printed afterwards, and it went into
`experiments/coref_spike.yaml` before the end-to-end run started.
Variants:

- `base`: AGDISTIS expansion (rewrite), no coreference;
- `none`: no expansion, no coreference;
- `tokens`: no expansion; the token rule links mentions, the short one borrows the long one's top
  `coref_k` = 5 candidates, and the ranker gets the `coref` group;
- `model`: as `tokens`, with the pairwise model's links and its `coref_p` column;
- `base_model`: AGDISTIS expansion kept, plus the model's links and columns (features only).

Recommendation for #271, first that applies:

1. **model** if `model` ≥ `tokens` + 0.20 and `model` ≥ `base` − 0.10 and its recall ≥ `base`
   recall − 0.05.
2. **token rule** if `tokens` ≥ `base` − 0.10 and its recall ≥ `base` recall − 0.05.
3. **features in the ranker only** if `base_model` ≥ `base` + 0.20 (#271 then keeps an expansion
   rewrite and adds the model's columns).
4. Otherwise **keep the AGDISTIS expansion behaviour**, rewritten from its definition in #271.

The model "wins" (a follow-up issue for Rust, the bundle, the prune refit and testb) only under 1
or 3. No testb in this spike.

## Results

Pairwise, testa (`results/272-mention-coref/pairwise_s0.json`; `scripts/spike_coref_pairs.py fit`).
Pairs: train 554,120 (18,609 positive, 3.4%), testa 163,585 (5,298 positive).

| linker | P | R | F1 | links |
|---|---|---|---|---|
| same folded text only | 0.851 | 0.720 | 0.780 | 4485 |
| agdistis (substring) | 0.784 | 0.871 | 0.825 | 5887 |
| tokens (suffix, PER guard) | 0.832 | 0.779 | 0.805 | 4965 |
| model, direct (t = 0.45) | 0.874 | 0.941 | 0.906 | 5707 |
| model, transitive closure (t = 0.55) | 0.871 | 0.945 | 0.907 | 5747 |

The closure adds nothing over direct links; the end-to-end run uses direct links at 0.45. Most
used features: NER tags of both mentions, the longer mention's token count, the mention distance,
whether both have a prior entity, trigram Dice.

End to end, testa (`experiments/coref_spike/results.md`, commit `96c13f4`; `lince experiment
experiments/coref_spike.yaml --select-only`, 13 minutes on the KB lock):

| variant | #feat | testa acc | Δ vs base | candidate recall |
|---|---|---|---|---|
| base (AGDISTIS rewrite) | 52 | 91.70 ± 0.17 | | 99.11 |
| none | 52 | 91.22 ± 0.12 | -0.48 | 98.57 |
| tokens | 58 | 91.63 ± 0.00 | -0.07 | 99.02 |
| model | 59 | 91.96 ± 0.05 | +0.26 | 99.11 |
| base_model | 59 | 91.52 ± 0.24 | -0.18 | 99.11 |

Rule: `model` 91.96 ≥ `tokens` + 0.20 = 91.83, ≥ `base` − 0.10, and its recall 99.11 ≥ 99.06:
branch 1, the model.

Cost: the pair model fits in 19 s (205 iterations), is 256 KB, and scores testa's 163,585 pairs in
0.44 s (about 2 ms per document). Its top-prior feature is one `prior(k=1)` lookup per surface,
memoised. Feature extraction of testa took 13 s with the model against 9 s for `tokens`.

## Measured, guessed

- Measured: the tables above, testa only, two ranker seeds, one pair-model seed.
- Guessed: that the +0.26 survives testb and the refitted prune model. The margin is about 1.5
  seed standard deviations of `base`; #274 measures it under the accuracy protocol.
- Not explained: `base_model` loses 0.18. Rewriting the mention and borrowing from the same
  antecedent overlap; the spike does not separate the two.

## Decisions asked

- #271 uses the model's links instead of an expansion rewrite, once #274 lands; until then #271
  keeps `heuristic_expansion` as it is.

## Follow-up issues

- #274: Rust port, pair model in the bundle, prune refit, testb with two seeds.
