# Spike: a pairwise mention coreference model for name expansion

Question (#272): does a small model that says which mentions of a document name the same entity
beat rule-based name expansion for config D?
Answer: pending. Status: running. Date 2026-12-21.

## Setup

- Code: branch `feat/mention-coref-spike`. `src/lince/index/coref.py` (pair features, the token
  rule, the model's links), `Settings.coref_links` / `coref_model_path` / `coref_threshold`, the
  `coref_model` feature group (`coref_p`), `scripts/spike_coref_pairs.py` (pairs, fit, pairwise
  scores). The ablation harness and candidate recall come from #271 (`586cb0f`, cherry-picked).
- Pairs: every mention pair of a document. Positive when both golds are equal and not NIL.
- Pair features, written from their definitions: token counts, same folded tokens, token suffix,
  token prefix, Jaccard, acronym (letters of the short one equal the initials of the long one),
  character trigram Dice, NER tags of both, mention and character distance, which comes first,
  all-caps of both, whether both have a top prior entity and whether it is the same (the KB's
  `pem`, top-1 per raw surface).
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
`coref_threshold` is the pairwise direct-link threshold above, fixed before this run.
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

Pending.
