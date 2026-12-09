# Spike: a delta on the full Wikidata5M KB

Question: how fast is a delta applied on the full Wikidata5M KB, and what does it cost the read
path and compaction? Answer: a delta of 21k edge changes and 1k new entities applies in
1.6 s; the graph stage slows by 0.04 ms per document; compaction takes 17 s and equals base +
delta. Status: done. Date 2026-12-08.

## Setup

- Commit `c777c67`. `bench/dynamic.py` at that commit, full Wikidata5M KB (16,686,993 edges).
- Delta: 10,000 removed edges, 11,000 added edges and 1,000 new labelled entities (12,000 added
  triples), applied as version 1, then compacted.
- Output: `bench/results/dynamic_wd5m.json`.

## Results

| step | value |
|---|---|
| apply delta (version 1) | 1.61 s |
| graph stage per document: base / with delta / after compaction | 1.02 / 1.06 / 1.09 ms |
| compaction | 17.2 s, edges equal to base + delta |
| global PageRank, iterations: cold base / cold delta / warm-started delta | 62 / 62 / 31 |
| global PageRank, seconds: same order | 9.4 / 9.94 / 6.25 s |

## Measured

- All rows of the table come from `dynamic_wd5m.json`.
- The old snapshot is unchanged after the delta (`old_snapshot_unchanged`), the new entity is
  found (`new_entity_found`), and 200 sampled removed edges are gone
  (`removed_edges_checked_gone`).

## Guessed

- The graph-stage differences (0.04–0.07 ms) are within noise of one run.

## Decisions asked

None here. How deltas reach workers and the Rust engine is in `docs/decisions.md`
(2026-12-09 entries on delta replay and on the Rust engine).

## Claim check

| claim | reported | found | status | source |
|---|---|---|---|---|
| delta size | 10k removed, 11k added, 1k entities | 10000, 11000, 12000 added triples | confirmed (1k entities = 12000 − 11000, inferred) | `apply_delta` |
| apply time | 1.6 s, version 1 | 1.61 s, version 1 | confirmed | `apply_delta_s`, `apply_delta.version` |
| graph stage | 1.02 / 1.06 / 1.09 ms | same | confirmed | `graph_stage_ms_*` |
| compaction | 17 s, equal to base + delta | 17.201 s, `matches_delta` true | confirmed | `compact` |
| old snapshot unchanged | yes | true | confirmed | `old_snapshot_unchanged` |
| PageRank iterations | 62 cold, 31 warm | 62, 31 | confirmed | `pagerank_*` |
