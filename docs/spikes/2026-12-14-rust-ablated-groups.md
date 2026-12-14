# Rust engine: skipping the feature groups an ablated card does not list

Question: does the Rust engine get faster when it skips the stage-2 groups a ranker card omits, and do
predictions stay the same? Answer: on the `-graph` card AIDA testb runs 1.13x faster with a cold cache
and 1.18-1.19x warm, with an identical trace; config D (every group listed) is unchanged (0.97-1.03x,
noise). Status: measured, #27. Date: 2026-12-14.

## Setup

- Commit `6a14074` (branch `perf/rust-ablated-groups`), Apple Silicon host with 8 logical CPUs, load
  average 4.8-5.8 during both runs (other agents' jobs), 52-61% memory free (`memory_pressure -Q`), KB
  lock held for each run.
- KB `data/kb/wd5m.duckdb`, AIDA testb (231 documents), prune model `data/kb/prune_potion.cbm`,
  `prune_k` 10, FastRP `data/kb/kge/fastrp64` loaded in both runs.
- Ablated card: `data/kb/ranker_ga_nograph_noindeg.cbm` (drops coherence, HITS, FastRP and in-degree
  columns; keeps team). Control: `data/kb/ranker_combo_D_s0.cbm` (config D).
- One engine per run, `lince_core.set_opts(skip_groups=...)` toggles between computing every group and
  skipping the unlisted ones. 5 passes per mode, interleaved, per thread count and cache state.

```sh
python .tmp/lockrun.py env PYTHONPATH=src python bench/rust_perf.py --skip-ab --threads 1,8 --repeats 5 \
  --model data/kb/ranker_ga_nograph_noindeg.cbm --json bench/results/rust_ablated_groups_nograph.json
python .tmp/lockrun.py env PYTHONPATH=src python bench/rust_perf.py --skip-ab --threads 1,8 --repeats 5 \
  --model data/kb/ranker_combo_D_s0.cbm --json bench/results/rust_ablated_groups_config_d.json
```

`lockrun.py` (a scratch wrapper, not in the repo) holds the KB lock for the whole command:

```python
import fcntl, subprocess, sys

with open(".tmp/kb.lock", "a") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    sys.exit(subprocess.run(sys.argv[1:]).returncode)
```

## Measured

Parity (`skip_parity` in both files): pairs, kept candidates, winners identical; max |diff| of the
stage-1 matrix, stage-2 matrix and scores 0.0.

Docs/s, median of 5 passes (`skip_ab` in the files; min and max are there too):

| card | threads | cache | computed | skipped | speedup |
|---|---|---|---|---|---|
| `-graph` | 1 | cold | 365.4 | 411.7 | 1.127 |
| `-graph` | 1 | warm | 406.9 | 481.6 | 1.184 |
| `-graph` | 8 | cold | 1850.1 | 2086.6 | 1.128 |
| `-graph` | 8 | warm | 2131.4 | 2542.9 | 1.193 |
| config D | 1 | cold | 197.8 | 195.5 | 0.989 |
| config D | 1 | warm | 211.4 | 205.1 | 0.970 |
| config D | 8 | cold | 895.3 | 885.5 | 0.989 |
| config D | 8 | warm | 961.3 | 994.3 | 1.034 |

Stage profile, `-graph` card, 1 thread, cold cache (`skip_profile_cold_1thread_ms_doc`): computing every
group spends 0.194 ms/doc in `s2_coherence` and 0.133 in `s2_kge` of 2.705 total; skipping removes both
stages and the total is 2.336 ms/doc.

The config D rows move in both directions by up to 3%, within the min-max spread of a single mode; config
D lists every group the engine gates, so nothing is skipped there.

## Guessed

- The gain is the share of CSR and FastRP coherence in a document's time; a card that drops only `team`
  or `doc_context` saves less (team is a few array reads; the document encoding is one model2vec pass).
  Not measured on wd5m: no such card is on disk.
