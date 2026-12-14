# Mapped serving at one, two and four workers, guarded rerun

Does four-worker config D serving still hold up with workers proven to map the shared index?
Yes. Every worker in all 12 groups mapped the 18 shared index and graph files. Four workers
beat two at 16 clients in each of the 4 rounds, at 116.1–141.2 docs/s against 84.4–114.2.
The host was loaded (one-minute load 8.2–15.5), so the absolute numbers are lower than an idle
machine would give. Status: measured, 2026-12-14, #128. Supersedes
[the 2026-12-13 spike](2026-12-13-worker-scaling.md).

## Setup

- Code: `6fb6554` (`test/worker-scale-rerun`). The JSON marks the tree dirty because of one
  uncommitted edit to `docs/spikes/2026-12-13-worker-scaling.md`. The bench code was committed.
- Host: arm64 `Mac17,2`, 10 CPUs, 16 GiB, macOS 27.2.1, Python 3.12.14 (`meta.host`).
- KB: `data/kb/wd5m.duckdb` with fingerprint version 0, 4,818,311 entities,
  24,014,973 labels and 16,686,993 edges (`meta.kb_fingerprint`). Card:
  `data/kb/ranker_combo_D_s0.cbm.json` (`meta.card_sha256`). Corpus: AIDA testb, 231 documents.
- Server: the same command as the 2026-12-13 run (`serve --mmap --threads-per-worker 1`,
  `LINCE_BATCH_ENGINE=python`, one numerical thread). Worker groups ran one after another under
  the KB lock. Four rounds used the orders 1,2,4 / 4,2,1 / 1,2,4 / 4,2,1.
- Shared index proof: after the warmup, `prove_shared` runs `lsof -d txt` on every worker pid.
  It checks once, at the end of the warmup, and fails the run unless each worker maps all 18
  files in `wd5m.duckdb.index/` and `wd5m.duckdb.csr/`. `tests/test_worker_scale.py` shows the
  check rejecting a process that loaded the same snapshots without mmap.
- Warmup: 64 requests per worker (64, 128 or 256), up from 32 shared by every worker count. Each
  worker's CPU time during the warmup is recorded (`warmup_cpu_s`) to show that every worker took
  part.
- Memory guard: the harness samples `memory_pressure -Q` about once a second. It stops the group
  when free memory is at or below 20% (`available <= minimum` in `run_server`).
- Load: the machine was not quiet. Other agents' test runs were going on at the same time. The
  JSON records the load average before and after each worker group (`preflight_loadavg`,
  `loadavg_after`) and each concurrency level (`levels[].loadavg_before/after`).

```sh
# from the main checkout (data/ lives there), with this worktree's interpreter
HF_HUB_OFFLINE=1 .worktrees/worker-scale-rerun/.venv/bin/python \
  .worktrees/worker-scale-rerun/bench/worker_scale.py \
  --out .worktrees/worker-scale-rerun/.tmp/worker-scale/results.json \
  --lock .tmp/kb.lock --orders "1,2,4;4,2,1;1,2,4;4,2,1"
```

The first attempt stopped in round 2. `stop()` hit `PermissionError` from `killpg(group, 0)`
after a one-worker group had exited, and `6fb6554` fixed that. The rerun above wrote
[`bench/results/worker_scale_guarded.json`](../../bench/results/worker_scale_guarded.json).

## Measured

Throughput is the min–max across 4 rounds, in docs/s. Latencies are in ms. The last columns
use all 4 rounds for each worker count.

| Workers | 1 client | 4 clients | 16 clients | p50 at 16 | p99 at 16 | Startup s | Lowest host free |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 23.8–32.8 | 58.9–80.5 | 66.3–76.2 | 169.8–192.9 | 715.7–892.3 | 2.92–11.37 | 44% |
| 2 | 23.2–36.3 | 63.1–82.8 | 84.4–114.2 | 96.7–163.0 | 505.3–766.6 | 5.52–9.31 | 40% |
| 4 | 14.3–43.1 | 70.0–110.5 | 116.1–141.2 | 42.1–104.5 | 404.1–683.2 | 7.28–12.06 | 35% |

Docs/s at 16 clients, one cell per round:

| Round (order) | 1 worker | 2 workers | 4 workers | Load before 4-worker group |
|---|---:|---:|---:|---:|
| 1 (1,2,4) | 67.3 | 114.2 | 124.2 | 9.09 |
| 2 (4,2,1) | 66.3 | 84.4 | 141.2 | 12.31 |
| 3 (1,2,4) | 66.3 | 89.7 | 138.5 | 10.29 |
| 4 (4,2,1) | 76.2 | 103.3 | 116.1 | 8.46 |

Memory, from `proc_pid_rusage` per worker after all levels, in GiB:

| Workers | Footprint per worker | Footprint, all workers | RSS per worker (counts shared mapped pages) |
|---:|---:|---:|---:|
| 1 | 1.14–1.21 | 1.14–1.21 | 3.40–4.21 |
| 2 | 0.71–0.91 | 1.46–1.73 | 2.88–3.76 |
| 4 | 0.58–0.82 | 2.58–2.69 | 2.04–3.43 |

- All 12 groups returned the same URI digest (`f6123c71…`), across concurrency levels and worker
  counts.
- Every worker mapped 18 of the 18 shared files (`workers_after_warmup[].mapped_shared_files`).
  The proof holds as of the end of the warmup; it is not repeated after the measured levels.
  Every worker used 2.52–7.27 s of CPU during the warmup.
- One-minute load ranged from 8.17 to 15.48 across all levels (start 9.01, end 8.17).

## Guessed

- One client at 4 workers still ran slowly in 3 of 4 rounds (14.3, 16.1 and 24.9 docs/s, against
  43.1 in round 1). This happened even though every worker had done 3.35–7.27 s of warmup work.
  So the shortness of the 32-request warmup does not explain #128's low 1-client numbers on its
  own. One possible cause, not tested: a single client's requests rotate across 4 workers, and
  under a load of 8–15 each worker waits for the scheduler. Another, also not tested: some pages
  a worker needs are still cold because the warmup covered only part of the corpus per worker.
- The 1-worker numbers fell from 45–48 to 24–33 docs/s at one client, and from 96 to 66–76 at
  16 clients. The 2026-12-13 run had a load of 2–4.5. The higher load probably explains the drop;
  the code change since then (#139, #141) has not been ruled out.
- The 4-worker lead at 16 clients probably holds on a quiet machine. The size of the lead does
  not carry over: on a loaded host, more workers also compete for CPU with other processes.

## Claim check

| Claim | Reported | Checked | Status | Source |
|---|---|---|---|---|
| Workers mapped the shared index | 18 files each | 18 in each of 28 worker rows | Confirmed | `runs[].workers_after_warmup[].mapped_shared_files` |
| Four workers at 16 clients | 116.1–141.2 docs/s | 124.2, 141.2, 138.5, 116.1 | Confirmed | `runs[workers=4].levels[2].docs_per_s` |
| Four beat two in every round at 16 clients | 4 of 4 | 124.2>114.2, 141.2>84.4, 138.5>89.7, 116.1>103.3 | Confirmed | same, `workers=2` |
| Lowest host free at four workers | 35% | 39, 38, 35, 37 | Confirmed | `runs[].min_memory_free_pct` |
| One URI digest | 1 | 1 distinct across 12 rows | Confirmed | `runs[].answers_sha256` |

## Corrections to the 2026-12-13 spike

- "Two workers delivered the more repeatable result" and "four … trailed two in the first round":
  in this rerun, four workers beat two at 16 clients in all 4 rounds. The 2026-12-13 run did not
  prove that the shared index was mapped, so its 2-against-4 comparison is not evidence.
- "Stops the process group below 20%": the harness stops at or below 20%. The old spike's
  wording is fixed in place.
