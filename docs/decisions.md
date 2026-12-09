# Decisions

Each entry: the decision, the evidence behind it, a `Status:` line (`active` or `superseded by
<date> <title>`) and what would reopen it. The format is in `docs/writing.md`. Do not relitigate
a recorded decision without new evidence; add a dated entry and mark the old one superseded.
Open work never lives here; it lives in issues.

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

## 2026-12-09: A delta is replayed by every worker from a log beside the KB, not re-read from DuckDB

Status: active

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
