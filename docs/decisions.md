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
