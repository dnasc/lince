# Contributing to lince

Work starts from a GitHub issue. [AGENTS.md](AGENTS.md) holds the invariants every change keeps
(people and agents alike). Why things are the way they are: [docs/decisions.md](docs/decisions.md).
Where each kind of doc goes: [docs/writing.md](docs/writing.md).

## Setup

You need [uv](https://docs.astral.sh/uv/) and a Rust toolchain (`cargo`); the Python package
builds the Rust extension. Once per clone:

```sh
make sync hooks
```

`make sync` installs the locked environment; `make hooks` points git at the versioned hooks in
`.githooks/`. `make help` lists every target.

## The gate

`make check` must be green before every PR: ruff (with bandit), gitleaks when installed, cargo
fmt + clippy, the Rust stub drift check, import boundaries, basedpyright, vulture, and pytest in
random order with a coverage ratchet, a timeout and 90% coverage of the changed lines
(`make diffcov`, against `origin/main`). `make audit` (network, not in the gate) checks
dependencies.

Tests that load the real Wikidata5M KB skip without it, and the summary says why. The merge gate
runs them with `LINCE_REQUIRE_KB=1 make check`, which turns those skips into failures. The KB
takes about 5 GB of memory: run one KB-loading job at a time (AGENTS.md, Invariants).

## Pull requests

- One issue per PR; the body says `Closes #N`, and the PR has a milestone.
- Branch: `feat/`, `fix/`, `docs/`, `chore/`, `refactor/` or `test/` plus a slug.
- Title: `type(scope): summary`, at most 72 characters. Commits follow the same form.
- The body proves the change: the command run, the number measured, where to check.
- Squash merge.
- No attribution footers (`Co-Authored-By` an assistant, "Generated with", session links).
  `scripts/process_policy.py` rejects them, together with the title, `Closes #N` and milestone
  rules.

## Repository layout

| what | where |
|---|---|
| package, CLI, HTTP API | `src/lince/` |
| Rust inference engine | `rust/lince_core/` |
| tests (parity with Rust needs the KB) | `tests/` |
| benchmark and training scripts | `bench/`, `scripts/` |
| toy example | `examples/toy_kg/` |
| `lince experiment` configs (outputs are not tracked) | `experiments/*.yaml` |
| user docs, decisions, how docs are written | `docs/` |
| git hooks, CI | `.githooks/`, `.github/workflows/` |

## What guards `main`

Today the guard is local. The `pre-push` hook refuses pushes to `main`, the `commit-msg` hook runs
the commit policy (`scripts/process_policy.py`), and the maintainer merges a PR only after a
review of its exact head and a green `make check` on that head.

Once the repository is public, the server adds its own guard: the `ci` workflow
(`.github/workflows/ci.yml`) runs `make check` and the PR policy (title, attribution,
`Closes #N`, milestone, commit messages) on every pull request, and a ruleset on `main` requires
those checks and a pull request before merging.
