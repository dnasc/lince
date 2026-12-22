# Contributing to lince

Work starts from a GitHub issue; [AGENTS.md](AGENTS.md) holds the working agreement and
invariants for people and agents alike. Why things are the way they are:
[docs/decisions.md](docs/decisions.md). Where each kind of doc goes:
[docs/writing.md](docs/writing.md).

## Setup and the gate

Run `make sync hooks` once per clone. `make check` must be green before every PR: ruff (with
bandit), gitleaks when installed, cargo fmt + clippy, basedpyright, vulture, and pytest in random
order with a coverage ratchet and 90% coverage of the changed lines. Tests that load the real
Wikidata5M KB skip without it; the merge gate runs them (`LINCE_REQUIRE_KB=1 make check`).

## Pull requests

One issue per PR, a branch named `feat/`, `fix/`, `docs/`, `chore/`, `refactor/` or `test/` plus
a slug, a title `type(scope): summary` of at most 72 characters, `Closes #N` and a milestone in
the body, and a body that proves the change: command, number, where to check. Squash merge. No
attribution footers: `scripts/process_policy.py` rejects them.

## What guards `main`

No server-side guard: rulesets and branch protection need GitHub Pro for a private repo, and
GitHub Actions is unavailable. The `pre-push` hook refuses pushes to `main`, the `commit-msg`
hook enforces the commit policy (`scripts/process_policy.py`), and a PR is merged only after
`ci-local` runs `make check` on its head commit (decision 2026-12-09).

A merge needs an independent review of the exact PR head, a passing gate, a published State
comment and a squash command pinned to that head: `--match-head-commit <sha>` and a
`--body-file` that contains ``Gate: `ci_local.py run <N>` passed on <sha>.`` (``gh pr checks
<N>`` once Actions runs). AGENTS.md lists every check, and decision 2026-12-14 records what a
local guard does not cover. A maintainer may enforce these checks with a merge guard hook in
their own agent settings; nothing in this repo installs one (decision 2026-12-21).
