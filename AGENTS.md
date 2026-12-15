# lince: working agreement

Fast entity linking over your own knowledge graph

Read this before changing anything. It applies to people and to agents. Keep it short: what is
not negotiable here, and the incident that made it so.

## Instruction compatibility

`AGENTS.md` is the canonical working agreement. After updating an older project, a retained
`CLAUDE.md` may contain project-specific rules. Read those rules too until they have been moved
here; then replace that file with the Claude import `@AGENTS.md`, or remove it if unused.

## Language

Code, comments, agent instructions and docs are in English. Issues, PRs and commits
follow `language` in `.github/flow.toml`. The owner chats in Portuguese.

## Where things live

- **Open work: GitHub issues** on `dnasc/lince`, grouped as
  `.github/flow.toml` says (milestone, sprint or cycle). No "next steps" list in any file.
- **Decisions and findings: `docs/decisions.md`**, with the evidence, a `Status:` line and what
  would reopen them. A correction marks the old entry superseded; nothing is deleted.
- **Every other doc: the place and sections in `docs/writing.md`.** Spikes, reviews,
  experiment results and research each have one home; nothing doc-like at the root.
- **Done: git history and closed issues.**
- **Development workflow settings: `.github/flow.toml`.** Keep shared rules in tracked files,
  never only in an agent's local memory, which may be lost when the repo moves.

## Process

- Every change starts from an issue. One issue per PR; the PR body says `Closes #N`. Every PR has
  a milestone.
- Branches: `feat/`, `fix/`, `docs/`, `chore/`, `refactor/`, `test/` + slug. Squash merge. Never
  push to `main` (the `pre-push` hook refuses).
- **Nothing on the server guards `main` today.** Rulesets and branch protection need GitHub Pro
  for a private repo (403), and Actions is unavailable, so the guard is local: the `pre-push`
  hook refuses `main`, `commit-msg` runs `scripts/process_policy.py`, and every PR is merged only
  after `ci-local` passes `make check` on its head. Admin `gh` actions (transfer, visibility,
  collaborators) are an accepted risk; the owner's `gh` login doesn't carry `delete_repo`. See the
  README, "What guards `main`".
- **Merging goes through the Dev Kit merge guard** (`github-flow@lince-dev-kit`, a PreToolUse
  hook; decision 2026-12-14). It refuses `gh pr merge` unless the PR is open, mergeable, not
  behind `main`, has a milestone, `Closes #N`, a `**State**` comment, no unresolved threads, and a
  favorable review of the exact head from a collaborator (not a bot): an approval from another
  login, or a comment review with the lines `Reviewed head: <sha>`, `Independent review: yes`
  and `Verdict: ready to merge`. A `Verdict: changes requested` blocks until the same reviewer
  posts a favorable review of the new head. The command is
  `gh pr merge <N> --squash --delete-branch --match-head-commit <sha> --subject "..."
  --body-file .tmp/squash.md`, run from this checkout.
  While Actions is unavailable the body file holds ``Gate: `ci_local.py run <N>` passed on <sha>.``
  and the head needs a `ci-local` success status; when Actions runs, the line is
  ``Gate: `gh pr checks <N>` passed on <sha>.``
- Titles: `type(scope): summary`, max 72 characters. The body proves: command, number, where to
  check.
- **No attribution footers.** Never `Co-Authored-By: Claude`, "Generated with", robot emoji or
  session links. `scripts/process_policy.py` rejects them in the hook and in CI.

## The gate

`make check`: hooks installed, ruff (with bandit `S`), gitleaks when installed, cargo fmt +
clippy, basedpyright, vulture, pytest in random order with a coverage ratchet and a timeout, and
90% coverage of the changed lines (`make diffcov`; limits and why: `docs/decisions.md`,
2026-12-09). `make audit` (network, not in the gate) checks dependencies.
Green before declaring any work done. Run `make sync hooks` once per clone.

A new gate (test, hook, CI step) is seen failing on the defect it exists for before it is trusted.

## Invariants

- **One process holding the KB at a time.** The Wikidata5M KB and its index take about 5 GB;
  the development machine has 16 GB. Two KB-loading jobs (or a training job next to a test
  run) pushed swap to 28 of 30 GB on 2026-12-08. Extract features once to the feature cache
  and train from it; keep any other process under 4 GB; check `memory_pressure` first.
  Tests that load the real KB use the `real_kb` fixture: it reads the main checkout's `data/`
  (also from a worktree), holds its `.tmp/kb.lock` and never waits. When another process holds
  the lock, memory pressure is not normal, or the KB or an artefact is missing, those tests skip
  and the summary says why. Run `make check` under the lock like any KB job: the wrapper counts as
  the holder. **The merge gate runs `LINCE_REQUIRE_KB=1 make check` under the lock**, which
  turns those skips into failures, so parity cannot pass unrun (decisions.md, 2026-12-15).
- **Python and Rust predict the same thing.** The Rust engine is a port of the Python
  `Disambiguator`, which stays the reference. A feature or setting lands in both, or the Rust
  engine refuses that configuration and the caller falls back to Python. The parity tests in
  `tests/test_rust_engine.py` compare predictions on AIDA testb when the KB is present.
- **Column order of the ranker features never changes.** Trained models and the Rust engine
  index features by position; model cards pin the list (`check_model_card`). Add new columns
  through the registry in `src/lince/features/registry.py`, never reorder.
- **Accuracy protocol.** Train on AIDA train, choose on testa with the rule fixed beforehand,
  report testb once per final configuration, with at least two seeds (testb moves 0.5 to 1
  point between seeds). A number chosen by looking at testb is not a result.
- **Optional components default off.** Every signal beyond the base ranker is behind a
  `Settings` field and a feature group, so it can be ablated with `lince experiment`.

## Comments

Fewer. A comment records the reason for a non-obvious decision, ideally with the measured number
behind it, in as few lines as that takes. Code you did not change gets no new comments. These are
not comments, delete them:

- what the next line does, or a docstring that repeats the signature;
- section banners (`# ---- loading ----`);
- the story of the change: "now also handles X", "was Y before", "tried Z first";
- an answer to a reviewer ("review round 2, finding 1: ..."): answer in the PR, fix the code.

## Parallel work

One git worktree per line of work, under `.worktrees/` (ignored). Never two agents in the same
directory: branch and index are shared state.

## Picking work

Use the Dev Kit backlog planner with `.github/flow.toml`. Fetch the pinned helper once per
checkout with GitHub CLI:

```sh
mkdir -p .tmp/plan-backlog
gh api 'repos/dnasc/dev-kit/contents/workflows/github-flow/skills/plan-backlog/plan_backlog.py?ref=dc19eab34ccaa130058112866d98bc453f255a9d' -H 'Accept: application/vnd.github.raw+json' > .tmp/plan-backlog/plan_backlog.py
python3 .tmp/plan-backlog/plan_backlog.py plan
```

Take the first issue in dispatch order whose blockers are closed and whose lane is free. Replan
when starting a wave or when the mix of work across lanes changes. Only a `p1` or an issue that
blocks current work may jump the queue. Use `plan --scope` to propose milestone membership and
apply its digest only after the owner confirms. Keep the KB lock for the entire KB-heavy job.
The scheduler serializes the gate and estimates dispatch effort. Its hours are provisional.

## Session handoff

- In-flight issues and PRs carry a "State" comment: what was reviewed, what is being fixed, where.
- `.tmp/handoff.md` (ignored) holds only what is running right now and the next issue to pick
  up; the order is the open milestone, not a copy of it. No history.
- Write it when stopping on purpose and whenever a PR opens or merges, after background
  agents have reported. "Near 70% of the context" never fires: an agent cannot see its
  context fill.

## Data

Never commit data, dumps, exports or `.env`. Tests use synthetic fixtures that keep the structure
the test measures.
