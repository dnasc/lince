# lince: working agreement

Fast entity linking over your own knowledge graph

Read this before changing anything. It applies to people and to agents: what is not negotiable
here, and the incident that made it so. How to set up, open a PR and what guards `main`:
[CONTRIBUTING.md](CONTRIBUTING.md).

## Language

Code, comments, docs, issues, PRs and commits are in English.

## Where things live

- **Open work: GitHub issues**, grouped by milestone. No "next steps" list in any file.
- **Decisions and findings: `docs/decisions.md`**, with the evidence, a `Status:` line and what
  would reopen them. A correction marks the old entry superseded.
- **Every other doc: the place and sections in `docs/writing.md`.**
- **Done: git history and closed issues.**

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

## Data

Never commit data, dumps, exports or `.env`. Tests use synthetic fixtures that keep the structure
the test measures.
