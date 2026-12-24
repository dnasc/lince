# Writing docs

Which docs exist, where they live and what each one holds.

## Every doc

- English, with a file name that says what is inside (`split_counts.csv`, not `result2.csv`).
- Opens with 3–5 lines: the question, the answer, the status, the date.
- Every number sits next to the command or the source that produced it. A number nobody
  checked is marked `unverified`.
- Measured and guessed are separate sections in any report.
- No roadmap or announced future work; that lives in issues.

## Where each kind goes

| Kind | Place | Holds |
|---|---|---|
| Overview | `README.md` | purpose, install, a short example, headline numbers, links to the docs |
| Decision | `docs/decisions.md` | one entry per decision, in the format below |
| Spike | the private research repository | one question per file: setup (commit, data, models, seeds), a results table pointing at the result files, measured, guessed, decisions asked, follow-up issues. A follow-up spike is a new file, never "Part 2". Its finding lands here as a `docs/decisions.md` entry |
| Experiment | its issue + the private research repository | protocol in the issue before the run; outputs, config sha and sanity counts next to the run. `lince experiment` writes `experiments/<name>/`, which git ignores here |
| Review | the private research repository | the verdict first. Generated inputs live under `tests/fixtures/` and are referenced by path |
| Research | the private research repository | sources, data and scripts; a primary quote next to each figure |
| Scratch | `.tmp/` (ignored) | `handoff.md` and files for the task in progress only |

Nothing doc-like at the repo root besides `README.md`, `AGENTS.md`, `CONTRIBUTING.md`,
`CHANGELOG.md` and the licence files GitHub reads there (`LICENSE`, `NOTICE`, `CITATION.cff`). A
rendered page (an HTML view, a hosted artifact) is built from a source in the repo, and its URL is
recorded next to that source.

## Decision entries

```markdown
## YYYY-MM-DD: <the decision as one sentence>

Status: active | superseded by YYYY-MM-DD <title>

<claim and evidence: command, number, where to check>

Reopen if: <what new evidence would change it>
```

A correction edits the old entry's `Status:` line and links to the new entry, and the new
entry names the one it supersedes. Nothing is deleted. Long evidence goes in a linked file.

## Agent instructions

`AGENTS.md`, `CLAUDE.md` and skills hold only what an agent cannot read from the repo: the
check commands, slow or misleading spots, decisions that are not in the code, and anything
corrected twice. No architecture overview or file layout. A person writes or prunes them;
they are not generated wholesale. A rule that must never bend becomes a hook, not a louder
line.

## Generated text

A factual doc written by an agent is checked claim by claim before anything cites it: a
table with claim, reported value, value found, status (confirmed, partial, not found,
wrong) and source. The table is kept next to the doc, and the doc is corrected against it.
