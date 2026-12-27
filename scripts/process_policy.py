"""Process rules shared by the commit-msg hook and the CI process job.

- Titles follow Conventional Commits: `type(scope): summary`, max 72 characters.
- No assistant attribution anywhere (co-author lines, "Generated with", robot emoji, session links).
- PR bodies close an issue with `Closes #N`, and every PR has a milestone.

Usage:
  python3 process_policy.py commit-msg <file>                     # git hook
  python3 process_policy.py pr <title> <body-file> [<milestone>]  # CI or local gate
Standard library only, so the hook runs with any python3.
Kept identical to the copy in templates/python-project/scripts/; a test enforces it. The Node
port, scripts/process-policy.mjs, enforces the same rules: tests/process_policy_cases.json runs
both.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TYPES = ("feat", "fix", "docs", "test", "chore", "refactor", "perf", "ci", "build")
# ASCII semantics, as in the Node port (scripts/process-policy.mjs): Python's Unicode \w, \d and
# \b would accept forms such as `Closes #１` that JS rejects.
# `.` and `\S` differ between Python and JS (\r, \u2028, BOM, Unicode spaces), so both spell the
# classes out: whitespace is ASCII whitespace, and a title has no line terminator.
TITLE = re.compile(
    rf"({'|'.join(TYPES)})(\([a-z0-9][a-z0-9_-]*\))?!?: [^ \t\n\r\f\v][^\n\r\u2028\u2029]*",
    re.ASCII,
)
SPACE = " \t\n\r\f\v"
MAX_TITLE = 72
# Co-author lines match on the assistant's identity, not on the word "Claude": a human co-author
# may be called Claude.
ATTRIBUTION = re.compile(
    # ASCII word boundaries, as JS's \b: "éclaude code" still counts as the name.
    r"co-authored-by:[^\n]*(anthropic|(?<![A-Za-z0-9_])claude (code|opus|sonnet|haiku|fable)"
    r"(?![A-Za-z0-9_]))"
    r"|generated with \[?claude"
    r"|claude\.com/claude-code"
    r"|claude-session:"
    r"|\U0001F916",
    re.IGNORECASE,
)
# The forms GitHub links as closing: `Closes #4`, `Closes: #4`, `Closes owner/repo#4`.
CLOSES = re.compile(
    r"\b(close[sd]?|fix(e[sd])?|resolve[sd]?):? ([\w.-]+/[\w.-]+)?#\d+", re.IGNORECASE | re.ASCII
)
# Git splits a message only at \n (and \r\n); str.splitlines() also splits at \x0b, \x0c, \x85
# and others, which hid `# Co-Authored-By: ...` after a form feed as a comment line.
LINES = re.compile(r"\r\n|\r|\n")
# With `git commit -v` the staged diff follows this line; it is not part of the message.
SCISSORS = "# ------------------------ >8 ------------------------"


def title_errors(title: str) -> list[str]:
    if title.startswith(("Merge ", "Revert ")):
        return []
    errors = []
    if not TITLE.fullmatch(title):
        errors.append(
            f"title must be `type(scope): summary` with type in {', '.join(TYPES)}: {title!r}"
        )
    if len(title) > MAX_TITLE:
        errors.append(f"title has {len(title)} characters (max {MAX_TITLE})")
    return errors


def attribution_errors(text: str) -> list[str]:
    match = ATTRIBUTION.search(text)
    return [f"assistant attribution is not allowed: {match.group(0)!r}"] if match else []


def commit_errors(message: str) -> list[str]:
    message = message.split(SCISSORS, 1)[0]
    lines = [line for line in LINES.split(message) if not line.startswith("#")]
    title = next((line for line in lines if line.strip(SPACE)), "")
    return title_errors(title) + attribution_errors("\n".join(lines))


def pr_errors(title: str, body: str, milestone: str | None = None) -> list[str]:
    errors = title_errors(title) + attribution_errors(title + "\n" + body)
    if not CLOSES.search(body):
        errors.append("PR body must close an issue with `Closes #N`")
    if milestone is not None and not milestone.strip(SPACE):
        errors.append("PR must have a milestone")
    return errors


def main(argv: list[str]) -> int:
    if len(argv) >= 3 and argv[1] == "commit-msg":
        errors = commit_errors(Path(argv[2]).read_text())
    elif len(argv) >= 4 and argv[1] == "pr":
        milestone = argv[4] if len(argv) >= 5 else None
        errors = pr_errors(argv[2], Path(argv[3]).read_text(), milestone)
    else:
        print(__doc__)
        return 2
    for error in errors:
        print(f"process: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
