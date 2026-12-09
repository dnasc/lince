"""Rules of scripts/process_policy.py, shared by the commit-msg hook and the CI process job.

Kept identical to the copy in templates/python-project/tests/; a test enforces it.
"""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "process_policy.py"
_SPEC = importlib.util.spec_from_file_location("process_policy", _PATH)
assert _SPEC and _SPEC.loader
policy = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(policy)


def test_conventional_title_passes() -> None:
    assert policy.commit_errors("feat(core): add the thing\n\nBody.") == []


def test_snake_case_scope_passes() -> None:
    assert policy.commit_errors("feat(sample_project): add loader") == []


def test_title_over_72_characters_fails() -> None:
    assert policy.commit_errors("feat: " + "x" * 70)


def test_title_without_type_fails() -> None:
    assert policy.commit_errors("add the thing")


def test_assistant_attribution_fails() -> None:
    message = "fix: bug\n\nCo-Authored-By: Claude <noreply@anthropic.com>"
    assert policy.commit_errors(message)


def test_assistant_model_coauthor_fails() -> None:
    message = "fix: bug\n\nCo-Authored-By: Claude Opus 5.5 <someone@example.com>"
    assert policy.commit_errors(message)


def test_human_coauthor_named_claude_passes() -> None:
    message = "fix: bug\n\nCo-authored-by: Claude Dupont <claude@example.fr>"
    assert policy.commit_errors(message) == []


def test_generated_with_footer_fails() -> None:
    assert policy.pr_errors("fix: bug", "Closes #1\n\nGenerated with [Claude Code]", "M0")


def test_diff_after_scissors_is_ignored() -> None:
    message = f"fix: bug\n{policy.SCISSORS}\n+Co-Authored-By: Claude <noreply@anthropic.com>"
    assert policy.commit_errors(message) == []


def test_pr_without_closes_fails() -> None:
    assert policy.pr_errors("fix: bug", "No issue here.", "M0")


def test_pr_without_milestone_fails() -> None:
    assert policy.pr_errors("fix: bug", "Closes #1", "")


def test_pr_with_closes_and_milestone_passes() -> None:
    assert policy.pr_errors("fix: bug", "Closes #1", "M0") == []


def test_pr_closing_forms_github_accepts_pass() -> None:
    for body in ("Closes: #4", "Fixes owner/repo#4", "resolved #4"):
        assert policy.pr_errors("fix: bug", body, "M0") == [], body
