.PHONY: help sync lint format typecheck deadcode test process-test audit hooks hooks-installed check rust-lint

help:  ## List targets
	@grep -E '^[a-z-]+:.*## ' Makefile | sed 's/:.*## /: /'

RUST = rust/lince_core/Cargo.toml

sync:  ## Install the locked environment (builds the Rust extension; needs cargo)
	uv sync --all-extras

lint:  ## ruff check and format check
	uv run ruff check .
	uv run ruff format --check .

format:  ## Apply ruff fixes and formatting, cargo fmt
	uv run ruff check --fix .
	uv run ruff format .
	cargo fmt --manifest-path $(RUST)

rust-lint:  ## cargo fmt check and clippy (Rust is tested through the pytest parity tests)
	cargo fmt --manifest-path $(RUST) --check
	cargo clippy --manifest-path $(RUST) --release --all-targets -- -D warnings

typecheck:  ## basedpyright
	uv run basedpyright

deadcode:  ## vulture on the package
	uv run vulture src --min-confidence 80

test:  ## pytest with the coverage ratchet
	uv run pytest --cov --cov-report=term-missing

audit:  ## Known vulnerabilities in dependencies
	uv run pip-audit

hooks:  ## Install the versioned git hooks
	git config core.hooksPath .githooks

hooks-installed:
	@# Agent worktree tools rewrite hooksPath to the main checkout's absolute .githooks (#29).
	@python3 -c 'import os,subprocess as s,sys; g=lambda *a: s.run(["git",*a],capture_output=True,text=True).stdout.strip(); p=os.path.realpath; r=g("rev-parse","--show-toplevel"); m=os.path.dirname(p(os.path.join(r,g("rev-parse","--git-common-dir")))); h=g("config","core.hooksPath"); sys.exit(0 if h and p(os.path.join(r,h)) in {p(os.path.join(r,".githooks")),p(os.path.join(m,".githooks"))} else 1)' \
	  || { echo "hooks not installed: run make hooks" >&2; exit 1; }

check: hooks-installed lint rust-lint typecheck deadcode test  ## The gate: green before any PR
