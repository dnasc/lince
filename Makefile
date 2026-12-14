.PHONY: layers help sync lint format typecheck deadcode test diffcov process-test secrets audit hooks hooks-installed check rust-lint rust-stubs rust-stub-drift docker docker-smoke

help:  ## List targets
	@grep -E '^[a-z-]+:.*## ' Makefile | sed 's/:.*## /: /'

RUST = rust/lince_core/Cargo.toml
RUST_STUB = rust/lince_core/lince_core.pyi
STUB_GEN = uv run cargo run --manifest-path $(RUST) --locked --features stubs --bin stub_gen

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
	uv run cargo clippy --manifest-path $(RUST) --locked --release --all-targets --features stubs -- -D warnings

rust-stubs:  ## Regenerate the checked-in lince_core type stub
	$(STUB_GEN)

rust-stub-drift:  ## Verify the Rust bindings match the checked-in stub
	@set -eu; out=$$(mktemp -d); trap 'rm -rf "$$out"' EXIT; \
		$(STUB_GEN) -- "$$out"; \
		diff -u $(RUST_STUB) "$$out/lince_core.pyi" || { echo "Run make rust-stubs" >&2; exit 1; }

layers:  ## enforce package import boundaries
	uv run lint-imports --no-cache

typecheck:  ## basedpyright
	uv run basedpyright

deadcode:  ## vulture on the package
	uv run vulture src --min-confidence 80

test:  ## pytest with the coverage ratchet, random order and a timeout (writes coverage.xml)
	uv run pytest --cov --cov-report=term-missing --cov-report=xml

# diff-cover diffs against the merge base (three dots), so a stale origin/main only widens the
# diff: stricter, never looser. `git fetch origin` first, or pass DIFF_BASE=<commit>.
DIFF_BASE ?= origin/main

diffcov:  ## Coverage of the lines changed since DIFF_BASE (default origin/main), from coverage.xml
	@git rev-parse --verify --quiet $(DIFF_BASE) >/dev/null \
	  || { echo "diffcov: $(DIFF_BASE) not found: git fetch origin, or set DIFF_BASE" >&2; exit 1; }
	uv run diff-cover coverage.xml --compare-branch=$(DIFF_BASE) --fail-under=90

# `gitleaks git`, not `gitleaks dir`: dir mode ignores .gitignore and would walk data/ (the 5 GB
# KB) and .venv. Staged changes are scanned by the pre-commit hook.
secrets:  ## gitleaks over the git history (offline; skipped when gitleaks is absent)
	@if command -v gitleaks >/dev/null 2>&1; then \
		gitleaks git --no-banner --redact; \
	else \
		echo "secrets: gitleaks not installed, skipping: brew install gitleaks" >&2; \
	fi

audit:  ## Known vulnerabilities and licences in dependencies (network; not part of check)
	uv export --frozen --all-extras --no-emit-project --no-emit-package lince-core \
		| uv run pip-audit -r /dev/stdin --disable-pip --require-hashes --progress-spinner off
	@if cargo deny --version >/dev/null 2>&1; then \
		cargo deny --manifest-path $(RUST) check; \
	else \
		echo "audit: cargo-deny not installed, skipping Rust: cargo install --locked cargo-deny" >&2; \
	fi

IMAGE ?= lince:dev
TOY = examples/toy_kg/build/toy

docker:  ## Build the serving image (IMAGE=lince:dev; PLATFORM=linux/amd64 for another arch)
	docker build $(if $(PLATFORM),--platform $(PLATFORM)) -t $(IMAGE) .

docker-smoke: docker  ## The image serves the toy project with the same entities as a local server
	$(MAKE) -C examples/toy_kg build prior train LINCE="uv run lince"
	sh docker/smoke.sh $(IMAGE) $(TOY)

hooks:  ## Install the versioned git hooks
	git config core.hooksPath .githooks

hooks-installed:
	@# Agent worktree tools rewrite hooksPath to the main checkout's absolute .githooks (#29).
	@python3 -c 'import os,subprocess as s,sys; g=lambda *a: s.run(["git",*a],capture_output=True,text=True).stdout.strip(); p=os.path.realpath; r=g("rev-parse","--show-toplevel"); m=os.path.dirname(p(os.path.join(r,g("rev-parse","--git-common-dir")))); h=g("config","core.hooksPath"); sys.exit(0 if h and p(os.path.join(r,h)) in {p(os.path.join(r,".githooks")),p(os.path.join(m,".githooks"))} else 1)' \
	  || { echo "hooks not installed: run make hooks" >&2; exit 1; }

check: hooks-installed lint secrets rust-lint rust-stub-drift layers typecheck deadcode test diffcov  ## The gate: green before any PR
