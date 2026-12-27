from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest
from bench.kb_lock import lock_path

from tests import kb_lock

REAL_KB = Path("data/kb/wd5m.duckdb")


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, config: pytest.Config):
    # `-q` in addopts hides pytest-randomly's header line, so the seed is repeated here.
    seed = getattr(config.option, "randomly_seed", None)
    if isinstance(seed, int):
        terminalreporter.write_line(f"random order: replay with --randomly-seed={seed}")
    for why, n in Counter(kb_lock.REFUSALS).items():
        terminalreporter.write_line(
            f"real-KB tests not run ({n}x): {why}; {kb_lock.STRICT}=1 makes this a failure"
        )


@pytest.fixture(scope="session")
def real_kb_db() -> Iterator[Path]:
    """The main checkout's ``data/kb/wd5m.duckdb``, with the KB lock held (or held for us by a
    wrapper) for the session."""
    try:
        db, lock = kb_lock.data_root() / REAL_KB, lock_path()
    except LookupError as exc:
        kb_lock.refuse(str(exc))
    if not db.exists():
        kb_lock.refuse(f"{db} missing")
    if why := kb_lock.memory_refusal():
        kb_lock.refuse(f"real KB not loaded: {why}")
    held, why = kb_lock.acquire(lock)
    if why:
        kb_lock.refuse(f"real KB not loaded: {why}")
    try:
        yield db
    finally:
        if held:
            held.close()


@pytest.fixture(scope="session")
def real_kb(real_kb_db: Path):
    from lince.kb.adapters import WIKIDATA
    from lince.kb.store import KnowledgeBase

    kb = KnowledgeBase(str(real_kb_db), WIKIDATA, read_only=True)
    kb.load_index()
    return kb


@pytest.fixture
def main_data(monkeypatch) -> Path:
    """Run the test from the data root, so ``data/...`` paths (also inside ranker cards and
    ``read_aida``) name the main checkout's artefacts from any worktree."""
    try:
        root = kb_lock.data_root()
    except LookupError as exc:
        kb_lock.refuse(str(exc))
    monkeypatch.chdir(root)
    return root
