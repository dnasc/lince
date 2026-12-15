from collections.abc import Iterator
from pathlib import Path

import pytest

from tests import kb_lock

REAL_KB = Path("data/kb/wd5m.duckdb")


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, config: pytest.Config):
    # `-q` in addopts hides pytest-randomly's header line, so the seed is repeated here.
    seed = getattr(config.option, "randomly_seed", None)
    if isinstance(seed, int):
        terminalreporter.write_line(f"random order: replay with --randomly-seed={seed}")


@pytest.fixture(scope="session")
def real_kb_db() -> Iterator[Path]:
    """``data/kb/wd5m.duckdb``, with the KB lock held (or held for us by a wrapper) for the session."""
    if not REAL_KB.exists():
        pytest.skip(f"{REAL_KB} missing")
    if why := kb_lock.memory_refusal():
        pytest.skip(f"real KB not loaded: {why}")
    held, why = kb_lock.acquire(kb_lock.lock_path())
    if why:
        pytest.skip(f"real KB not loaded: {why}")
    try:
        yield REAL_KB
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
