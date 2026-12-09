import pytest


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, config: pytest.Config):
    # `-q` in addopts hides pytest-randomly's header line, so the seed is repeated here.
    seed = getattr(config.option, "randomly_seed", None)
    if isinstance(seed, int):
        terminalreporter.write_line(f"random order: replay with --randomly-seed={seed}")
