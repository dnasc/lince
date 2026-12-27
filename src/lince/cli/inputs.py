"""Checks on the files a command is given, before it opens the KB."""

from __future__ import annotations

from pathlib import Path


def unreadable_delta_input(files: list[str]) -> str | None:
    """Why the first delta input DuckDB would not read; None when all would be read."""
    import duckdb

    with duckdb.connect() as con:
        for f in files:
            if "://" in f or Path(f).is_file():
                continue
            if Path(f).is_dir():
                return f"{f}: is a directory; give its files or a glob such as {f}/*.nt"
            if con.execute("SELECT 1 FROM glob(?) LIMIT 1", [f]).fetchone() is None:
                return f"{f}: no such file or directory (check the paths given to --add / --remove)"
    return None
