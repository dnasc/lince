"""Configuration read from ``LINCE_*`` environment variables, typed.

``serve --workers N`` passes its resolved options to the uvicorn workers this way
(``serving.api.app_from_env``); ``LINCE_PREDICT_THREADS`` and ``LINCE_MMAP`` also work on their own.
``LINCE_NO_RUST`` stays a plain ``os.environ`` read in ``index.memindex``: it is an import-time
kill switch for tests, read before anything else is configured.
"""

from __future__ import annotations

from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict


class Env(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LINCE_", frozen=True, extra="ignore", env_ignore_empty=True
    )

    predict_threads: int = -1  # CatBoost prediction threads; -1 = all cores
    mmap: bool = False  # memory-map the index and dense vectors instead of loading them
    kb: str | None = None  # worker: DuckDB file
    wikidata: bool = False  # worker: the KB uses the Wikidata5M layout
    project: str | None = None  # worker: project directory (instead of kb)
    profile: str = "fast"  # worker: project profile
    settings: dict[str, Any] = {}  # worker: JSON of Settings fields (overrides with a project)
    writable: bool = False  # worker: enable /kb/delta


def env() -> Env:
    return Env()
