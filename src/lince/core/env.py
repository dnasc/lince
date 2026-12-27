"""Configuration read from ``LINCE_*`` environment variables, typed.

Each group of variables is its own class and is read when it is used, never at import, so a bad
value only fails the command that needs it, with ``EnvError`` naming the variable.
``serve --workers N`` passes its resolved options to the uvicorn workers through ``WorkerEnv``
(``serving.api.app_from_env``). ``LINCE_NO_RUST`` stays a plain ``os.environ`` read in
``index.memindex``: it is an import-time switch that tests use to force the Python path.
"""

from __future__ import annotations

import functools
import os
from typing import Annotated, Any, Literal

from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError

_PREFIX = "LINCE_"


class EnvError(ValueError):
    pass


class _Env(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix=_PREFIX, frozen=True, extra="ignore", env_ignore_empty=True
    )


class ThreadsEnv(_Env):
    predict_threads: int = -1  # CatBoost prediction threads; -1 = all cores


class MmapEnv(_Env):
    mmap: bool = False  # memory-map the index and dense vectors instead of loading them


class AnnotationEnv(_Env):
    """Annotation request limits and batch execution settings."""

    max_mentions: Annotated[int, Field(ge=1)] = 160
    max_request_bytes: Annotated[int, Field(ge=1)] = 16 * 1024 * 1024
    # parsing at the cap: 0.57 s and +55 MiB peak RSS (decisions.md 2026-12-14, NIF route)
    nif_max_bytes: Annotated[int, Field(ge=1)] = 2 * 1024 * 1024
    batch_max_docs: Annotated[int, Field(ge=1)] = 256  # documents per request; more answers 413
    batch_max_chars: Annotated[int, Field(ge=1)] = (
        1_000_000  # characters per request (a batch: all texts together); more: 413
    )
    batch_threads: Annotated[int, Field(ge=0)] = 0  # documents linked in parallel; 0 = all cores
    batch_engine: Literal["auto", "rust", "python"] = "auto"  # auto: Rust when the profile allows

    def threads(self) -> int:
        return self.batch_threads or os.cpu_count() or 1


class WorkerEnv(MmapEnv):
    kb: str | None = None  # DuckDB file
    wikidata: bool = False  # the KB uses the Wikidata5M layout
    project: str | None = None  # project directory (instead of kb)
    profile: str = "fast"  # project profile
    settings: dict[str, Any] = {}  # JSON of Settings fields (overrides with a project)
    writable: bool = False  # enable /kb/delta
    model_dir: str | None = None  # local model2vec directory (Rust batch engine, dense stage)
    model_card: str | None = None  # standalone ranker sidecar
    allow_kb_mismatch: bool = False  # serve the card on a KB with another fingerprint
    card_root: str | None = None  # where the card's relative artefact paths start


def read[E: _Env](cls: type[E]) -> E:
    """``cls`` from the environment; a bad value raises ``EnvError`` naming the variable."""
    try:
        return cls()
    except ValidationError as exc:
        e = exc.errors()[0]
        raise EnvError(
            f"{_PREFIX}{str(e['loc'][0]).upper()}: {e['msg']}, got {e['input']!r}"
        ) from None
    except SettingsError as exc:  # LINCE_SETTINGS, the only JSON field, does not parse
        raise EnvError(f"{_PREFIX}SETTINGS: not valid JSON ({exc})") from None


@functools.cache
def predict_threads() -> int:
    return read(ThreadsEnv).predict_threads
