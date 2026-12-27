"""Base for the typed config files: frozen, unknown keys rejected, errors that name key and file.

Numbers keep the type they were written with: ``Int`` takes only ints and ``Number`` an int or a
float as given, so ``1`` never becomes ``1.0`` in a hash or a run identity. Validating with
``context={"stored": True}`` (a config written by an earlier version) relaxes that to ordinary
coercion.
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, ValidationError, ValidationInfo


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _exact(*kinds: type, name: str):
    def check(v: Any, info: ValidationInfo) -> Any:
        if (info.context or {}).get("stored"):
            return v
        if isinstance(v, bool) or not isinstance(v, kinds):
            raise ValueError(f"expected {name}, got {v!r}")
        return v

    return BeforeValidator(check)


Int = Annotated[int, _exact(int, name="an integer")]
Number = Annotated[int | float, _exact(int, float, name="a number")]


def describe(exc: ValidationError, source: str) -> str:
    """One line per error: ``source: dotted.key: message``."""
    lines = []
    for e in exc.errors():
        loc = ".".join(str(p) for p in e["loc"]) or "(top level)"
        if e["type"] == "extra_forbidden":
            msg = "unknown key"
        elif e["type"] == "value_error":
            msg = str(e.get("ctx", {}).get("error", e["msg"]))
        else:
            msg = e["msg"]
        lines.append(f"{source}: {loc}: {msg}")
    return "\n".join(lines)
