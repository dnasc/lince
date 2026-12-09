"""Base for the typed config files: frozen, unknown keys rejected, errors that name key and file."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, ValidationError


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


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
