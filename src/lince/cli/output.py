"""What the commands print: one summary line by default, the full report behind ``--json``."""

from __future__ import annotations

import json
import sys
from collections import Counter

_STATUSES = ("built", "skipped", "disabled", "unavailable")


def print_json(obj) -> None:
    print(json.dumps(obj, indent=1, ensure_ascii=False, default=str))


def log(*args, **kwargs) -> None:
    print(*args, file=sys.stderr, flush=True, **kwargs)


def report(obj: dict, line: str, as_json: bool) -> None:
    if as_json:
        print_json(obj)
    else:
        print(f"{line} (--json: full report)")


def build_line(obj: dict) -> str:
    counts = Counter(s["status"] for s in obj["steps"])
    steps = ", ".join(f"{counts[s]} {s}" for s in _STATUSES if counts[s])
    ready = [p for p, state in obj["profiles"].items() if state == "ready"]
    return f"project in {obj['project']}: {steps}; ready profiles: {', '.join(ready) or 'none'}"
