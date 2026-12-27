"""Flag entities whose description says they are a sports team/club (aligned with KB entity ids).

    uv run python scripts/build_team_flags.py data/kb/wd5m.duckdb data/kb/descriptions.parquet \
        --out data/kb/team

Writes flags.npy (uint8, row = entity id, 1 = team) and card.json. The rule is a regex over the
first 200 characters of the description, so it needs no types and is cheap to port.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lince.artefacts.build import build_team_flags
from lince.kb.adapters import WIKIDATA
from lince.kb.store import KnowledgeBase


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kb")
    ap.add_argument("descriptions")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    kb = KnowledgeBase(args.kb, WIKIDATA, read_only=True)
    try:
        card = build_team_flags(kb, args.descriptions, args.out, key="qid")
    finally:
        kb.close()
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
