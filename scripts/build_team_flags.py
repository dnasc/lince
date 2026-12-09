"""Flag entities whose description says they are a sports team/club (aligned with KB entity ids).

    uv run --no-sync python scripts/build_team_flags.py data/kb/wd5m.duckdb data/kb/descriptions.parquet \
        --out data/kb/team

Writes flags.npy (uint8, row = entity id, 1 = team) and card.json. The rule is a regex over the
first 200 characters of the description, so it needs no types and is cheap to port.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np

from lince.adapters import WIKIDATA
from lince.kb import KnowledgeBase

SPORT = (
    "football|soccer|cricket|rugby|baseball|basketball|hockey|handball|volleyball|polo|futsal|"
    "lacrosse|netball|hurling|gaelic|curling"
)
PATTERN = (
    rf"(({SPORT})[a-z ,\-]{{0,40}}(team|club|franchise|squad))|"
    r"((national|professional|amateur)[a-z ,\-]{0,30}(team|franchise))|(sports? (team|club))"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kb")
    ap.add_argument("descriptions")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    kb = KnowledgeBase(args.kb, WIKIDATA, read_only=True)
    n, fp = kb.n_entities(), kb.fingerprint()
    kb.close()
    con = duckdb.connect()
    con.execute(f"ATTACH '{args.kb}' AS kb (READ_ONLY)")
    ids = (
        con.sql(f"""
        SELECT e.id FROM read_parquet('{args.descriptions}') d
        JOIN kb.entities e ON e.uri = '{WIKIDATA.node_type}' || d.qid
        WHERE regexp_matches(lower(left(d.text, 200)), '{PATTERN}')""")
        .to_arrow_table()["id"]
        .to_numpy()
    )
    flags = np.zeros(n + 1, dtype=np.uint8)
    flags[ids] = 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "flags.npy", flags)
    card = {
        "rule": PATTERN,
        "text": "lower(first 200 chars of description)",
        "teams": int(flags.sum()),
        "rows": n + 1,
        "kb": {"path": args.kb, "fingerprint": fp},
        "seconds": round(time.time() - t0, 1),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / "card.json").write_text(json.dumps(card, indent=1))
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
