"""Compare two ``synth_scale.py prior --keep-prior`` outputs (#187): prior.parquet and the pem table.

    uv run python bench/prior_parity.py .tmp/prior-before .tmp/prior-after

Rows match on (normalised mention key, URI) and (key, entity id); counts and p must agree to a
relative 1e-12 (the sums run in another order). A representative mention may differ only where
two surfaces of a key tie on their summed count; those keys are counted, not failed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb

from lince.kb.schema import KEY_SQL

TOL = 1e-12


def compare(a: Path, b: Path) -> dict:
    con = duckdb.connect()
    key = KEY_SQL.format(col="mention")
    for name, d in (("a", a), ("b", b)):
        con.execute(
            f"CREATE VIEW {name}_prior AS SELECT {key} AS key, mention, qid, count "  # noqa: S608 (our paths)
            f"FROM read_parquet('{(d / 'prior.parquet').as_posix()}')"
        )
        con.execute(
            f"CREATE VIEW {name}_pem AS SELECT * FROM read_parquet('{(d / 'pem.parquet').as_posix()}')"
        )  # noqa: S608 (our paths)

    def one(sql: str) -> int:
        return int(con.execute(sql).fetchall()[0][0])

    out = {
        "prior_rows": [one("SELECT count(*) FROM a_prior"), one("SELECT count(*) FROM b_prior")],
        "pem_rows": [one("SELECT count(*) FROM a_pem"), one("SELECT count(*) FROM b_pem")],
        "prior_unmatched": one(
            "SELECT count(*) FROM a_prior FULL JOIN b_prior USING (key, qid) "
            "WHERE a_prior.count IS NULL OR b_prior.count IS NULL"
        ),
        "prior_count_diff": one(
            "SELECT count(*) FROM a_prior JOIN b_prior USING (key, qid) "
            f"WHERE abs(a_prior.count - b_prior.count) > {TOL} * greatest(abs(a_prior.count), 1e-300)"
        ),
        "keys_with_other_mention": one(
            "SELECT count(DISTINCT key) FROM a_prior JOIN b_prior USING (key, qid) "
            "WHERE a_prior.mention <> b_prior.mention"
        ),
        "pem_unmatched": one(
            "SELECT count(*) FROM a_pem FULL JOIN b_pem USING (key, entity) "
            "WHERE a_pem.p IS NULL OR b_pem.p IS NULL"
        ),
        "pem_diff": one(
            "SELECT count(*) FROM a_pem JOIN b_pem USING (key, entity) "
            f"WHERE abs(a_pem.p - b_pem.p) > {TOL} * a_pem.p "
            f"OR abs(a_pem.count - b_pem.count) > {TOL} * a_pem.count"
        ),
        "pem_max_rel_diff_p": con.execute(
            "SELECT max(abs(a_pem.p - b_pem.p) / a_pem.p) FROM a_pem JOIN b_pem USING (key, entity)"
        ).fetchall()[0][0],
    }
    out["equal"] = (
        out["prior_rows"][0] == out["prior_rows"][1]
        and out["pem_rows"][0] == out["pem_rows"][1]
        and not (
            out["prior_unmatched"]
            or out["prior_count_diff"]
            or out["pem_unmatched"]
            or out["pem_diff"]
        )
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    args = ap.parse_args()
    out = compare(args.a, args.b)
    print(json.dumps(out, indent=1))
    return 0 if out["equal"] else 1


if __name__ == "__main__":
    sys.exit(main())
