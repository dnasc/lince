"""FastRP graph embeddings (Chen et al., 2019) from the KB's CSR graph.

    uv run python scripts/build_fastrp.py data/kb/wd5m.duckdb --dim 128 --out data/kb/kge/fastrp128

E = sum_k w_k * normalise((D^-1 A)^k R), with A the undirected adjacency and R a very sparse
random projection. No training: a few sparse mat-mults. Thin wrapper around
``lince.artefacts.build.build_fastrp``. Writes vectors.npy (float16, row = entity id, L2-normalised),
has.npy and card.json.
"""

from __future__ import annotations

import argparse
import json

from lince.artefacts.build import build_fastrp
from lince.kb.adapters import WIKIDATA
from lince.kb.store import Config, KnowledgeBase


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kb")
    ap.add_argument(
        "--wikidata",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="KB uses Wikidata namespaces (default); --no-wikidata for dbpedia-style defaults",
    )
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--weights", default="1,1,0.5", help="weight per propagation step k=1..K")
    ap.add_argument("--beta", type=float, default=-0.5, help="degree normalisation of R (FastRP)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    kb = KnowledgeBase(args.kb, WIKIDATA if args.wikidata else Config(), read_only=True)
    card = build_fastrp(
        kb,
        args.out,
        args.dim,
        [float(w) for w in args.weights.split(",")],
        args.beta,
        args.seed,
        log=lambda m: print(m, flush=True),
    )
    kb.close()
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
