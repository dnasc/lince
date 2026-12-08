"""FastRP graph embeddings (Chen et al., 2019) from the KB's CSR graph.

    uv run python scripts/build_fastrp.py data/kb/wd5m.duckdb --dim 128 --out data/kb/kge/fastrp128

E = sum_k w_k * normalise((D^-1 A)^k R), with A the undirected adjacency and R a very sparse
random projection. No training: a few sparse mat-mults. Inductive in spirit: a new entity's
vector can be computed from its neighbours' vectors (mean), so deltas need no retraining.
Writes vectors.npy (float16, row = entity id, L2-normalised), has.npy and card.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from agdistis_ng.adapters import WIKIDATA
from agdistis_ng.kb import KnowledgeBase


def row_normalise(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kb")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--weights", default="1,1,0.5", help="weight per propagation step k=1..K")
    ap.add_argument("--beta", type=float, default=-0.5, help="degree normalisation of R (FastRP)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    kb = KnowledgeBase(args.kb, WIKIDATA, read_only=True)
    a = kb.graph.to_csr().astype(np.float32)
    fp = kb.fingerprint()
    kb.close()
    n = a.shape[0]
    a = ((a + a.T) > 0).astype(np.float32).tocsr()  # undirected, unweighted
    deg = np.asarray(a.sum(axis=1)).ravel()
    p = sp.diags(1.0 / np.maximum(deg, 1)).astype(np.float32) @ a  # random-walk transition
    rng = np.random.default_rng(args.seed)
    # very sparse projection (density 1/sqrt(dim)... use 1/3 like Achlioptas), scaled by degree^beta
    r = rng.choice(np.array([-1.0, 0.0, 1.0], dtype=np.float32), size=(n, args.dim), p=[1 / 6, 2 / 3, 1 / 6])
    r *= np.power(np.maximum(deg, 1), args.beta, dtype=np.float32)[:, None]
    weights = [float(w) for w in args.weights.split(",")]
    emb = np.zeros((n, args.dim), dtype=np.float32)
    cur = r
    del r
    for k, w in enumerate(weights, 1):
        cur = p @ cur  # the previous step's array is freed here
        cur /= np.maximum(np.linalg.norm(cur, axis=1, keepdims=True), 1e-12)  # in place: low peak RAM
        emb += w * cur
        print(f"step {k}: {time.time() - t0:.0f}s", flush=True)
    del cur
    has = deg > 0
    emb = row_normalise(emb)
    emb[~has] = 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "vectors.npy", emb.astype(np.float16))
    np.save(out / "has.npy", has)
    card = {"method": "FastRP", "dim": args.dim, "weights": weights, "beta": args.beta, "seed": args.seed,
            "graph": "undirected, unweighted, from KnowledgeBase.graph (CSR)", "rows": n,
            "with_edges": int(has.sum()), "kb": {"path": args.kb, "fingerprint": fp},
            "seconds": round(time.time() - t0, 1), "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "card.json").write_text(json.dumps(card, indent=1))
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
