"""SIGN inputs: relation-group adjacency, X0 and precomputed hops A_g X0, A_g^2 X0 (float16 memmaps).

    uv run --no-sync python scripts/build_gnn_inputs.py data/kb/wd5m.duckdb --out data/kb/gnn/sign1

X0 (hop width 96) = [PCA64(potion description, unit norm) | FastRP64[:32] (unit norm)], zero rows without the
source. Edges come from the raw Wikidata5M triples (the KB CSR has no relation ids and no P31), mapped to KB
ids by Q number. Writes x0.npy, hop{1,2}_<group>.npy, logdeg.npy (log1p group degree), ret.npy (2-hop
return coefficient per group, to remove an entity's own description for inductive evaluation), pca.npz, card.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np

from lince.gnn import (
    GROUPS,
    HOP_DIM,
    build_group_adjacency,
    propagate,
    rel_group,
    return_coefficient,
)


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kb")
    ap.add_argument("--triples", default="data/raw/wd5m/triples/*.txt")
    ap.add_argument("--dense", default="data/kb/dense/potion-base-8M")
    ap.add_argument("--fastrp", default="data/kb/kge/fastrp64")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=200_000)
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(args.kb, read_only=True, config={"memory_limit": "2GB"})
    ent = con.execute(
        "select id, cast(substr(uri, length('http://www.wikidata.org/entity/') + 2) as bigint) q "
        "from entities where uri like 'http://www.wikidata.org/entity/Q%' order by q"
    ).fetchnumpy()
    qs, ids = ent["q"], ent["id"].astype(np.int64)
    n = int(con.execute("select max(id) + 1 from entities").fetchone()[0])
    n = max(
        n, np.load(Path(args.dense) / "vectors.npy", mmap_mode="r").shape[0]
    )  # dense rows = ids + 1
    con.close()
    con = duckdb.connect(config={"memory_limit": "2GB"})
    tr = con.execute(
        f"select cast(substr(h, 2) as bigint) h, r, cast(substr(t, 2) as bigint) t "
        f"from read_csv('{args.triples}', delim='\t', header=false, columns={{'h':'VARCHAR','r':'VARCHAR','t':'VARCHAR'}}) "
        f"where h like 'Q%' and t like 'Q%'"
    ).fetchnumpy()
    con.close()

    def to_id(q):
        i = np.searchsorted(qs, q)
        i = np.minimum(i, len(qs) - 1)
        return np.where(qs[i] == q, ids[i], -1)

    h, t = to_id(tr["h"]), to_id(tr["t"])
    rels, rinv = np.unique(tr["r"], return_inverse=True)
    g = np.array([rel_group(r) for r in rels], dtype=np.int8)[rinv]
    ok = (h >= 0) & (t >= 0) & (h != t)
    h, t, g = h[ok].astype(np.int32), t[ok].astype(np.int32), g[ok]
    del tr, rinv
    print(
        f"edges {len(h):,} of which per group {np.bincount(g, minlength=len(GROUPS)).tolist()} {time.time() - t0:.0f}s",
        flush=True,
    )
    adj = build_group_adjacency(h, t, g, n)
    del h, t, g
    logdeg = np.stack([np.log1p(np.diff(a.indptr)) for a in adj], 1).astype(np.float16)
    np.save(out / "logdeg.npy", logdeg)
    np.save(out / "ret.npy", np.stack([return_coefficient(a) for a in adj], 1))
    print(f"adjacency built {time.time() - t0:.0f}s", flush=True)

    # X0: PCA of the description vectors + a slice of FastRP
    pv = np.load(Path(args.dense) / "vectors.npy", mmap_mode="r")
    has = np.load(Path(args.dense) / "has.npy")
    fr = np.load(Path(args.fastrp) / "vectors.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    samp = np.sort(rng.choice(np.flatnonzero(has), 200_000, replace=False))
    xs = np.asarray(pv[samp], dtype=np.float32)
    mean = xs.mean(0)
    _, _, vt = np.linalg.svd(xs - mean, full_matrices=False)
    comp = vt[:64].T.astype(np.float32)
    np.savez(out / "pca.npz", mean=mean, comp=comp)
    x0 = np.lib.format.open_memmap(out / "x0.npy", "w+", np.float16, (n, HOP_DIM))
    for lo in range(0, n, args.chunk):
        d = np.asarray(pv[lo : lo + args.chunk], dtype=np.float32)
        hv = has[lo : lo + args.chunk]
        p = unit((d - mean) @ comp) * hv[:, None]
        f = np.zeros((len(d), 32), dtype=np.float32)
        fc = np.asarray(fr[lo : lo + args.chunk, :32], dtype=np.float32)  # fastrp has one row fewer
        f[: len(fc)] = unit(fc)
        x0[lo : lo + args.chunk] = np.hstack([p, f]).astype(np.float16)
    x0.flush()
    print(f"x0 {time.time() - t0:.0f}s", flush=True)
    for k, name in enumerate(GROUPS):
        prev = x0
        for hop in (1, 2):
            o = np.lib.format.open_memmap(
                out / f"hop{hop}_{name}.npy", "w+", np.float16, (n, HOP_DIM)
            )
            propagate(adj[k], prev, o, args.chunk)
            o.flush()
            prev = o
        print(f"group {name}: {time.time() - t0:.0f}s", flush=True)
    card = {
        "method": "SIGN inputs",
        "groups": GROUPS,
        "hops": 2,
        "hop_dim": HOP_DIM,
        "rows": n,
        "x0": "PCA64(potion unit) | FastRP64[:32] unit",
        "normalisation": "row-normalised, undirected",
        "seconds": round(time.time() - t0, 1),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / "inputs.json").write_text(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
