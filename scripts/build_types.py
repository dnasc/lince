"""Build the entity type vocabulary and per-entity multi-hot (data/kb/types/).

    uv run --no-sync python scripts/build_types.py data/kb/wd5m.duckdb \
        .tmp/refined-data/wikipedia_data/subclasses.lmdb --out data/kb/types

P31 (instance of) comes from the KB ``types`` table; P279 (subclass of) parents come from an LMDB
``Q-id -> ["Q-parent", ...]`` map (ReFinED's Wikidata subclass dump, since the Wikidata5M triples
carry no P279 edges). Writes vocab.json, indptr.npy, indices.npy (CSR over KB entity ids) and card.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import duckdb
import numpy as np

from lince.adapters import WIKIDATA
from lince.etypes import GENERIC, ancestor_closure, build_vocab
from lince.kb import KnowledgeBase


def read_parents(lmdb_path: str, classes: set[str], hops: int) -> dict[str, list[str]]:
    """P279 parents for ``classes`` and, transitively, their ancestors."""
    import lmdb

    env = lmdb.open(lmdb_path, readonly=True, lock=False, subdir=False)
    parents: dict[str, list[str]] = {}
    frontier = set(classes)
    with env.begin() as txn:
        for _ in range(hops):
            nxt: set[str] = set()
            for c in frontier:
                v = txn.get(c.encode())
                ps = json.loads(v) if v else []
                parents[c] = ps
                nxt.update(p for p in ps if p not in parents)
            frontier = nxt
    return parents


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kb")
    ap.add_argument("subclasses_lmdb")
    ap.add_argument("--out", default="data/kb/types")
    ap.add_argument("--size", type=int, default=1500)
    ap.add_argument("--min-count", type=int, default=200)
    ap.add_argument("--max-frac", type=float, default=0.35)
    ap.add_argument("--hops", type=int, default=4)
    args = ap.parse_args()
    gc.disable()  # millions of small containers: the cyclic collector would dominate
    t0 = time.time()
    kb = KnowledgeBase(args.kb, WIKIDATA, read_only=True)
    n, fp = kb.n_entities(), kb.fingerprint()
    kb.close()
    con = duckdb.connect(args.kb, read_only=True)
    pre = WIKIDATA.node_type
    rows = con.execute("select entity, replace(type, ?, '') from types", [pre]).fetchall()
    classes = {c for _, c in rows}
    parents = read_parents(args.subclasses_lmdb, classes, args.hops)
    closure = ancestor_closure(parents, classes, args.hops)
    vocab, indptr, indices = build_vocab(rows, closure, n, args.size, args.min_count, args.max_frac)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = {}
    try:
        labels = {
            k: v
            for k, v in json.loads(
                Path(".tmp/refined-data/wikipedia_data/class_to_label.json").read_text()
            ).items()
        }
    except OSError:
        pass
    (out / "vocab.json").write_text(json.dumps(vocab))
    np.save(out / "indptr.npy", indptr)
    np.save(out / "indices.npy", indices)
    typed = int((np.diff(indptr) > 0).sum())
    card = {
        "vocab": len(vocab),
        "entities": n + 1,
        "entities_with_types": typed,
        "mean_types": round(float(indices.size / max(1, typed)), 2),
        "source": {"P31": "KB types table (Wikidata5M rdf:type)", "P279": args.subclasses_lmdb},
        "hops": args.hops,
        "min_count": args.min_count,
        "max_frac": args.max_frac,
        "generic_dropped": sorted(GENERIC),
        "p31_classes": len(classes),
        "kb": {"path": args.kb, "fingerprint": fp},
        "top_labels": [labels.get(c, c) for c in vocab[:40]],
        "seconds": round(time.time() - t0, 1),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / "card.json").write_text(json.dumps(card, indent=1))
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
