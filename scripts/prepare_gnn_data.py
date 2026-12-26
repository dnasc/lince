"""Anchor data for the GNN context tower: alias candidates per Wikipedia link, train / eval splits.

    uv run python scripts/prepare_gnn_data.py --out .lince-cache/gnn/data --wiki-lmdb data/raw/refined/wikipedia_data/qcode_to_wiki.lmdb

Reuses the mention features of scripts/prepare_typer_data.py (.lince-cache/typer/X.npy: potion embeddings of window,
surface, left, right; ent.npy KB id per row) and recovers each row's surface by replaying that script's
filter on the same parquet files (checked against ent.npy). Alias-sharing candidates come from data/kb/pem.parquet
(lower-cased surface -> entities by p(e|m)). Entities are split 1% held out (inductive eval); of the rest 2% of
the rows are validation. At most ``--cap`` rows per entity are used for training.
Writes: X_train.npy (f16 [N,1024]), train.npz / val.npz / ent.npz (ent index, candidate index [*,K], prior) and
entities.npy (KB id of every row of the entity table; index = position), ent_split.npy (0 train, 1 held out).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from prepare_typer_data import title_map

from lince.artefacts.types import TypeIndex


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="data/kb/wd5m.duckdb")
    ap.add_argument("--wiki-lmdb", required=True)
    ap.add_argument("--typer-data", default=".lince-cache/typer")
    ap.add_argument("--types", default="data/kb/types")
    ap.add_argument("--pem", default="data/kb/pem.parquet")
    ap.add_argument("--out", default=".lince-cache/gnn/data")
    ap.add_argument("--cap", type=int, default=3)
    ap.add_argument("--cands", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(args.typer_data) / "meta.json").read_text())
    idx = TypeIndex.load(args.types)
    tm = title_map(
        args.kb, args.wiki_lmdb, "http://www.wikidata.org/entity/", np.diff(idx.indptr) > 0
    )
    maxper = meta["max_per_entity"]
    seen: Counter = Counter()
    surf, ents = [], []
    for f in meta["files"]:
        for batch in pq.ParquetFile(f).iter_batches(
            batch_size=20000, columns=["meta", "label_title"]
        ):
            for r in batch.to_pylist():
                e = tm.get(r["label_title"])
                if e is None or seen[e] >= maxper or not r["meta"]["mention"]:
                    continue
                seen[e] += 1
                surf.append(r["meta"]["mention"])
                ents.append(e)
    ent_all = np.load(Path(args.typer_data) / "ent.npy")
    assert len(ents) == len(ent_all) and (np.array(ents) == ent_all).all(), (
        "replay does not match typer data"
    )
    print(f"replayed {len(surf):,} rows {time.time() - t0:.0f}s", flush=True)
    del tm

    rng = np.random.default_rng(args.seed)
    uniq = np.unique(ent_all)
    held = set(rng.choice(uniq, max(1, len(uniq) // 100), replace=False).tolist())
    is_held = np.array([e in held for e in ent_all.tolist()])
    # per-entity cap (training rows), first occurrences
    cnt: Counter = Counter()
    keep = np.zeros(len(ent_all), dtype=bool)
    for i, e in enumerate(ent_all.tolist()):
        if cnt[e] < args.cap if not is_held[i] else cnt[e] < 10:
            keep[i] = True
            cnt[e] += 1
    val = keep & ~is_held & (rng.random(len(ent_all)) < 0.02)
    train = keep & ~is_held & ~val
    entx = keep & is_held
    sel = np.flatnonzero(keep)
    ent_ids = np.unique(ent_all[sel])  # entity table rows (KB ids, sorted)
    np.save(out / "entities.npy", ent_ids)
    np.save(out / "ent_split.npy", np.array([e in held for e in ent_ids.tolist()], dtype=np.int8))
    print(
        f"rows: train {train.sum():,} val {val.sum():,} heldout-entity {entx.sum():,}; entities {len(ent_ids):,}",
        flush=True,
    )

    # alias candidates from pem
    con = duckdb.connect(config={"memory_limit": "2GB", "threads": "4"})
    kbc = duckdb.connect(args.kb, read_only=True)
    q = kbc.execute(
        "select id, cast(substr(uri, length('http://www.wikidata.org/entity/') + 2) as bigint) q "
        "from entities where uri like 'http://www.wikidata.org/entity/Q%' order by q"
    ).fetchnumpy()
    kbc.close()
    qs, qid_ids = q["q"], q["id"].astype(np.int64)
    ms = sorted({surf[i].lower() for i in sel})
    import pyarrow as pa

    con.register("mt", pa.table({"mention": ms}))
    res = con.execute(
        f"select p.mention, cast(substr(p.qid, 2) as bigint) q, p.p from read_parquet('{args.pem}') p "
        f"semi join mt on p.mention = mt.mention"
    ).fetchnumpy()
    print(f"pem rows {len(res['q']):,} {time.time() - t0:.0f}s", flush=True)
    eid = np.searchsorted(qs, res["q"]).clip(0, len(qs) - 1)
    kb_id = np.where(qs[eid] == res["q"], qid_ids[eid], -1)
    pos = np.searchsorted(ent_ids, kb_id).clip(0, len(ent_ids) - 1)
    tab = np.where(
        (kb_id >= 0) & (ent_ids[pos] == kb_id), pos, -1
    )  # index in the entity table or -1
    order = np.lexsort((-res["p"], res["mention"]))
    mention = res["mention"][order]
    tab, pp = tab[order], res["p"][order].astype(np.float16)
    first = {}
    starts = np.flatnonzero(np.r_[True, mention[1:] != mention[:-1]])
    ends = np.r_[starts[1:], len(mention)]
    for s, e in zip(starts, ends):
        first[mention[s]] = (s, e)
    k = args.cands

    def cand_arrays(rows):
        c = np.full((len(rows), k), -1, dtype=np.int32)
        p = np.zeros((len(rows), k), dtype=np.float16)
        for r, i in enumerate(rows):
            se = first.get(surf[i].lower())
            if se:
                t, w = tab[se[0] : se[1]], pp[se[0] : se[1]]
                m = t >= 0
                t, w = t[m][:k], w[m][:k]
                c[r, : len(t)], p[r, : len(t)] = t, w
        return c, p

    ent_index = lambda rows: np.searchsorted(ent_ids, ent_all[rows]).astype(np.int32)
    X = np.load(Path(args.typer_data) / "X.npy", mmap_mode="r")
    for name, mask in (("train", train), ("val", val), ("ent", entx)):
        rows = np.flatnonzero(mask)
        c, p = cand_arrays(rows)
        np.savez(out / f"{name}.npz", ent=ent_index(rows), cand=c, prior=p, rows=rows)
        if name == "train":
            xo = np.lib.format.open_memmap(
                out / "X_train.npy", "w+", np.float16, (len(rows), X.shape[1])
            )
            for lo in range(0, len(rows), 100_000):
                xo[lo : lo + 100_000] = X[rows[lo : lo + 100_000]]
            xo.flush()
        else:
            np.save(out / f"X_{name}.npy", X[rows])
        print(
            f"{name}: {len(rows):,} rows, with >=1 alias cand in table {(c >= 0).any(1).mean():.2f}, "
            f"gold in cands {(c == ent_index(rows)[:, None]).any(1).mean():.2f} {time.time() - t0:.0f}s",
            flush=True,
        )
    (out / "card.json").write_text(
        json.dumps(
            {
                "cap": args.cap,
                "cands": k,
                "typer_data": meta,
                "seconds": round(time.time() - t0, 1),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
