"""Train the mention typer (one-hidden-layer MLP over static embeddings) on Wikipedia links.

    uv run python scripts/train_typer.py .lince-cache/typer --types data/kb/types \
        --out data/kb/types/typer

X.npy / ent.npy come from scripts/prepare_typer_data.py. Target = multi-hot over the type vocabulary
of the linked entity. AIDA is never trained on: its testa gold entities are only used for the report
(precision of the top-k predicted types against the gold entity's types).
Exports weights.npz (w1 b1 w2 b2, float32; forward = sigmoid(relu(x w1 + b1) w2 + b2)) and card.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import torch

from lince.artefacts.types import MentionTyper, TypeIndex, encode_mentions
from lince.corpus.aida import read_aida
from lince.index.dense import encoder


def targets(idx: TypeIndex, ents: np.ndarray) -> np.ndarray:
    """(len(ents), K) float32 multi-hot, vectorised over the CSR."""
    lo, hi = idx.indptr[ents], idx.indptr[ents + 1]
    n = hi - lo
    rows = np.repeat(np.arange(len(ents)), n)
    offs = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    cols = idx.indices[np.repeat(lo, n) + offs]
    out = np.zeros((len(ents), idx.k), dtype=np.float32)
    out[rows, cols] = 1.0
    return out


def topk_report(prob: np.ndarray, y: np.ndarray, prior: np.ndarray) -> dict:
    """Precision@k of the predicted types, and the same for a context-free frequency baseline."""
    out = {}
    order = np.argsort(-prob, axis=1)[:, :20]
    border = np.argsort(-prior)[:20]
    for k in (1, 5, 10):
        hit = np.take_along_axis(y, order[:, :k], 1).mean()
        base = y[:, border[:k]].mean()
        out[f"p@{k}"] = round(float(hit), 4)
        out[f"prior_p@{k}"] = round(float(base), 4)
    # share of the entity's types found in the top 20
    ntypes = np.maximum(y.sum(1), 1)
    out["r@20_of_min(20,|T|)"] = round(
        float((np.take_along_axis(y, order, 1).sum(1) / np.minimum(ntypes, 20)).mean()), 4
    )
    return out


def aida_gold(
    kb: str, split: str, idx: TypeIndex, enc, model: MentionTyper, prior: np.ndarray
) -> dict:
    docs = read_aida(split)
    gold = {m.gold for d in docs for m in d.mentions if m.gold}
    con = duckdb.connect(kb, read_only=True)
    ids = dict(
        con.execute(
            "select uri, id from entities where uri in (select unnest(?))", [list(gold)]
        ).fetchall()
    )
    items, ents = [], []
    for d in docs:
        for m in d.mentions:
            e = ids.get(m.gold)
            if e is not None and len(idx.types(e)):
                items.append((d.text, m.start, m.end))
                ents.append(e)
    ents = np.array(ents)
    prob = np.vstack(
        [
            model.predict(encode_mentions(enc, items[i : i + 4000]))
            for i in range(0, len(items), 4000)
        ]
    )
    return {"mentions": len(items), **topk_report(prob, targets(idx, ents), prior)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--types", default="data/kb/types")
    ap.add_argument("--kb", default="data/kb/wd5m.duckdb")
    ap.add_argument("--out", default="data/kb/types/typer")
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--heldout", type=float, default=0.02)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    idx = TypeIndex.load(args.types)
    X = np.load(Path(args.data) / "X.npy", mmap_mode="r")
    ent = np.load(Path(args.data) / "ent.npy")
    meta = json.loads((Path(args.data) / "meta.json").read_text())
    n = len(ent)
    perm = rng.permutation(n)
    n_val = int(n * args.heldout)
    va, tr = np.sort(perm[:n_val]), perm[n_val:]
    prior = np.zeros(idx.k)
    for s in range(0, len(tr), 200_000):
        prior += targets(idx, ent[tr[s : s + 200_000]]).sum(0)
    prior /= len(tr)
    dev = torch.device(args.device)
    d_in = X.shape[1]
    net = torch.nn.Sequential(
        torch.nn.Linear(d_in, args.hidden),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.1),
        torch.nn.Linear(args.hidden, idx.k),
    ).to(dev)
    with torch.no_grad():  # start from the label prior
        net[3].bias.copy_(
            torch.tensor(
                np.log(np.clip(prior, 1e-4, 1 - 1e-4) / (1 - np.clip(prior, 1e-4, 1 - 1e-4))),
                dtype=torch.float32,
            )
        )
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(tr) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=steps, pct_start=0.05
    )
    lossf = torch.nn.BCEWithLogitsLoss()
    step = 0
    for ep in range(args.epochs):
        net.train()
        order = rng.permutation(tr)
        tot = 0.0
        for b in range(len(order) // args.batch):
            ix = np.sort(order[b * args.batch : (b + 1) * args.batch])
            xb = torch.from_numpy(np.asarray(X[ix], dtype=np.float32)).to(dev)
            yb = torch.from_numpy(targets(idx, ent[ix])).to(dev)
            loss = lossf(net(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            tot += float(loss)
            if b % 100 == 0:
                print(
                    f"ep {ep} batch {b} loss {tot / (b + 1):.5f} {time.time() - t0:.0f}s",
                    flush=True,
                )
        net.eval()
        with torch.no_grad():
            xv = torch.from_numpy(np.asarray(X[va][:50000], dtype=np.float32)).to(dev)
            vl = float(lossf(net(xv), torch.from_numpy(targets(idx, ent[va][:50000])).to(dev)))
        print(
            f"epoch {ep}: train {tot / (len(order) // args.batch):.5f} held-out {vl:.5f}",
            flush=True,
        )
    net.eval()
    w = {
        "w1": net[0].weight.detach().cpu().numpy().T,
        "b1": net[0].bias.detach().cpu().numpy(),
        "w2": net[3].weight.detach().cpu().numpy().T,
        "b2": net[3].bias.detach().cpu().numpy(),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "weights.npz", **{k: v.astype(np.float32) for k, v in w.items()})
    model = MentionTyper(w["w1"], w["b1"], w["w2"], w["b2"], {})
    prob = np.vstack(
        [
            model.predict(np.asarray(X[va[i : i + 20000]], dtype=np.float32))
            for i in range(0, len(va), 20000)
        ]
    )
    held = topk_report(prob, targets(idx, ent[va]), prior)
    print("held-out links:", held)
    enc = encoder(meta["encoder"])
    a = aida_gold(args.kb, "testa", idx, enc, model, prior)
    print("AIDA testa gold (no training on AIDA):", a)
    card = {
        "encoder": meta["encoder"],
        "window": 150,
        "near_words": 6,
        "inputs": "window, surface, near-left, near-right "
        "embeddings (each L2-normalised, concatenated)",
        "dim_in": d_in,
        "hidden": args.hidden,
        "types": idx.k,
        "activation": "relu then sigmoid",
        "train_examples": len(tr),
        "heldout_examples": len(va),
        "data": meta,
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "heldout_links": held,
        "aida_testa_gold": a,
        "types_card": json.loads((Path(args.types) / "card.json").read_text())["created"],
        "weights_sha256": hashlib.sha256((out / "weights.npz").read_bytes()).hexdigest(),
        "seconds": round(time.time() - t0, 1),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / "card.json").write_text(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
