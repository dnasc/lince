"""Neural candidate scorer over the cached stage-2 tables.

arch=mlp   : per-candidate MLP (features [+ entity embeddings]) -> score, softmax over the mention's candidates.
arch=attn  : same token encoder, then a small transformer over ALL candidate tokens of the document
             (attention can learn coherence); same-mention tokens get a learned attention bias per head.

    python nn.py --arch mlp --feats D --seeds 0,1,2
    python nn.py --arch attn --feats local --emb gnn,desc --seeds 0,1
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from common import CATEGORICAL, MAIN, accuracy, feats, load_split, select
from torch import nn

torch.set_num_threads(4)
EMB = {
    "gnn": ("data/kb/gnn/sign1/vectors.npy", 128),
    "desc": ("data/kb/dense/potion-base-8M/vectors.npy", 256),
}


class Data:
    """One split as per-document tensors."""

    def __init__(self, d: dict, cols: list[str], stats, emb_tables: dict | None):
        self.d = d
        x = select(d, cols)
        cat_ix = [i for i, c in enumerate(cols) if c in CATEGORICAL]
        num_ix = [i for i, c in enumerate(cols) if c not in CATEGORICAL]
        xn = x[:, num_ix].copy()
        xn = np.sign(xn) * np.log1p(np.abs(xn))  # tame heavy tails (counts, ranks)
        if stats is None:
            stats = (xn.mean(0), xn.std(0) + 1e-6)
        self.stats = stats
        xn = (xn - stats[0]) / stats[1]
        oh = [
            np.eye(CATEGORICAL[cols[i]], dtype=np.float32)[
                x[:, i].astype(int).clip(0, CATEGORICAL[cols[i]] - 1)
            ]
            for i in cat_ix
        ]
        self.x = torch.tensor(np.concatenate([xn.astype(np.float32)] + oh, axis=1))
        self.y = torch.tensor(d["y"], dtype=torch.float32)
        self.emb = {}
        if emb_tables:
            for k, (uniq, tab) in emb_tables.items():
                self.emb[k] = torch.tensor(tab[np.searchsorted(uniq, d["ent"])].astype(np.float32))
        doc = d["doc"]
        bounds = np.flatnonzero(np.r_[True, doc[1:] != doc[:-1], True])
        self.docs = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
        # local mention id within doc
        m = d["mention"]
        self.mloc = torch.tensor(np.concatenate([m[lo:hi] - m[lo] for lo, hi in self.docs]))
        self.mention = torch.tensor(m)

    def n_batches(self, tok_budget: int) -> int:
        return len(self._chunks(tok_budget))

    def batches(self, tok_budget: int, shuffle: bool, rng: np.random.Generator):
        chunks = self._chunks(tok_budget)
        if shuffle:
            rng.shuffle(chunks)
        for ch in chunks:
            yield ch, self.collate(ch)

    def _chunks(self, tok_budget: int):
        order = sorted(range(len(self.docs)), key=lambda i: self.docs[i][1] - self.docs[i][0])
        chunks, cur, cur_max = [], [], 0
        for i in order:  # length-bucketed batches under a padded-token budget
            n = self.docs[i][1] - self.docs[i][0]
            if cur and max(cur_max, n) * (len(cur) + 1) > tok_budget:
                chunks.append(cur)
                cur, cur_max = [], 0
            cur.append(i)
            cur_max = max(cur_max, n)
        if cur:
            chunks.append(cur)
        return chunks

    def collate(self, ch):
        T = max(self.docs[i][1] - self.docs[i][0] for i in ch)
        B = len(ch)
        x = torch.zeros(B, T, self.x.shape[1])
        y = torch.zeros(B, T)
        ml = torch.full((B, T), -1, dtype=torch.long)
        pad = torch.ones(B, T, dtype=torch.bool)
        embs = {k: torch.zeros(B, T, v.shape[1]) for k, v in self.emb.items()}
        for b, i in enumerate(ch):
            lo, hi = self.docs[i]
            n = hi - lo
            x[b, :n] = self.x[lo:hi]
            y[b, :n] = self.y[lo:hi]
            ml[b, :n] = self.mloc[lo:hi]
            pad[b, :n] = False
            for k, v in self.emb.items():
                embs[k][b, :n] = v[lo:hi]
        return x, y, ml, pad, embs


class Block(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d)
        )
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.same = nn.Parameter(torch.zeros(h))  # bias for tokens of the same mention
        self.drop = nn.Dropout(drop)

    def forward(self, x, pad, same):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        bias = same[:, None].float() * self.same.view(1, -1, 1, 1)
        bias = bias.masked_fill(pad[:, None, None, :], float("-inf"))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.ff(self.n2(x)))


class Scorer(nn.Module):
    def __init__(self, n_in, emb_dims: dict, arch, d=128, layers=2, heads=4, drop=0.1):
        super().__init__()
        self.arch = arch
        self.proj = nn.ModuleDict({k: nn.Linear(v, d) for k, v in emb_dims.items()})
        self.inp = nn.Sequential(
            nn.Linear(n_in, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d)
        )
        self.skip = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        if arch == "attn":
            self.blocks = nn.ModuleList(Block(d, heads, drop) for _ in range(layers))
            self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.edrop = nn.Dropout(drop)

    def forward(self, x, ml, pad, embs):
        h = self.inp(x)
        for k, p in self.proj.items():
            h = h + p(self.edrop(embs[k]))
        s = self.skip(h).squeeze(-1)
        if self.arch == "attn":
            same = (ml[:, :, None] == ml[:, None, :]) & (ml[:, :, None] >= 0)
            for b in self.blocks:
                h = b(h, pad, same)
            s = s + self.out(h).squeeze(-1)
        return s.masked_fill(pad, -1e9)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def mention_loss(s, y, ml):
    """Softmax CE over each mention's candidates; mentions without the gold among candidates are skipped."""
    B, _T = s.shape
    M = int(ml.max()) + 1
    flat = (torch.arange(B)[:, None] * M + ml).clamp(min=0)
    valid = ml >= 0
    mx = torch.full((B * M,), -1e9).scatter_reduce(0, flat[valid], s[valid].detach(), "amax")
    e = torch.zeros(B * M).index_add(0, flat[valid], torch.exp(s[valid] - mx[flat[valid]]))
    lse = mx + torch.log(e.clamp(min=1e-20))
    gold = torch.zeros(B * M).index_add(0, flat[valid], (s * y)[valid])
    has = torch.zeros(B * M).index_add(0, flat[valid], y[valid]) > 0
    return ((lse - gold)[has]).mean()


def predict(model, data: Data):
    model.eval()
    out = np.zeros(len(data.y), dtype=np.float32)
    with torch.no_grad():
        for ch, (x, _y, ml, pad, embs) in data.batches(20000, False, None):
            s = model(x, ml, pad, embs)
            for b, i in enumerate(ch):
                lo, hi = data.docs[i]
                out[lo:hi] = s[b, : hi - lo].numpy()
    return out


def emb_tables(splits, names):
    if not names:
        return None
    uniq = np.unique(np.concatenate([s["ent"] for s in splits]))
    return {k: (uniq, np.asarray(np.load(MAIN / EMB[k][0], mmap_mode="r")[uniq])) for k in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mlp")
    ap.add_argument("--feats", default="D")
    ap.add_argument("--emb", default="")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--budget", type=int, default=6000)
    ap.add_argument(
        "--cosine", action="store_true", help="one-cycle LR, fixed epochs, keep the LAST epoch"
    )
    ap.add_argument("--tag", default="")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    cols = feats(a.feats)
    names = [e for e in a.emb.split(",") if e]
    raw = {s: load_split(s) for s in ("train", "testa", "testb")}
    tabs = emb_tables(list(raw.values()), names)
    tr = Data(raw["train"], cols, None, tabs)
    va, te = (Data(raw[s], cols, tr.stats, tabs) for s in ("testa", "testb"))
    emb_dims = {k: EMB[k][1] for k in names}
    res = []
    for seed in (int(s) for s in a.seeds.split(",")):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = Scorer(tr.x.shape[1], emb_dims, a.arch, a.d, a.layers, drop=a.drop)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
        best, best_state, bad, t0 = -1, None, 0, time.time()
        sched = (
            torch.optim.lr_scheduler.OneCycleLR(
                opt, a.lr, total_steps=a.epochs * tr.n_batches(a.budget), pct_start=0.1
            )
            if a.cosine
            else None
        )
        for ep in range(a.epochs):
            model.train()
            tot = n = 0
            for _ch, (x, y, ml, pad, embs) in tr.batches(a.budget, True, rng):
                loss = mention_loss(model(x, ml, pad, embs), y, ml)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if sched and sched.last_epoch < sched.total_steps - 1:
                    sched.step()
                tot += loss.item()
                n += 1
            acc = accuracy(raw["testa"], predict(model, va))
            print(
                f"seed {seed} ep {ep} loss {tot / n:.4f} testa {acc:.4f} ({time.time() - t0:.0f}s)",
                flush=True,
            )
            if a.cosine:
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                continue
            if acc > best:
                best, bad = acc, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    break
        model.load_state_dict(best_state)
        sa = accuracy(raw["testa"], predict(model, va))
        sb = accuracy(raw["testb"], predict(model, te))
        # latency: forward over testb docs one at a time
        model.eval()
        t = time.perf_counter()
        with torch.no_grad():
            for i in range(len(te.docs)):
                x, y, ml, pad, embs = te.collate([i])
                model(x, ml, pad, embs)
        ms = (time.perf_counter() - t) / len(te.docs) * 1e3
        r = {
            "tag": a.tag,
            "arch": a.arch,
            "feats": a.feats,
            "emb": a.emb,
            "seed": seed,
            "testa": round(sa, 4),
            "testb": round(sb, 4),
            "params": model.n_params(),
            "ms_per_doc_cpu": round(ms, 2),
            "epochs": ep + 1,
        }
        print("RESULT", json.dumps(r), flush=True)
        res.append(r)
    if a.json:
        with open(a.json, "a") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
