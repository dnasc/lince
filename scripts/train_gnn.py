"""Train the multitask relational-SIGN entity embedding (see src/lince/artefacts/gnn.py) and export z.

    uv run python scripts/train_gnn.py --inputs data/kb/gnn/sign1 --data .lince-cache/gnn/data --name sign1 --epochs 4

Tasks (one shared entity tower, per-sample random group dropout so every head is trained for entities whose
own evidence was removed): (a) mention-context -> entity InfoNCE with alias-sharing + in-batch negatives,
(c) 2,000 fine types (multi-label) and (d) country / sport / league heads, each trained only on samples whose
own relation group AND the FastRP self block were dropped (so the target edge is not in the input).
(b) document co-occurrence is skipped: the BLINK Wikipedia rows carry no page id.
Evaluation on 2% held-out anchor rows and 1% held-out entities (their descriptions optionally removed).
Peak RSS is kept below ~3.5 GB: entity features of the training table live in RAM (float16), mention
features are read from disk in contiguous chunks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import torch
import torch.nn.functional as F

from lince.artefacts.gnn import GROUPS, HOP_DIM, export_context_tower, make_model
from lince.artefacts.types import TypeIndex

G = len(GROUPS)
ATTRS = {
    "country": ("P17", 200, 1),
    "sport": ("P641", 60, 3),
    "league": ("P118", 100, 2),
}  # rel, top-K, group


class Store:
    """Entity-table features in RAM (float16) and the corruption modes of the study."""

    def __init__(self, ids: np.ndarray, inp: Path, dense: Path, fastrp: Path, dev):
        pv = np.load(dense / "vectors.npy", mmap_mode="r")
        fr = np.load(fastrp / "vectors.npy", mmap_mode="r")
        ld = np.load(inp / "logdeg.npy", mmap_mode="r")
        self.dev, self.n = dev, len(ids)
        self.xs = np.concatenate([pv[ids], fr[ids], ld[ids]], 1).astype(np.float16)
        self.hx = np.zeros((self.n, G * 2, HOP_DIM), dtype=np.float16)
        for g, name in enumerate(GROUPS):
            for h in (1, 2):
                self.hx[:, g * 2 + h - 1] = np.load(inp / f"hop{h}_{name}.npy", mmap_mode="r")[ids]
        self.ret = np.load(inp / "ret.npy", mmap_mode="r")[ids].astype(np.float32)
        self.desc = np.load(inp / "x0.npy", mmap_mode="r")[ids][:, :64].astype(np.float32)

    def get(self, idx: np.ndarray, drop_g=None, drop_f=None, drop_d=None):
        """Tensors for table rows ``idx``. drop_g (B,G) bool dropped groups, drop_f / drop_d (B,) bool."""
        b = len(idx)
        xs = torch.from_numpy(self.xs[idx].astype(np.float32))
        hx = self.hx[idx].astype(np.float32)
        gm = np.ones((b, G), dtype=np.float32)
        if drop_g is not None:
            gm[drop_g] = 0
        if drop_f is not None:
            xs[torch.from_numpy(drop_f), 256:320] = 0
        if drop_d is not None and drop_d.any():
            d = drop_d
            xs[torch.from_numpy(d), :256] = 0
            for g in range(
                G
            ):  # remove the entity's own description from its 2-hop vector (return paths)
                hx[d, g * 2 + 1, :64] -= self.ret[idx[d], g : g + 1] * self.desc[idx[d]]
        t = lambda a: torch.from_numpy(a).to(self.dev)
        return xs.to(self.dev), t(hx), t(gm)


def attr_targets(ids: np.ndarray, kb: str, triples: str, cache: Path) -> tuple[np.ndarray, dict]:
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["y"], z["sizes"].item()
    kbc = duckdb.connect(kb, read_only=True)
    q = kbc.execute(
        "select id, cast(substr(uri, length('http://www.wikidata.org/entity/') + 2) as bigint) q "
        "from entities where uri like 'http://www.wikidata.org/entity/Q%' order by q"
    ).fetchnumpy()
    kbc.close()
    qs, qi = q["q"], q["id"].astype(np.int64)
    pos_of = {int(e): i for i, e in enumerate(ids)}
    y = np.full((len(ids), len(ATTRS)), -1, dtype=np.int16)
    sizes = {}
    con = duckdb.connect(config={"memory_limit": "2GB"})
    for j, (name, (rel, k, _)) in enumerate(ATTRS.items()):
        r = con.execute(
            f"select cast(substr(h, 2) as bigint) h, cast(substr(t, 2) as bigint) t from read_csv('{triples}', "
            f"delim='\t', header=false, columns={{'h':'VARCHAR','r':'VARCHAR','t':'VARCHAR'}}) "
            f"where r = '{rel}' and h like 'Q%' and t like 'Q%'"
        ).fetchnumpy()
        vals, cnt = np.unique(r["t"], return_counts=True)
        top = vals[np.argsort(-cnt)[:k]]
        cls = {int(v): i for i, v in enumerate(top)}
        i = np.searchsorted(qs, r["h"]).clip(0, len(qs) - 1)
        kb_id = np.where(qs[i] == r["h"], qi[i], -1)
        for e, t in zip(kb_id.tolist(), r["t"].tolist()):
            p = pos_of.get(e)
            if p is not None and y[p, j] < 0 and t in cls:
                y[p, j] = cls[t]
        sizes[name] = len(top)
        print(
            f"attr {name}: {int((y[:, j] >= 0).sum()):,} labelled, {len(top)} classes", flush=True
        )
    np.savez(cache, y=y, sizes=np.array(sizes, dtype=object))
    return y, sizes


class Chunks:
    """Random contiguous row chunks of X_train.npy via pread (no mmap residency)."""

    def __init__(self, path: Path, chunk: int = 128):
        a = np.load(path, mmap_mode="r")
        self.n, self.d, self.off, self.chunk = a.shape[0], a.shape[1], a.offset, chunk
        del a
        self.fd = os.open(path, os.O_RDONLY)

    def read(self, c: int) -> tuple[np.ndarray, int]:
        lo = c * self.chunk
        n = min(self.chunk, self.n - lo)
        buf = os.pread(self.fd, n * self.d * 2, self.off + lo * self.d * 2)
        return np.frombuffer(buf, dtype=np.float16).reshape(n, self.d), lo


def multihot(ti: TypeIndex, ids: np.ndarray) -> np.ndarray:
    return ti.dense(ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="data/kb/gnn/sign1")
    ap.add_argument("--data", default=".lince-cache/gnn/data")
    ap.add_argument("--kb", default="data/kb/wd5m.duckdb")
    ap.add_argument("--triples", default="data/raw/wd5m/triples/*.txt")
    ap.add_argument("--types", default="data/kb/types")
    ap.add_argument("--dense", default="data/kb/dense/potion-base-8M")
    ap.add_argument("--fastrp", default="data/kb/kge/fastrp64")
    ap.add_argument("--name", default="sign1")
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--w-type", type=float, default=1.0)
    ap.add_argument("--w-attr", type=float, default=0.3)
    ap.add_argument("--p-drop", type=float, default=0.5)
    ap.add_argument("--p-desc", type=float, default=0.15)
    ap.add_argument("--negs", type=int, default=3)
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--out", default=None, help="export dir (default data/kb/gnn/<name>)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    data, inp = Path(args.data), Path(args.inputs)
    ids = np.load(data / "entities.npy")
    held = np.load(data / "ent_split.npy").astype(bool)
    store = Store(ids, inp, Path(args.dense), Path(args.fastrp), dev)
    ti = TypeIndex.load(args.types)
    y_attr, sizes = attr_targets(ids, args.kb, args.triples, data / "attrs.npz")
    tr, va, en = (np.load(data / f"{k}.npz") for k in ("train", "val", "ent"))
    chunks = Chunks(data / "X_train.npy")
    xv, xe = np.load(data / "X_val.npy"), np.load(data / "X_ent.npy")
    model = make_model(ti.k, sizes).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    n_steps = int(args.epochs * chunks.n / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=n_steps, pct_start=0.05
    )
    print(
        f"entities {len(ids):,} train rows {chunks.n:,} steps {n_steps} device {dev} setup {time.time() - t0:.0f}s",
        flush=True,
    )
    cand_train = tr["cand"]
    attr_names = list(ATTRS)
    per_batch = args.batch // chunks.chunk
    n_chunks = (chunks.n + chunks.chunk - 1) // chunks.chunk
    order = np.concatenate(
        [rng.permutation(n_chunks) for _ in range(int(np.ceil(args.epochs)) + 1)]
    )
    model.train()
    log = {}
    for step in range(n_steps):
        xb, rows = [], []
        for c in order[step * per_batch : (step + 1) * per_batch]:
            x, lo = chunks.read(int(c))
            xb.append(x)
            rows.append(np.arange(lo, lo + len(x)))
        xb = torch.from_numpy(np.concatenate(xb).astype(np.float32)).to(dev)
        rows = np.concatenate(rows)
        pos = tr["ent"][rows]
        negs = cand_train[rows]
        negs = np.where(negs == pos[:, None], -1, negs)
        negs = np.stack([np.where(negs[:, :], negs, -1)[:, i] for i in range(negs.shape[1])], 1)
        neg_flat = np.concatenate([n[n >= 0][: args.negs] for n in negs])
        u, inv = np.unique(np.concatenate([pos, neg_flat]), return_inverse=True)
        label = inv[: len(pos)]
        nu = len(u)
        dg = rng.random((nu, G)) < args.p_drop
        dg[:, G - 1] = False
        df = rng.random(nu) < args.p_drop
        dd = rng.random(nu) < args.p_desc
        xs, hx, gm = store.get(u, dg, df, dd)
        uu, z = model.embed(xs, hx, gm)
        ctx = model.context(xb)
        logits = ctx @ z.T * model.log_tau.exp().clamp(max=100)
        l_nce = F.cross_entropy(logits, torch.from_numpy(label).to(dev))
        loss = l_nce
        parts = {"nce": l_nce.item()}
        # type head: entities whose type group and FastRP were dropped
        sel = np.flatnonzero(dg[:, 0] & df)
        if len(sel):
            tgt = torch.from_numpy(multihot(ti, ids[u[sel]])).to(dev)
            l = (
                F.binary_cross_entropy_with_logits(model.type_head(uu[sel]), tgt, reduction="none")
                .sum(1)
                .mean()
                / 10
            )
            loss = loss + args.w_type * l
            parts["type"] = l.item()
        for j, name in enumerate(attr_names):
            sel = np.flatnonzero(dg[:, ATTRS[name][2]] & df & (y_attr[u, j] >= 0))
            if len(sel):
                l = F.cross_entropy(
                    model.heads[name](uu[sel]),
                    torch.from_numpy(y_attr[u[sel], j].astype(np.int64)).to(dev),
                )
                loss = loss + args.w_attr * l
                parts[name] = l.item()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        for k, v in parts.items():
            log[k] = 0.98 * log.get(k, v) + 0.02 * v
        if step % 100 == 0 or step == n_steps - 1:
            import resource

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
            print(
                f"step {step}/{n_steps} "
                + " ".join(f"{k} {v:.3f}" for k, v in log.items())
                + f" tau {model.log_tau.exp().item():.1f} rss {rss:.2f}GB {time.time() - t0:.0f}s",
                flush=True,
            )
    metrics = evaluate(
        model, store, ti, ids, held, y_attr, attr_names, (tr, va, en), (xv, xe), dev, rng
    )
    print(json.dumps(metrics, indent=1), flush=True)
    out = Path(args.out or f"data/kb/gnn/{args.name}")
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    export_context_tower(model, out / "tower.npz")
    (out / "metrics.json").write_text(
        json.dumps(
            {"args": vars(args), "metrics": metrics, "train_seconds": round(time.time() - t0, 1)},
            indent=1,
        )
    )
    if not args.no_export:
        export_all(
            model,
            inp,
            Path(args.dense),
            Path(args.fastrp),
            out,
            args,
            metrics,
            time.time() - t0,
            dev,
        )


@torch.no_grad()
def embed_table(model, store: Store, idx: np.ndarray, **mode) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    zs, us = [], []
    for lo in range(0, len(idx), 4096):
        sl = idx[lo : lo + 4096]
        kw = {k: (v(len(sl)) if callable(v) else v) for k, v in mode.items()}
        u, z = model.embed(*store.get(sl, **kw))
        zs.append(z.cpu().numpy())
        us.append(u.cpu().numpy())
    return np.concatenate(zs), np.concatenate(us)


@torch.no_grad()
def evaluate(model, store, ti, ids, held, y_attr, attr_names, splits, xs, dev, rng) -> dict:
    _, va, en = splits
    xv, xe = xs
    model.eval()
    all_idx = np.arange(len(ids))
    z_full, _ = embed_table(model, store, all_idx)
    out: dict = {}
    hidx = np.flatnonzero(held)
    z_nodesc = z_full.copy()
    z_nodesc[hidx], _ = embed_table(model, store, hidx, drop_d=lambda n: np.ones(n, bool))

    def retrieval(split, x, z, tag, rows_mask=None):
        ctx = model.context(torch.from_numpy(x.astype(np.float32)).to(dev)).cpu().numpy()
        cand, prior, gold = split["cand"], split["prior"].astype(np.float32), split["ent"]
        ok = ((cand >= 0).sum(1) >= 2) & (cand == gold[:, None]).any(1)
        if rows_mask is not None:
            ok &= rows_mask
        c = np.maximum(cand[ok], 0)
        sc = np.einsum("nd,nkd->nk", ctx[ok], z[c])
        sc = np.where(cand[ok] >= 0, sc, -9)
        acc = float((c[np.arange(ok.sum()), sc.argmax(1)] == gold[ok]).mean())
        pri = np.where(cand[ok] >= 0, prior[ok], -1)
        acc_p = float((c[np.arange(ok.sum()), pri.argmax(1)] == gold[ok]).mean())
        out[f"retrieval_{tag}"] = {
            "acc": round(acc, 4),
            "prior_acc": round(acc_p, 4),
            "rows": int(ok.sum()),
        }

    retrieval(va, xv, z_full, "val_rows")
    retrieval(en, xe, z_full, "heldout_entities_with_desc")
    retrieval(en, xe, z_nodesc, "heldout_entities_no_desc")

    def heads(idx, **mode):
        _, u = embed_table(model, store, idx, **mode)
        u = torch.from_numpy(u).to(dev)
        with torch.no_grad():
            lt = model.type_head(u).cpu().numpy()
            la = {n: model.heads[n](u).cpu().numpy() for n in attr_names}
        return lt, la

    idx_h = hidx
    modes = {
        "masked": {"drop_f": lambda m: np.ones(m, bool)},
        "masked_nodesc": {
            "drop_f": lambda m: np.ones(m, bool),
            "drop_d": lambda m: np.ones(m, bool),
        },
    }
    for mname, base in modes.items():
        # type: drop the type group; P@1 / R@5 against the closure types
        mode = dict(base, drop_g=lambda m: np.eye(G, dtype=bool)[np.zeros(m, int)])
        lt, _ = heads(idx_h, **mode)
        hit1 = hit5 = cnt = 0
        for r, e in enumerate(idx_h):
            t = ti.types(int(ids[e]))
            if len(t) == 0:
                continue
            top = np.argsort(-lt[r])[:5]
            hit1 += int(top[0] in t)
            hit5 += int(len(set(top.tolist()) & set(t.tolist())) > 0)
            cnt += 1
        out[f"type_{mname}"] = {
            "P@1": round(hit1 / cnt, 4),
            "hit@5": round(hit5 / cnt, 4),
            "entities": cnt,
        }
        for j, name in enumerate(attr_names):
            g = ATTRS[name][2]
            lab = y_attr[idx_h, j] >= 0
            if lab.sum() == 0:
                continue
            sel = idx_h[lab]
            mode = dict(base, drop_g=lambda m, g=g: np.eye(G, dtype=bool)[np.full(m, g)])
            _, la = heads(sel, **mode)
            pred = la[name].argmax(1)
            maj = np.bincount(y_attr[y_attr[:, j] >= 0, j]).argmax()
            out[f"attr_{name}_{mname}"] = {
                "acc": round(float((pred == y_attr[sel, j]).mean()), 4),
                "majority": round(float((y_attr[sel, j] == maj).mean()), 4),
                "entities": int(lab.sum()),
            }
    # type baseline: most frequent types
    return out


@torch.no_grad()
def export_all(
    model, inp: Path, dense: Path, fastrp: Path, out: Path, args, metrics, secs, dev
) -> None:
    model.eval()
    pv = np.load(dense / "vectors.npy", mmap_mode="r")
    has_d = np.load(dense / "has.npy")
    fr = np.load(fastrp / "vectors.npy", mmap_mode="r")
    ld = np.load(inp / "logdeg.npy", mmap_mode="r")
    hops = [[np.load(inp / f"hop{h}_{name}.npy", mmap_mode="r") for h in (1, 2)] for name in GROUPS]
    n = pv.shape[0]
    z = np.lib.format.open_memmap(out / "vectors.npy", "w+", np.float16, (n, model.dim))
    has = np.zeros(n, dtype=bool)
    gm = torch.ones(1, G, device=dev)
    for lo in range(0, n, 50_000):
        hi = min(n, lo + 50_000)
        f = np.zeros((hi - lo, fr.shape[1]), dtype=np.float16)
        fc = fr[lo:hi]
        f[: len(fc)] = fc
        xs = torch.from_numpy(np.concatenate([pv[lo:hi], f, ld[lo:hi]], 1).astype(np.float32)).to(
            dev
        )
        hx = np.stack([hops[g][h][lo:hi] for g in range(G) for h in (0, 1)], 1).astype(np.float32)
        _, v = model.embed(xs, torch.from_numpy(hx).to(dev), gm.expand(hi - lo, G))
        has[lo:hi] = has_d[lo:hi] | (np.asarray(ld[lo:hi]).sum(1) > 0)
        z[lo:hi] = (v.cpu().numpy() * has[lo:hi, None]).astype(np.float16)
    z.flush()
    np.save(out / "has.npy", has)
    kb_card = json.loads(Path(fastrp / "card.json").read_text()).get("kb")
    card = {
        "method": "relational SIGN, multitask (context InfoNCE + types + attributes)",
        "dim": model.dim,
        "rows": n,
        "encoder": "minishlab/potion-base-8M",
        "window": 150,
        "groups": GROUPS,
        "hops": 2,
        "x0": "PCA64(potion-base-8M) | FastRP64[:32]",
        "inputs": str(inp),
        "kb": kb_card,
        "metrics": metrics,
        "train_args": vars(args),
        "tower_sha256": hashlib.sha256((out / "tower.npz").read_bytes()).hexdigest(),
        "seconds_total": round(secs, 1),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / "card.json").write_text(json.dumps(card, indent=1))
    print("exported", out, flush=True)


if __name__ == "__main__":
    main()
