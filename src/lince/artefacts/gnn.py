"""Relational SIGN entity embeddings (decoupled, inductive): propagation, model, serving index.

SIGN (Frasca et al., 2020) precomputes ``A_g^k X0`` for relation groups ``g`` and hops ``k`` once, so
training is plain mini-batch MLP learning (no neighbour sampling) and a new entity is embedded from its
neighbours' features alone. Here ``X0`` = [PCA(potion description) | FastRP slice] per entity, the
adjacency of every relation group is row-normalised (mean aggregation, both edge directions), and the
model projects every block separately, concatenates and mixes them into a 128-d L2-normalised ``z``.

* ``build_group_adjacency`` / ``propagate``: scipy CSR per relation group, chunked float16 memmap hops.
* ``SignModel`` (torch, training only) and ``ContextTower`` weights exported as numpy for serving.
* ``GnnIndex``: z (float16 memmap) + the numpy context tower; ``ctx_sim`` features for the ranker.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

import numpy as np
import scipy.sparse as sp

# Wikidata5M relation ids -> group. Everything else is "other" (last group).
GROUPS = ("type", "geo", "org", "sport", "other")
REL_GROUP = {
    **dict.fromkeys(("P31", "P279"), 0),
    **dict.fromkeys(
        (
            "P17",
            "P131",
            "P495",
            "P19",
            "P20",
            "P47",
            "P276",
            "P159",
            "P150",
            "P27",
            "P190",
            "P30",
            "P36",
            "P1376",
            "P937",
            "P740",
            "P291",
            "P610",
            "P206",
            "P205",
            "P421",
        ),
        1,
    ),
    **dict.fromkeys(
        (
            "P54",
            "P118",
            "P463",
            "P102",
            "P69",
            "P108",
            "P127",
            "P749",
            "P355",
            "P1923",
            "P286",
            "P488",
            "P859",
            "P1830",
            "P1448",
            "P112",
            "P169",
            "P3320",
            "P39",
            "P241",
            "P264",
        ),
        2,
    ),
    **dict.fromkeys(
        (
            "P641",
            "P1344",
            "P413",
            "P2094",
            "P1532",
            "P1346",
            "P1350",
            "P1351",
            "P1352",
            "P2522",
            "P3373",
        ),
        3,
    ),
}
OTHER = len(GROUPS) - 1
HOP_DIM = 96  # per-entity feature width used in hop blocks: 64 PCA(description) + 32 FastRP
SELF_DIM = 256 + 64 + len(GROUPS)  # raw potion + FastRP64 + log-degree per group


def rel_group(rel: str) -> int:
    return REL_GROUP.get(rel, OTHER)


def build_group_adjacency(
    h: np.ndarray, t: np.ndarray, g: np.ndarray, n: int, groups: int = len(GROUPS)
) -> list[sp.csr_matrix]:
    """Row-normalised (mean aggregator) symmetric adjacency per group from directed edge arrays."""
    out = []
    for k in range(groups):
        m = g == k
        r = np.concatenate([h[m], t[m]])
        c = np.concatenate([t[m], h[m]])
        a = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(n, n))
        a.data[:] = 1.0  # duplicates summed above -> binary
        deg = np.diff(a.indptr).astype(np.float32)
        a = sp.diags(1.0 / np.maximum(deg, 1)).astype(np.float32) @ a
        out.append(a.tocsr())
    return out


def propagate(a: sp.csr_matrix, x, out, chunk: int = 200_000) -> None:
    """out[:] = a @ x chunk by chunk. ``x`` / ``out`` may be float16 memmaps (gathers only the needed rows)."""
    n = a.shape[0]
    for lo in range(0, n, chunk):
        sub = a[lo : lo + chunk]
        cols, inv = np.unique(sub.indices, return_inverse=True)
        if len(cols) == 0:
            out[lo : lo + chunk] = 0
            continue
        xc = np.asarray(x[cols], dtype=np.float32)
        sub = sp.csr_matrix(
            (sub.data, inv.astype(np.int32), sub.indptr), shape=(sub.shape[0], len(cols))
        )
        out[lo : lo + chunk] = (sub @ xc).astype(out.dtype)


def return_coefficient(a: sp.csr_matrix) -> np.ndarray:
    """c_i = sum_j A_ij A_ji: the share of the 2-hop vector A(AX)_i that is entity i's own X0 row."""
    return np.asarray(a.multiply(a.T).sum(axis=1)).ravel().astype(np.float32)


def block_layout(groups: int = len(GROUPS), hops: int = 2) -> list[tuple[str, int]]:
    """(name, group) of the hop blocks in model input order: g0h1, g0h2, g1h1, ..."""
    return [(f"{GROUPS[g]}_h{k}", g) for g in range(groups) for k in range(1, hops + 1)]


# ----- model (torch; imported lazily so serving needs only numpy) ---------------------------------------


def make_model(
    n_types: int,
    head_sizes: dict[str, int],
    width: int = 128,
    hidden: int = 512,
    dim: int = 128,
    ctx_in: int = 1024,
    dropout: float = 0.1,
    groups: int = len(GROUPS),
    hops: int = 2,
):
    import torch
    from torch import nn

    class SignModel(nn.Module):
        """Per-block linear projections -> concat -> MLP -> z (L2). Block mask zeroes dropped groups."""

        def __init__(self):
            super().__init__()
            self.groups, self.hops, self.dim = groups, hops, dim
            self.proj_self = nn.Linear(SELF_DIM, width)
            self.proj = nn.ModuleList(nn.Linear(HOP_DIM, width) for _ in range(groups * hops))
            self.mlp = nn.Sequential(
                nn.LayerNorm(width * (1 + groups * hops)),
                nn.Linear(width * (1 + groups * hops), hidden),
                nn.GELU(approximate="tanh"),
                nn.Dropout(dropout),
                nn.Linear(hidden, dim),
            )
            self.type_head = nn.Linear(dim, n_types)
            self.heads = nn.ModuleDict({k: nn.Linear(dim, v) for k, v in head_sizes.items()})
            self.ctx = nn.Sequential(
                nn.Linear(ctx_in, hidden),
                nn.GELU(approximate="tanh"),
                nn.Dropout(dropout),
                nn.Linear(hidden, dim),
            )
            self.log_tau = nn.Parameter(torch.tensor(float(np.log(1 / 0.05))))

        def raw(self, xs, hops_x, gmask):
            """xs (B, SELF_DIM); hops_x (B, G*K, HOP_DIM); gmask (B, G) 1 = keep group -> (B, dim) pre-norm."""
            parts = [self.proj_self(xs)]
            keep = gmask.repeat_interleave(self.hops, dim=1)
            for i, p in enumerate(self.proj):
                parts.append(p(hops_x[:, i]) * keep[:, i : i + 1])
            return self.mlp(torch.cat(parts, 1))

        def embed(self, xs, hops_x, gmask):
            u = self.raw(xs, hops_x, gmask)
            return u, torch.nn.functional.normalize(u, dim=-1)

        def context(self, x):
            return torch.nn.functional.normalize(self.ctx(x), dim=-1)

    return SignModel()


def export_context_tower(model, path: Path) -> None:
    w1, b1 = model.ctx[0].weight, model.ctx[0].bias
    w2, b2 = model.ctx[3].weight, model.ctx[3].bias
    np.savez(
        path,
        w1=w1.detach().cpu().numpy().T,
        b1=b1.detach().cpu().numpy(),
        w2=w2.detach().cpu().numpy().T,
        b2=b2.detach().cpu().numpy(),
    )


# ----- serving ---------------------------------------------------------------------------------------


class GnnIndex:
    """z vectors (row = KB entity id, float16, zero row = no embedding) and the numpy context tower."""

    _cache: ClassVar[dict[str, GnnIndex]] = {}

    def __init__(
        self, vectors: np.ndarray, has: np.ndarray, tower: dict[str, np.ndarray], card: dict
    ):
        self.vectors, self.has, self.tower, self.card = vectors, has, tower, card

    @classmethod
    def load(cls, path: str | Path, mmap: bool = True) -> GnnIndex:
        key = str(path)
        if key not in cls._cache:
            p = Path(path)
            z = np.load(p / "tower.npz")
            cls._cache[key] = cls(
                np.load(p / "vectors.npy", mmap_mode="r" if mmap else None),
                np.load(p / "has.npy"),
                {k: z[k].astype(np.float32) for k in z.files},
                json.loads((p / "card.json").read_text()),
            )
        return cls._cache[key]

    def context_vectors(self, x: np.ndarray) -> np.ndarray:
        """(n, 1024) mention features (artefacts.types.encode_mentions) -> (n, dim) L2-normalised."""
        h = x @ self.tower["w1"] + self.tower["b1"]
        h = 0.5 * h * (1.0 + np.tanh(0.7978845608 * (h + 0.044715 * h**3)))  # gelu (tanh form)
        v = h @ self.tower["w2"] + self.tower["b2"]
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def gnn_columns(
    index: GnnIndex,
    ctx: np.ndarray,
    cm: np.ndarray,
    ent: np.ndarray,
    pv: np.ndarray,
    groups,
    n_mentions: int,
) -> dict[str, np.ndarray]:
    """Ranker features for candidate pairs.

    ``ctx`` (n_mentions, dim) context-tower vectors; ``cm`` / ``ent`` the pairs' mention and entity;
    ``pv`` the prior. gnn_sim = ctx . z (-1 if the entity has no vector), gnn_rank / gnn_gap within the
    mention, gnn_coh / gnn_coh_w / gnn_coh_gap = mean over the OTHER mentions of the best similarity of z to
    that mention's candidates (plain / prior-weighted), same recipe as kge_coh."""
    m = len(ent)
    z = np.asarray(index.vectors[ent], dtype=np.float32)
    has = index.has[ent]
    sim = np.where(has, np.einsum("ij,ij->i", ctx[cm], z), -1.0)
    rank = np.zeros(m)
    gap = np.zeros(m)
    for lo, hi in groups:
        v = sim[lo:hi]
        rank[lo:hi] = (v[None, :] > v[:, None]).sum(1)
        gap[lo:hi] = v.max() - v
    coh = np.zeros(m)
    coh_w = np.zeros(m)
    coh_gap = np.zeros(m)
    if n_mentions > 1:
        cos = z @ z.T
        w = np.maximum(pv, 1e-3)
        best = np.full((m, n_mentions), -1.0)
        best_w = np.zeros((m, n_mentions))
        for lo, hi in groups:
            j = cm[lo]
            best[:, j] = cos[:, lo:hi].max(axis=1)
            best_w[:, j] = (cos[:, lo:hi] * w[lo:hi]).max(axis=1)
        own = np.zeros((m, n_mentions), dtype=bool)
        own[np.arange(m), cm] = True
        present = np.zeros(n_mentions, dtype=bool)
        present[np.unique(cm)] = True
        mask = present[None, :] & ~own
        cnt = np.maximum(mask.sum(1), 1)
        coh = np.where(mask, best, 0).sum(1) / cnt
        coh_w = np.where(mask, best_w, 0).sum(1) / cnt
        for lo, hi in groups:
            coh_gap[lo:hi] = coh[lo:hi].max() - coh[lo:hi]
    return {
        "gnn_sim": sim,
        "gnn_rank": rank,
        "gnn_gap": gap,
        "gnn_coh": coh,
        "gnn_coh_w": coh_w,
        "gnn_coh_gap": coh_gap,
    }


GNN_FEATURES = ("gnn_sim", "gnn_rank", "gnn_gap", "gnn_coh", "gnn_coh_w", "gnn_coh_gap")
