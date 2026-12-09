"""Shared data loading, feature groups and evaluation for the neural-ranker spike."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

MAIN = Path("/Users/daniel/Documents/projects/data-ml/lince")
SPIKE = Path(__file__).resolve().parents[2] / "data" / "spike"
NAMES = json.loads((SPIKE / "feature_names.json").read_text())
D_CARD = json.loads((MAIN / "data/kb/ranker_combo_D_s0.cbm.json").read_text())
D_FEATS = D_CARD["features"]  # 52 columns of config D

# collective = depends on the other mentions' candidates (coherence / graph / team-share)
COLLECTIVE = [
    "coherence",
    "hits_auth",
    "local_pagerank",
    "coherence_gap",
    "kge_coh",
    "kge_coh_w",
    "kge_gap",
    "gnn_coh",
    "gnn_coh_w",
    "gnn_coh_gap",
    "ppr",
    "ppr_gap",
    "mention_team_share",
    "doc_sportiness",
    "type_coh",
    "type_coh_gap",
    "type_coh_top",
    "mw_coh",
    "mw_coh_w",
    "mw_gap",
]
CATEGORICAL = {"entity_coarse": 5, "mention_tag": 5}


def feats(name: str) -> list[str]:
    if name == "D":
        return list(D_FEATS)
    if name == "local":  # D without every collective feature
        return [f for f in D_FEATS if f not in COLLECTIVE]
    raise KeyError(name)


def load_split(split: str) -> dict:
    """dict(X (n,60) float32, y, mention (global mention id per row), doc, ent, mi, n_inkb)."""
    if split == "train":
        x, y, _g, _k, segs = pickle.loads(
            (MAIN / ".tmp/featcache/train_0a8308cf0dbb5865.pkl").read_bytes()
        )
        n = json.loads((SPIKE / "train_n_inkb.json").read_text())
    else:
        x, y, _g, _k, segs, n = pickle.loads((SPIKE / f"{split}.pkl").read_bytes())
    ent = np.zeros(len(y), dtype=np.int64)
    mi = np.zeros(len(y), dtype=np.int64)
    doc = np.zeros(len(y), dtype=np.int64)
    for d, (lo, hi, pairs) in enumerate(segs):
        ent[lo:hi] = [e for _, e in pairs]
        mi[lo:hi] = [m for m, _ in pairs]
        doc[lo:hi] = d
    key = doc * 10_000 + mi
    mention = np.cumsum(np.r_[0, (key[1:] != key[:-1]).astype(np.int64)])
    return {
        "X": x.astype(np.float32),
        "y": np.asarray(y),
        "mention": mention,
        "doc": doc,
        "ent": ent,
        "mi": mi,
        "n_inkb": n,
    }


def select(d: dict, names: list[str]) -> np.ndarray:
    return d["X"][:, [NAMES.index(f) for f in names]]


def accuracy(d: dict, score: np.ndarray) -> float:
    """In-KB accuracy as bench/combo_eval.py: argmax per mention, gold absent from candidates is a miss."""
    m, y = d["mention"], d["y"]
    order = np.lexsort((-score, m))
    first = np.r_[True, m[order][1:] != m[order][:-1]]
    return float(y[order][first].sum() / d["n_inkb"])


def upper_bound(d: dict) -> float:
    return float(len(set(d["mention"][d["y"] == 1])) / d["n_inkb"])
