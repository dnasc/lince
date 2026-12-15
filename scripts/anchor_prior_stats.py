"""Top-prior share and gold-entity overlap of cached feature tables (docs/spikes/2026-12-14-anchor-training.md).

    .venv/bin/python -I scripts/anchor_prior_stats.py \
        train=.tmp/featcache/train_9adc1a97d6462428.pkl \
        testa=.tmp/featcache/testa_e413b66c679a20de.pkl \
        testb=.tmp/featcache/testb_edc14a790d7942fc.pkl \
        anchors_18k=.tmp/featcache/anchors_18000.jsonl_9d53578b7db59d18.pkl \
        anchors_180k=.tmp/featcache/anchors_180000.jsonl_6e33555b53569461.pkl

Each argument is ``name=path`` of a ``FeatureStore`` entry (``.tmp/featcache``, written by
``lince experiment``); no KB is opened. Per table, over mentions that have candidates: how many
have the gold among the candidates (a row with ``y == 1``), and among those, how many have the gold
as the candidate with the highest ``prior`` column (first row on ties). Then, for ``testa`` and
``testb``, how many of their gold entities (of mentions that have candidates) are also gold in each
other table.
"""

from __future__ import annotations

import pickle
import sys

import numpy as np


def stats(path: str) -> tuple[int, int, int, set[str]]:
    with open(path, "rb") as fh:
        d = pickle.load(fh)  # noqa: S301 (a feature-cache entry this repo wrote)
    cols = list(d["columns"])
    prior, y = d["X"][:, cols.index("prior")], np.asarray(d["y"])
    g = np.asarray(d["groups"])
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ends = np.r_[starts[1:], len(g)]
    has = top = 0
    for lo, hi in zip(starts, ends, strict=True):
        if y[lo:hi].any():
            has += 1
            top += int(y[lo + int(np.argmax(prior[lo:hi]))])
    return len(starts), has, top, {k[2] for k in d["keys"] if k[2]}


def main(args: list[str]) -> None:
    golds = {}
    for arg in args:
        name, _, path = arg.partition("=")
        n, has, top, golds[name] = stats(path)
        print(
            f"{name}: {n} mentions with candidates, gold among candidates {has}, "
            f"gold = top prior {top} ({100 * top / has:.1f}% of {has})"
        )
    for t in ("testa", "testb"):
        for other in (o for o in golds if o not in ("testa", "testb")):
            both = golds[t] & golds[other]
            print(
                f"{t}: {len(both)} of {len(golds[t])} gold entities also gold in {other} "
                f"({100 * len(both) / len(golds[t]):.1f}%)"
            )


if __name__ == "__main__":
    main(sys.argv[1:])
