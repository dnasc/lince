"""In-KB accuracy of a ranker's scores over a cached feature table (GERBIL D2KB view)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from lince.features import cache as featcache
from lince.features.cache import Table


def _mention_bounds(tab: Table):
    g = np.asarray(tab.groups)
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    return starts, np.r_[starts[1:], len(g)]


def score_accuracy(tab: Table, score) -> dict:
    """In-KB accuracy of the top-scored candidate per mention; mentions without candidates count wrong."""
    if not len(tab.y):
        return {"n": tab.n_inkb, "correct": 0, "acc": 0.0, "recall": 0.0}
    starts, ends = _mention_bounds(tab)
    bounds = list(zip(starts, ends, strict=True))
    correct = sum(int(tab.y[lo + int(np.argmax(score[lo:hi]))]) for lo, hi in bounds)
    found = sum(int(tab.y[lo:hi].any()) for lo, hi in bounds)
    n = max(1, tab.n_inkb)
    return {"n": tab.n_inkb, "correct": correct, "acc": correct / n, "recall": found / n}


def table_accuracy(model, tab: Table, columns) -> dict:
    if not len(tab.y):
        return score_accuracy(tab, [])
    return score_accuracy(tab, model.predict(tab.select(columns), prediction_type="RawFormulaVal"))


def score_accuracy_given_gold(tab: Table, score) -> float:
    """Accuracy over mentions whose gold is among the candidates (the early-stopping view of train_ranker)."""
    starts, ends = _mention_bounds(tab)
    has = ok = 0
    for lo, hi in zip(starts, ends, strict=True):
        if tab.y[lo:hi].any():
            has += 1
            ok += int(tab.y[lo + int(np.argmax(score[lo:hi]))])
    return ok / max(1, has)


def mention_accuracy_given_gold(model, tab: Table, columns) -> float:
    return score_accuracy_given_gold(
        tab, model.predict(tab.select(columns), prediction_type="RawFormulaVal")
    )


@dataclass
class GroupTables:
    """The feature tables of one extraction group: ``train`` fits, ``select`` (with tag dropout)
    early-stops, ``evals`` are scored (the select split with the tags as given, then the report
    splits)."""

    train: Table
    select: Table
    evals: dict[str, Table]
    extra: dict[str, Table] = field(default_factory=dict)  # ``extra_train`` corpora

    def ids(self) -> list:
        return [
            _tab_id(self.train),
            _tab_id(self.select),
            {k: _tab_id(t) for k, t in self.evals.items()},
        ]

    def train_with(self, extra: tuple[str, ...]) -> Table:
        """The train table with the rows of the ``extra`` corpora appended."""
        return concat_tables([self.train, *(self.extra[s] for s in extra)]) if extra else self.train

    def extra_ids(self, extra: tuple[str, ...]) -> list:
        return [[s, _tab_id(self.extra[s])] for s in extra]


def concat_tables(tabs: list[Table]) -> Table:
    """Rows of several tables of the same columns, as one table (document ids must not collide)."""
    first = tabs[0]
    if any(t.columns != first.columns for t in tabs):
        raise ValueError("concat_tables: the tables have different columns")
    docs = [{k[0] for k in t.keys} for t in tabs]
    if sum(map(len, docs)) != len(set().union(*docs)):
        raise ValueError("concat_tables: a document id appears in more than one table")
    segs, off = [], 0
    for t in tabs:
        segs += [(lo + off, hi + off, pairs) for lo, hi, pairs in t.segs]
        off += len(t.y)
    return Table(
        np.concatenate([t.X for t in tabs]),
        np.concatenate([t.y for t in tabs]),
        [g for t in tabs for g in t.groups],
        [k for t in tabs for k in t.keys],
        segs,
        first.columns,
        sum(t.n_inkb for t in tabs),
        sum(t.n_mentions for t in tabs),
        {**first.meta, "concat": [t.meta["key"] for t in tabs]},
    )


def _tab_id(t: Table) -> str:
    parts = [t.meta["key"], t.meta["group_fps"]]
    return featcache.sha1_hex(json.dumps(parts, sort_keys=True, default=str))[:12]
