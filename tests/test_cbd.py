"""BM25 over concise bounded descriptions (artefacts/cbd.py) on hand-built bags."""

from __future__ import annotations

import numpy as np
import pytest

from lince.artefacts.cbd import K1, B, CbdIndex, cbd_columns, query_counts
from lince.index.memindex import duck_hash


def test_query_leaves_out_the_mentions_own_surface_and_counts_each_surface_once():
    vocab, q, own = query_counts(["Paris", "France", "Paris", "Le Monde", "x"])
    assert vocab == ["paris", "france", "le", "monde"]
    col = {t: i for i, t in enumerate(vocab)}
    assert q[0, col["paris"]] == 0 and q[0, col["france"]] == 1 and q[0, col["monde"]] == 1
    assert (q[0] == q[2]).all() and own[0] == own[2]
    assert q[1, col["paris"]] == 1 and q[1, col["france"]] == 0
    assert q[4].sum() == 4  # "x" has no token of two letters: every other surface is its query


def _index(bags: list[dict[str, int]]) -> CbdIndex:
    words = sorted({w for b in bags for w in b})
    h = duck_hash(words)
    order = np.argsort(h)
    vocab = h[order]
    tid = {words[j]: i for i, j in enumerate(order)}
    df = np.array([sum(words[j] in b for b in bags) for j in order], dtype=np.float64)
    idf = np.log1p((len(bags) - df + 0.5) / (df + 0.5)).astype(np.float32)
    tok = np.array([tid[w] for b in bags for w in b], dtype=np.int32)
    tf = np.array([c for b in bags for c in b.values()], dtype=np.uint8)
    indptr = np.cumsum([0, *map(len, bags)]).astype(np.int64)
    dl = np.array([sum(b.values()) for b in bags], dtype=np.float32)
    card = {"bm25": {"k1": K1, "b": B, "avgdl": float(dl.mean())}}
    return CbdIndex(vocab, idf, indptr, tok, tf, dl, card)


def test_weights_are_bm25_and_zero_for_unknown_tokens():
    idx = _index([{"france": 2, "capital": 1}, {"texas": 1, "city": 1}, {}])
    tids = idx.token_ids(["france", "nowhere", "texas"])
    assert tids[1] == -1 and (tids[[0, 2]] >= 0).all()
    w = idx.weights(np.array([0, 1, 2]), tids)
    avgdl = idx.card["bm25"]["avgdl"]
    idf = float(idx.idf[tids[0]])
    expect = idf * 2 * (K1 + 1) / (2 + K1 * (1 - B + B * 3 / avgdl))
    assert w[0, 0] == pytest.approx(expect)
    assert w[0, 2] == 0 and w[1, 0] == 0 and w[1, 2] > 0
    assert (w[:, 1] == 0).all() and (w[2] == 0).all()
    assert (idx.weights(np.array([0]), np.array([-1])) == 0).all()


def test_columns_rank_candidates_by_the_other_mentions():
    idx = _index([{"france": 1}, {"texas": 1}, {"paris": 3}])
    cm = np.array([0, 0, 1])
    ent = np.array([0, 1, 2])
    cols = cbd_columns(idx, ["Paris", "France"], cm, ent, [(0, 2), (2, 3)])
    assert cols["cbd_bm25"][0] > 0 and cols["cbd_bm25"][1] == 0
    assert cols["cbd_rank"].tolist() == [0, 1, 0]
    assert cols["cbd_gap"][1] == pytest.approx(cols["cbd_bm25"][0])
    assert cols["cbd_bm25"][2] > 0  # the query of "France" is "paris"
    none = cbd_columns(idx, ["x"], np.array([0]), np.array([0]), [(0, 1)])
    assert none["cbd_bm25"].tolist() == [0.0]
