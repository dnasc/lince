"""The in-memory index must answer exactly like the SQL reference, before and after deltas."""

import itertools
import random

import pytest

from lince.index import memindex
from lince.kb.store import ALT, LABEL, KnowledgeBase
from tests.test_kb import ALT as ALT_P
from tests.test_kb import BASE, TYPE, O, R, nt
from tests.test_kb import LABEL as LABEL_P

WORDS = ["Berlin", "Paris", "New", "York", "Hampshire", "Saint", "Louis", "River", "Lake", "City"]


def make_kb(tmp_path, n=300, seed=0):
    rng = random.Random(seed)
    triples = list(BASE)
    for i in range(n):
        e = R + f"E{i}"
        name = " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 3)))
        triples.append((e, LABEL_P, "@" + name))
        if rng.random() < 0.5:
            triples.append((e, ALT_P, "@" + rng.choice(WORDS)))
        if rng.random() < 0.3:
            triples.append((e, TYPE, O + rng.choice(["Place", "Person", "Film"])))
        if rng.random() < 0.1:
            triples.append((e, O + "wikiPageRedirects", R + f"E{rng.randrange(n)}"))
        if rng.random() < 0.05:
            triples.append((e, O + "wikiPageDisambiguates", R + f"E{rng.randrange(n)}"))
        triples.append((e, O + "rel", R + f"E{rng.randrange(n)}"))
    f = tmp_path / "base.nt"
    f.write_text(nt(triples), encoding="utf-8")
    kb = KnowledgeBase(tmp_path / "kb.duckdb")
    kb.ingest([f])
    return kb, triples, rng


def compare(kb, queries, n_ent):
    idx = kb.index
    for kind in (LABEL, ALT):
        assert idx.search_exact(queries, kind) == kb._sql_search_exact(queries, kind)
        a = idx.search_tokens(queries, kind, length_window=0.3)
        b = kb._sql_search_tokens(queries, kind, length_window=0.3)
        assert [sorted(x) for x in a] == [sorted(x) for x in b]
        a = idx.search_tokens(queries, kind)
        b = kb._sql_search_tokens(queries, kind)
        assert [sorted(x) for x in a] == [sorted(x) for x in b]
    ids = list(range(n_ent))
    assert idx.entity_facts(ids) == kb._sql_entity_facts(ids)
    assert idx.uris(ids) == kb._sql_uris(ids)


def test_memindex_matches_sql_through_deltas(tmp_path):
    kb, triples, rng = make_kb(tmp_path)
    kb.load_index()
    queries = WORDS + [
        "New York",
        "Saint Louis City",
        "berlin",
        "Berlin, New Hampshire",
        "Nowhere",
        "???",
    ]
    compare(kb, queries, kb.n_entities())
    for step in range(4):
        rem = rng.sample([t for t in triples if t[1] != O + "rel"], 25)
        add = [
            (R + f"N{step}_{i}", LABEL_P, "@" + " ".join(rng.sample(WORDS, 2))) for i in range(15)
        ]
        add += [(R + f"N{step}_{i}", TYPE, O + "Place") for i in range(5)]
        add += [(R + f"E{rng.randrange(300)}", O + "wikiPageRedirects", R + f"N{step}_0")]
        add += rem[:3]  # re-add some removed rows in the next file
        (tmp_path / "rem.nt").write_text(nt(rem), encoding="utf-8")
        (tmp_path / "add.nt").write_text(nt(add), encoding="utf-8")
        kb.apply_delta(added=[tmp_path / "add.nt"], removed=[tmp_path / "rem.nt"])
        triples = [t for t in triples if t not in rem] + add
        compare(kb, queries + [f"N{step}_0"], kb.n_entities())
        overlaid = kb.index
        assert overlaid is not None
        kb._state = (kb.graph, overlaid.merged())  # folded into flat arrays: same answers
        assert not kb._index.overlay.labels  # type: ignore[union-attr]
        compare(kb, queries + [f"N{step}_0"], kb.n_entities())
        kb._state = (kb.graph, overlaid)
    kb.compact()  # rebuilds the snapshot; overlay empty again
    assert not kb.index.overlay.labels
    compare(kb, queries, kb.n_entities())


def test_index_and_csr_caches_roundtrip(tmp_path):
    kb, _, _ = make_kb(tmp_path, n=120, seed=3)
    a = kb.load_index()  # builds and writes <db>.index
    assert (tmp_path / "kb.duckdb.index" / "fingerprint.json").exists()
    b = kb.load_index(mmap=True)  # memory-maps it
    assert isinstance(b.key_hash, __import__("numpy").memmap)
    queries = WORDS + ["New York"]
    assert a.search_exact(queries, LABEL) == b.search_exact(queries, LABEL)
    assert a.search_tokens(queries, LABEL) == b.search_tokens(queries, LABEL)
    g1 = kb._build_graph(0)
    g2 = kb._build_graph(0)  # from <db>.csr
    assert (g1.base != g2.base).nnz == 0
    # a delta + compaction changes the fingerprint: caches are rebuilt, not reused
    (tmp_path / "add.nt").write_text(
        nt([(R + "Z1", LABEL_P, "@Zeta"), (R + "Z1", O + "rel", R + "E1")])
    )
    kb.apply_delta(added=[tmp_path / "add.nt"])
    kb.compact()
    assert kb.index.search_exact(["Zeta"], LABEL)[0]
    assert kb.graph.has_edge(kb.ids([R + "Z1"])[R + "Z1"], kb.ids([R + "E1"])[R + "E1"])


def test_prior_matches_sql(tmp_path):
    import duckdb

    kb, _, rng = make_kb(tmp_path)
    rows = []
    for _ in range(400):
        mention = rng.choice(
            ["Paris", "paris", "PARIS!", "New York", "new-york", "Saint Louis", "Lake"]
        )
        rows.append((mention, f"E{rng.randrange(300)}", rng.random()))
    rows.append(("Paris", "NotInKB", 0.9))
    pq = tmp_path / "pem.parquet"
    duckdb.sql(
        "SELECT * FROM (VALUES "
        + ",".join(f"('{m}','{q}',{p})" for m, q, p in rows)
        + ") t(mention, qid, p)"
    ).write_parquet(str(pq))
    info = kb.load_pem(pq)
    assert info["pairs"] > 0
    kb.load_index(cache=None)
    queries = ["Paris", "new york", "Saint-Louis", "Lake", "Nowhere", ""]
    sql = kb._sql_prior(queries, 5)
    assert kb.index.prior(queries, 5) == sql
    for lst in sql:
        assert all(a[1] >= b[1] for a, b in itertools.pairwise(lst))  # best first
    full = kb._sql_prior(["Paris"], 1000)[0]
    assert abs(sum(p for _, p in full) - 1) < 1e-9  # normalised per key


def test_entities_with_tokens_matches_search_tokens(tmp_path):
    kb, _, _ = make_kb(tmp_path)
    kb.load_index(cache=None)
    for q in ["Paris", "New York", "saint louis", "Lake City", "Nowhere"]:
        for kind in (LABEL, ALT, None):
            ref = set()
            for k in [kind] if kind is not None else [LABEL, ALT]:
                ref |= {e for e, _ in kb._sql_search_tokens([q], k, limit=10**6)[0]}
            assert set(kb.index.entities_with_tokens(q, kind).tolist()) == ref


def test_mmap_matches_ram(tmp_path):
    import numpy as np

    from lince.index.dense import DenseIndex

    kb, _, _ = make_kb(tmp_path)
    ram = kb.load_index()  # writes the cache
    n = kb.n_entities()
    mm = kb.load_index(mmap=True)
    assert isinstance(mm.tok_lid, np.memmap) or mm.tok_lid.base is not None
    assert mm.prewarm() >= 0
    queries = WORDS + ["New York", "Saint Louis City", "berlin", "Nowhere"]
    ids = list(range(n))
    for kind in (LABEL, ALT):
        assert mm.search_exact(queries, kind) == ram.search_exact(queries, kind)
        for lw in (None, 0.3):
            a = (
                mm.search_tokens(queries, kind, length_window=lw)
                if lw
                else mm.search_tokens(queries, kind)
            )
            b = (
                ram.search_tokens(queries, kind, length_window=lw)
                if lw
                else ram.search_tokens(queries, kind)
            )
            assert [sorted(x) for x in a] == [sorted(x) for x in b]
    assert mm.entity_facts(ids) == ram.entity_facts(ids)
    assert mm.uris(ids) == ram.uris(ids)
    g_ram = kb._build_graph(0)
    kb.mmap = True
    g_mm = kb._build_graph(0)
    assert (g_ram.base != g_mm.base).nnz == 0

    d = tmp_path / "dense"
    d.mkdir()
    v = np.random.default_rng(0).normal(size=(n + 1, 8)).astype(np.float16)
    np.save(d / "vectors.npy", v)
    np.save(d / "has.npy", np.ones(n + 1, dtype=bool))
    (d / "card.json").write_text('{"model": "x"}')
    a, b = DenseIndex.load(d, mmap=False), DenseIndex.load(d, mmap=True)
    assert a is not b and isinstance(b.vectors, np.memmap) and not isinstance(a.vectors, np.memmap)
    q = np.random.default_rng(1).normal(size=8).astype(np.float32)
    ids_ = np.arange(0, n, 3)
    assert np.array_equal(a.similarity(q, ids_), b.similarity(q, ids_))
    assert b.prewarm() >= 0


TOKEN_QUERIES = [
    "Paris",
    "New York",
    "saint louis",
    "Lake City",
    "City City",
    "Nowhere",
    "Nowhere Paris",
    "???",
]


def lookups(index, monkeypatch, rust) -> dict:
    monkeypatch.setattr(memindex, "_RUST", rust)
    return {
        (q, k): sorted(index.entities_with_tokens(q, k).tolist())
        for q in TOKEN_QUERIES
        for k in (LABEL, ALT, None)
    }


@pytest.mark.parametrize("delta", ["none", "added", "removed"])
def test_python_token_lookup_matches_rust(tmp_path, monkeypatch, delta):
    """The no-Rust path (no lince_core, or LINCE_NO_RUST=1) against the Rust kernel.

    The kernel only runs without an overlay, so with a delta it reads the overlay folded in."""
    import lince_core

    kb, triples, rng = make_kb(tmp_path)
    kb.load_index(cache=None)
    labels = [t for t in triples if t[1] in (LABEL_P, ALT_P)]
    if delta == "added":
        add = [(R + f"N{i}", LABEL_P, "@" + " ".join(rng.sample(WORDS, 2))) for i in range(40)]
        add += [(t[0], ALT_P, "@Lake City") for t in rng.sample(labels, 20)]
        (tmp_path / "add.nt").write_text(nt(add), encoding="utf-8")
        kb.apply_delta(added=[tmp_path / "add.nt"])
    elif delta == "removed":
        (tmp_path / "rem.nt").write_text(nt(rng.sample(labels, 60)), encoding="utf-8")
        kb.apply_delta(added=[], removed=[tmp_path / "rem.nt"])
    index = kb.index
    assert index is not None
    assert bool(index.overlay.labels) == (delta == "added")
    assert bool(index.overlay.removed) == (delta == "removed")
    python = lookups(index, monkeypatch, None)
    rust = lookups(index.merged(), monkeypatch, lince_core)
    assert python == rust
    for (q, kind), got in python.items():
        ref = set()
        for k in [kind] if kind is not None else [LABEL, ALT]:
            ref |= {e for e, _ in kb._sql_search_tokens([q], k, limit=10**6)[0]}
        assert set(got) == ref, (q, kind)
    assert sum(map(len, python.values())) > 100
