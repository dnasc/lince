"""Golden feature output: what the extraction code computes on a fixed fixture, pinned.

The feature cache keys on ``FEATURE_VERSION`` instead of the source text (decisions.md,
2026-12-09), so a refactor keeps every cached table. This test is what catches a real change: it
extracts the toy KG with every feature group switched on and compares a digest of the tables with
``GOLDEN``. When it fails on purpose, bump ``FEATURE_VERSION`` in ``features/cache.py`` and put the
new version and digest in ``GOLDEN`` in the same commit.
"""

from __future__ import annotations

import dataclasses
import json
import pkgutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from lince.core.settings import Settings
from lince.features import cache
from lince.features.cache import FEATURE_VERSION, FeatureStore, Table
from lince.features.registry import LEAVES, SECOND_COLUMNS
from lince.kb.store import KnowledgeBase
from lince.project.project import build_project
from lince.project.training import build_prior
from lince.ranking.disambiguate import Disambiguator
from lince.ranking.modelcard import model_card_path
from lince.ranking.prune import keep_best

GOLDEN = (1, "e253ba6e3e0d6fab")

ROOT = Path(__file__).parent.parent
TOY = ROOT / "examples" / "toy_kg"
# 20 YetiRank trees over the cheap columns of the toy train split; any model over them prunes
PRUNE_MODEL = ROOT / "tests" / "fixtures" / "prune_toy.cbm"
CLUB = "http://example.org/kg/resource/clube_clube_athletico_paranaense"
# the toy corpus has no digits (doc_digits)
EXTRA = [
    {
        "id": "golden0",
        "text": "O Clube Athletico Paranaense venceu por 2 a 1 em 1999 e o Paranaense segue líder.",
        "mentions": [
            {"start": 2, "end": 28, "surface": "Clube Athletico Paranaense", "entity": CLUB},
            {"start": 58, "end": 68, "surface": "Paranaense", "entity": CLUB, "tag": "ORG"},
        ],
    }
]


@dataclass
class Fixture:
    kb: KnowledgeBase
    full: Settings
    corpus: str
    root: Path


def _types(dst: Path, n: int, rng) -> None:
    """A class index with 0 to 3 classes per entity and a random mention typer over hash:256."""
    k = 6
    rows = [np.sort(rng.choice(k, size=rng.integers(0, 4), replace=False)) for _ in range(n)]
    (dst / "typer").mkdir(parents=True)
    np.save(dst / "indptr.npy", np.cumsum([0, *map(len, rows)]).astype(np.int64))
    np.save(dst / "indices.npy", np.concatenate(rows).astype(np.int16))
    (dst / "vocab.json").write_text(json.dumps([f"c{i}" for i in range(k)]))
    (dst / "card.json").write_text("{}")
    w = {"w1": rng.normal(size=(1024, 8)) * 0.1, "b1": np.zeros(8)}
    np.savez(dst / "typer" / "weights.npz", **w, w2=rng.normal(size=(8, k)), b2=np.zeros(k))
    (dst / "typer" / "card.json").write_text(json.dumps({"encoder": "hash:256"}))


def _gnn(dst: Path, n: int, rng) -> None:
    dst.mkdir()
    z = rng.normal(size=(n, 6))
    has = rng.random(n) > 0.1
    z = z / np.linalg.norm(z, axis=1, keepdims=True) * has[:, None]
    np.save(dst / "vectors.npy", z.astype(np.float16))
    np.save(dst / "has.npy", has)
    tower = {"w1": rng.normal(size=(1024, 16)) * 0.1, "b1": np.zeros(16)}
    np.savez(dst / "tower.npz", **tower, w2=rng.normal(size=(16, 6)), b2=np.zeros(6))
    (dst / "card.json").write_text(json.dumps({"encoder": "hash:256", "tower_sha256": "golden"}))


@pytest.fixture(scope="module")
def fx(tmp_path_factory) -> Iterator[Fixture]:
    root = tmp_path_factory.mktemp("golden")
    proj, _ = build_project(TOY / "config.yaml", root / "project", log=lambda _m: None)
    build_prior(proj, [TOY / "corpus" / "train.jsonl"])
    kb = proj.kb()
    # the graph card is written before the prior; the prior adds pem rows to the fingerprint
    card_file = proj.path("graph") / "card.json"
    card = json.loads(card_file.read_text())
    card_file.write_text(json.dumps({**card, "kb_fingerprint": kb.fingerprint()}))
    n = kb.n_entities()
    rng = np.random.default_rng(0)
    art = root / "art"
    _types(art / "types", n, rng)
    _gnn(art / "gnn", n, rng)
    (art / "team").mkdir()
    np.save(art / "team" / "flags.npy", (rng.random(n) > 0.7).astype(np.int8))
    dense = art / "dense"
    dense.mkdir()
    for f in proj.path("dense").iterdir():
        (dense / f.name).write_bytes(f.read_bytes())
    has = np.load(dense / "has.npy")
    has[rng.random(len(has)) < 0.2] = False  # candidates without a description
    np.save(dense / "has.npy", has)
    corpus = root / "golden.jsonl"
    extra = "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in EXTRA)
    corpus.write_text((TOY / "corpus" / "train.jsonl").read_text() + extra)
    full = dataclasses.replace(
        proj.settings("classic"),
        dense_path=str(dense),
        kge_path=str(proj.path("kge")),
        dense_k=5,
        prior_k=3,
        partial_names_k=3,
        coref=True,
        doc_context=True,
        team_path=str(art / "team"),
        type_path=str(art / "types"),
        gnn_path=str(art / "gnn"),
        graph_extra=("pr", "mw", "ppr", "tc"),
        graph_dir=str(proj.path("graph")),
        tcoh_path=str(art / "types"),
    )
    prune = root / "prune.cbm"
    prune.write_bytes(PRUNE_MODEL.read_bytes())
    prune_card = {
        "features": list(Disambiguator.CHEAP_FEATURES),
        "settings": dataclasses.asdict(full),
        "kge": True,
        "dense_model": "hash:256",
    }
    Path(model_card_path(str(prune))).write_text(json.dumps(prune_card))
    full = dataclasses.replace(full, prune_model_path=str(prune))
    yield Fixture(kb, full, str(corpus), root)
    kb.close()


def extract(fx: Fixture) -> tuple[dict[str, Table], np.ndarray]:
    """The cached tables of the fixture and the second-pass columns over the ``bfs`` one.

    ``plain`` turns off the candidate sources that would otherwise find the antecedent's entity for
    a short mention, so coreference has candidates to borrow (``coref_added``), and takes the
    branches the others skip: hub caps, tag dropout."""
    store = FeatureStore(
        fx.kb, root=fx.root / "cache", corpus_root=str(fx.root), log=lambda *_: None
    )
    bfs = dataclasses.replace(fx.full, prune_model_path=None)
    plain = dataclasses.replace(
        bfs,
        heuristic_expansion=False,
        partial_names_k=0,
        dense_k=0,
        prior_k=0,
        max_out_degree=5,
        mw_hub_cap=2,
    )
    fast = dataclasses.replace(fx.full, graph_mode="fast", prune_k=2)
    tabs = {
        "bfs": store.table(bfs, fx.corpus, cache=False),
        "plain": store.table(plain, fx.corpus, tag_dropout=0.5, cache=False),
        "fast_pruned": store.table(fast, fx.corpus, cache=False),
        "cheap": store.table(bfs, fx.corpus, stage="cheap", cache=False),
    }
    tab = tabs["bfs"]
    dis = Disambiguator(fx.kb, bfs)
    s1 = tab.select(["prior"]).ravel()
    second = np.zeros((len(tab.y), len(SECOND_COLUMNS)))
    for lo, hi, pairs in tab.segs:
        n_m = 1 + max(mi for mi, _ in pairs)
        second[lo:hi] = dis.second_columns(pairs, n_m, s1[lo:hi], fx.kb.graph)
    return tabs, second


def _canon(x: np.ndarray) -> list:
    return (np.round(np.asarray(x, dtype=np.float64), 6) + 0.0).tolist()


def digest(fx: Fixture) -> str:
    tabs, second = extract(fx)
    parts: dict[str, list] = {"second": _canon(second)}
    for name, t in tabs.items():
        segs = [(lo, hi, [list(p) for p in pairs]) for lo, hi, pairs in t.segs]
        keys = [list(k) for k in t.keys]
        rows = [list(t.columns), _canon(t.X), t.y.tolist(), t.groups, keys, segs]
        parts[name] = [*rows, t.n_inkb, t.n_mentions]
    return cache.sha1_hex(json.dumps(parts, sort_keys=True))[:16]


def test_feature_output_is_pinned(fx):
    got = digest(fx)
    assert (FEATURE_VERSION, got) == GOLDEN, (
        f"feature extraction output changed (digest {got}). If the change is intended, bump "
        f"FEATURE_VERSION in src/lince/features/cache.py and set GOLDEN = "
        f"({FEATURE_VERSION + 1}, {got!r}) in tests/test_feature_golden.py; otherwise it is a bug."
    )


def test_fixture_exercises_every_feature_column(fx):
    """A column the fixture leaves constant is a change the golden digest cannot see."""
    tabs, second = extract(fx)
    varied = {c for i, c in enumerate(SECOND_COLUMNS) if np.ptp(second[:, i]) > 0}
    for t in tabs.values():
        varied |= {c for i, c in enumerate(t.columns) if np.ptp(t.X[:, i]) > 0}
    assert {c for g in LEAVES.values() for c in g.columns} - varied == set()
    assert len(tabs["fast_pruned"].y) < len(tabs["bfs"].y)  # pruning dropped candidates


def _bump(x):
    if isinstance(x, np.ndarray) and x.dtype.kind == "f":
        return x * 1.01 + 1e-3
    if isinstance(x, float):
        return x * 0.9
    if isinstance(x, dict):
        return {k: _bump(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(_bump(v) for v in x)
    return x


def _keep_one_less(settings, *args):
    return keep_best(dataclasses.replace(settings, prune_k=settings.prune_k - 1), *args)


def _double_relation(r):
    cands, inv, rel = r
    return cands, inv, rel * 2.0


@pytest.mark.parametrize(
    ("owner", "name", "change"),
    [
        ("lince.index.candidates", "ngram_similarity", _bump),  # candidate generation, string
        ("lince.features.columns", "coherence", _bump),  # csr_coherence
        ("lince.features.columns", "candidate_coherence", _bump),  # fast graph step
        ("lince.features.columns", "overlay_pagerank", _bump),  # graph_extra pr
        ("lince.features.columns", "mw_relatedness", _bump),  # graph_extra mw
        ("lince.features.columns", "ppr_mass", _bump),  # graph_extra ppr
        ("lince.features.columns", "type_coherence", _bump),  # graph_extra tc
        ("lince.features.columns", "type_columns", _bump),  # types
        ("lince.features.columns", "gnn_columns", _bump),  # gnn
        ("lince.features.columns", "candidate_relation", _double_relation),  # second pass
        ("lince.index.dense:DenseIndex", "encode_mentions", _bump),  # dense
        ("lince.features.columns:ColumnResources", "team_at", lambda flags: 1 - flags),  # team
    ],
)
def test_a_changed_feature_computation_moves_the_digest(fx, monkeypatch, owner, name, change):
    obj = pkgutil.resolve_name(owner)
    orig = getattr(obj, name)
    monkeypatch.setattr(obj, name, lambda *a, **k: change(orig(*a, **k)))
    assert digest(fx) != GOLDEN[1]


def test_a_changed_pruning_moves_the_digest(fx, monkeypatch):
    monkeypatch.setattr("lince.ranking.disambiguate.keep_best", _keep_one_less)
    assert digest(fx) != GOLDEN[1]
