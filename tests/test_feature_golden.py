"""Golden feature output: what the extraction code computes on a fixed fixture, pinned.

The feature cache keys on ``FEATURE_VERSION`` instead of the source text (decisions.md,
2026-12-09), so a refactor keeps every cached table. This test is what catches a real change: it
extracts the toy KG with every feature group switched on and compares a digest of the tables with
``features.cache.FEATURE_DIGESTS``. When it fails on purpose, append the next version with the new
digest there. The cache key carries the digest, so changed output moves every key either way.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pkgutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from catboost import CatBoostClassifier

from lince.artefacts.cbd import build_cbd
from lince.core.settings import Settings
from lince.features import cache
from lince.features.cache import (
    FEATURE_DIGESTS,
    FEATURE_VERSION,
    GROUP_DIGESTS,
    FeatureStore,
    Table,
)
from lince.features.registry import (
    CBD_COLUMNS,
    LEAVES,
    SECOND_COLUMNS,
    STAGE1_COLUMNS,
    feature_columns,
)
from lince.index.candidates import Candidates
from lince.kb.store import KnowledgeBase
from lince.project.builder import build_project
from lince.project.training import build_prior
from lince.ranking.disambiguate import Disambiguator
from lince.ranking.modelcard import load_catboost, model_card_path
from lince.ranking.prune import keep_best

ROOT = Path(__file__).parent.parent
TOY = ROOT / "examples" / "toy_kg"
# 20 YetiRank trees over the cheap columns of the toy train split: scripts/make_prune_fixture.py
PRUNE_MODEL = ROOT / "tests" / "fixtures" / "prune_toy.cbm"
# The float values the pinned digests were taken from, rounded to 6 decimals. Float32 columns (kge,
# types, gnn, doc_sim) differ by up to 1e-6 between BLAS builds (macOS against Linux arm64 and
# x86-64, #301), which crosses the rounding; a value this close to its reference hashes as the
# reference. LINCE_WRITE_GOLDEN=1 rewrites it from this machine's output in the two pinned tests.
GOLDEN = ROOT / "tests" / "fixtures" / "feature_golden.npz"
GOLDEN_TOL = 1e-5
WRITE = os.environ.get("LINCE_WRITE_GOLDEN") == "1"
CLUB = "http://example.org/kg/resource/clube_clube_athletico_paranaense"
EX = "http://example.org/kg/resource/"
# Documents the toy corpus lacks: digits (doc_digits); name pools larger than the dense retrieval
# headroom, so the popularity weight and the tie order decide candidates (golden.ttl); an
# antecedent with more candidates than coref_k, so the borrowing slice decides them.
EXTRA = [
    {
        "id": "golden0",
        "text": "O Clube Athletico Paranaense venceu por 2 a 1 em 1999 e o Paranaense segue líder.",
        "mentions": [
            {"start": 2, "end": 28, "surface": "Clube Athletico Paranaense", "entity": CLUB},
            {"start": 58, "end": 68, "surface": "Paranaense", "entity": CLUB, "tag": "ORG"},
        ],
    },
    {
        "id": "golden1",
        "text": "O Prata recebeu o Ouro no estádio, com torcida e elenco completo.",
        "mentions": [
            {"start": 2, "end": 7, "surface": "Prata", "entity": EX + "golden_prata_3"},
            {"start": 18, "end": 22, "surface": "Ouro", "entity": EX + "golden_ouro_7"},
        ],
    },
    {
        "id": "golden2",
        "text": "O Esporte Unido Clube venceu o clássico e o Unido comemorou com a torcida.",
        "mentions": [
            {
                "start": 2,
                "end": 21,
                "surface": "Esporte Unido Clube",
                "entity": EX + "golden_unido_1",
            },
            {"start": 44, "end": 49, "surface": "Unido", "entity": EX + "golden_unido_1"},
        ],
    },
]
WORDS = ("torcida", "elenco", "estádio", "campeonato", "gramado", "técnico", "jogos", "cidade")
NAMES = ("Alfa", "Beta", "Gama", "Delta", "Epsilon", "Zeta", "Eta", "Teta", "Iota", "Capa")


def _golden_ttl() -> str:
    """40 ``Ouro`` clubs alike in description and in-degree (ties), 30 ``Prata`` clubs with distinct
    descriptions and in-degrees, and 3 clubs sharing the label ``Esporte Unido Clube``."""
    rng = np.random.default_rng(1)
    head = (
        "@prefix ex: <http://example.org/kg/resource/> .\n"
        "@prefix p: <http://example.org/kg/prop/> .\n"
        "@prefix c: <http://example.org/kg/class/> .\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        "@prefix dct: <http://purl.org/dc/terms/> .\n"
    )
    out = [head]

    def club(uri: str, label: str, desc: str, rivals=()) -> None:
        edges = "".join(f" ;\n  p:rival ex:{r}" for r in rivals)
        out.append(
            f'ex:{uri} a c:Clube ;\n  rdfs:label "{label}"@pt ;\n  dct:description "{desc}"@pt{edges} .\n'
        )

    for i in range(40):
        club(f"golden_ouro_{i}", f"Ouro {NAMES[i % 10]} {NAMES[i // 10]}", "Clube de futebol.")
        # in-degree 1 each (still tied), from different Prata clubs: MW relatedness differs
        out.append(f"ex:golden_prata_{i % 30} p:aliado ex:golden_ouro_{i} .\n")
    for i in range(30):
        words = " ".join(rng.choice(WORDS, size=3, replace=False))
        rivals = [f"golden_prata_{j}" for j in rng.choice(30, size=rng.integers(0, 6)) if j != i]
        club(
            f"golden_prata_{i}",
            f"Prata {NAMES[i % 10]} {NAMES[i // 10]}",
            f"Clube com {words}.",
            rivals,
        )
    for i in range(3):
        club(f"golden_unido_{i}", "Esporte Unido Clube", "Clube de futebol unido.")
        for j in range(i * 2):  # in-degree 2i: the prior ties, the degree orders them
            out.append(f"ex:golden_prata_{j} p:aliado ex:golden_unido_{i} .\n")
    return "".join(out)


@dataclass
class Fixture:
    kb: KnowledgeBase
    full: Settings
    corpus: str
    root: Path
    cbd: str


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


def _kge(src: Path, dst: Path, rng) -> None:
    """The project's FastRP index with random unit rows. FastRP runs in float32 and stores float16,
    so a last-bit difference between BLAS builds flips about 1 in 8000 stored values: kge columns
    moved by 2e-5 on Linux x86-64 against macOS (#301)."""
    dst.mkdir()
    for f in src.iterdir():
        (dst / f.name).write_bytes(f.read_bytes())
    has = np.load(dst / "has.npy")
    z = rng.normal(size=(len(has), np.load(dst / "vectors.npy").shape[1]))
    z = z / np.linalg.norm(z, axis=1, keepdims=True) * has[:, None]
    np.save(dst / "vectors.npy", z.astype(np.float16))


@pytest.fixture(scope="module")
def fx(tmp_path_factory) -> Iterator[Fixture]:
    root = tmp_path_factory.mktemp("golden")
    src = root / "kg_src"
    (src / "kg").mkdir(parents=True)
    (src / "kg" / "toy.ttl").write_bytes((TOY / "kg" / "toy.ttl").read_bytes())
    (src / "kg" / "golden.ttl").write_text(_golden_ttl(), encoding="utf-8")
    config = (TOY / "config.yaml").read_text()
    assert "files: [kg/toy.ttl]" in config
    (src / "config.yaml").write_text(config.replace("[kg/toy.ttl]", "[kg/toy.ttl, kg/golden.ttl]"))
    proj, _ = build_project(src / "config.yaml", root / "project", log=lambda _m: None)
    build_prior(proj, [TOY / "corpus" / "train.jsonl"])
    kb = proj.kb()
    n = kb.n_entities()
    rng = np.random.default_rng(0)
    art = root / "art"
    _types(art / "types", n, rng)
    _gnn(art / "gnn", n, rng)
    (art / "team").mkdir()
    np.save(art / "team" / "flags.npy", (rng.random(n) > 0.7).astype(np.int8))
    build_cbd(kb, proj.path("descriptions"), art / "cbd")
    dense = art / "dense"
    dense.mkdir()
    for f in proj.path("dense").iterdir():
        (dense / f.name).write_bytes(f.read_bytes())
    has = np.load(dense / "has.npy")
    has[rng.random(len(has)) < 0.2] = False  # candidates without a description
    np.save(dense / "has.npy", has)
    _kge(proj.path("kge"), art / "kge", rng)
    corpus = root / "golden.jsonl"
    extra = "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in EXTRA)
    corpus.write_text((TOY / "corpus" / "train.jsonl").read_text() + extra)
    full = dataclasses.replace(
        proj.settings("classic"),
        dense_path=str(dense),
        kge_path=str(art / "kge"),
        # 20 of the 30 Prata clubs, and an Ouro mention with more than the 16 candidates numpy
        # sorts by insertion (stable whatever ``kind`` says): tie order decides
        dense_k=20,
        dense_pool=30,  # below the 40 Ouro clubs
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
    n_cheap = len(load_catboost(str(PRUNE_MODEL)).feature_names_ or ())
    if n_cheap != len(Disambiguator.CHEAP_FEATURES):
        pytest.fail(
            f"{PRUNE_MODEL} has {n_cheap} columns, CHEAP_FEATURES {len(Disambiguator.CHEAP_FEATURES)}: "
            "rerun scripts/make_prune_fixture.py"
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
    yield Fixture(kb, full, str(corpus), root, str(art / "cbd"))
    kb.close()


def extract(fx: Fixture) -> tuple[dict[str, Table], np.ndarray]:
    """The cached tables of the fixture and the second-pass columns over the ``unpruned`` one.

    ``plain`` turns off the candidate sources that would otherwise find the antecedent's entity for
    a short mention, so coreference has candidates to borrow (``coref_added``), and takes the
    branches the others skip: hub caps, tag dropout."""
    store = FeatureStore(
        fx.kb, root=fx.root / "cache", corpus_root=str(fx.root), log=lambda *_: None
    )
    unpruned = dataclasses.replace(fx.full, prune_model_path=None)
    plain = dataclasses.replace(
        unpruned,
        heuristic_expansion=False,
        partial_names_k=0,
        dense_k=0,
        prior_k=0,
        coref_k=1,
        max_out_degree=5,
        mw_hub_cap=2,
    )
    fast = dataclasses.replace(fx.full, graph_mode="fast", prune_k=2)
    tabs = {
        "unpruned": store.table(unpruned, fx.corpus, cache=False),
        "plain": store.table(plain, fx.corpus, tag_dropout=0.5, cache=False),
        "fast_pruned": store.table(fast, fx.corpus, cache=False),
        "cheap": store.table(unpruned, fx.corpus, stage="cheap", cache=False),
    }
    tab = tabs["unpruned"]
    dis = Disambiguator(fx.kb, unpruned)
    s1 = tab.select(["prior"]).ravel()
    second = np.zeros((len(tab.y), len(SECOND_COLUMNS)))
    for lo, hi, pairs in tab.segs:
        n_m = 1 + max(mi for mi, _ in pairs)
        second[lo:hi] = dis.second_columns(pairs, n_m, s1[lo:hi], fx.kb.graph)
    return tabs, second


def stage1_tables(fx: Fixture) -> dict[str, Table]:
    """The ``fast_pruned`` table with the stage1 group on, and the same with no mention cut."""
    store = FeatureStore(
        fx.kb, root=fx.root / "cache", corpus_root=str(fx.root), log=lambda *_: None
    )
    cut = dataclasses.replace(fx.full, graph_mode="fast", prune_k=2, stage1_score=True)
    return {
        "cut": store.table(cut, fx.corpus, cache=False),
        "uncut": store.table(dataclasses.replace(cut, prune_k=1000), fx.corpus, cache=False),
    }


def stage1_digest(fx: Fixture, write: bool = False) -> str:
    tabs = stage1_tables(fx)
    ref = _reference({f"stage1/{n}": t.select(STAGE1_COLUMNS) for n, t in tabs.items()}, write)
    parts = {}
    for name, t in tabs.items():
        values = _canon(t.select(STAGE1_COLUMNS), ref.get(f"stage1/{name}"))
        parts[name] = [[list(k) for k in t.keys], values]
    return cache.sha1_hex(json.dumps(parts, sort_keys=True))[:16]


def cbd_tables(fx: Fixture) -> dict[str, Table]:
    """The ``unpruned`` and ``fast_pruned`` tables of ``extract`` with the cbd group on."""
    store = FeatureStore(
        fx.kb, root=fx.root / "cache", corpus_root=str(fx.root), log=lambda *_: None
    )
    unpruned = dataclasses.replace(fx.full, prune_model_path=None, cbd_path=fx.cbd)
    fast = dataclasses.replace(fx.full, graph_mode="fast", prune_k=2, cbd_path=fx.cbd)
    return {
        "unpruned": store.table(unpruned, fx.corpus, cache=False),
        "fast_pruned": store.table(fast, fx.corpus, cache=False),
    }


def cbd_digest(fx: Fixture) -> str:
    parts = {}
    for name, t in cbd_tables(fx).items():
        parts[name] = [[list(k) for k in t.keys], _canon(t.select(CBD_COLUMNS))]
    return cache.sha1_hex(json.dumps(parts, sort_keys=True))[:16]


def coref_model_tables(fx: Fixture) -> dict[str, Table]:
    """The ``unpruned`` table with links from a pair model fitted to the token-suffix feature."""
    path = fx.root / "pair.cbm"
    if not path.exists():
        rng = np.random.default_rng(0)
        x = [[*rng.integers(1, 4, 2), *rng.random(6), 1, 2, *rng.random(7)] for _ in range(80)]
        model = CatBoostClassifier(iterations=10, verbose=False, thread_count=1)
        model.fit(x, [int(r[3] > 0.5) for r in x])
        model.save_model(str(path))
    store = FeatureStore(
        fx.kb, root=fx.root / "cache", corpus_root=str(fx.root), log=lambda *_: None
    )
    s = dataclasses.replace(
        fx.full,
        prune_model_path=None,
        heuristic_expansion=False,
        coref_links="model",
        coref_model_path=str(path),
        coref_threshold=0.0,
    )
    return {"unpruned": store.table(s, fx.corpus, cache=False)}


def _reference(arrays: dict[str, np.ndarray], write: bool) -> dict[str, np.ndarray]:
    """The stored reference values; ``write`` replaces their entries with ``arrays`` first."""
    ref = {}
    if GOLDEN.exists():
        with np.load(GOLDEN) as f:
            ref = dict(f)
    if write:
        ref |= {k: np.round(np.asarray(v, dtype=np.float64), 6) for k, v in arrays.items()}
        np.savez_compressed(GOLDEN, **ref)
    return ref


def _canon(x: np.ndarray, ref: np.ndarray | None = None) -> list:
    x = np.asarray(x, dtype=np.float64)
    if ref is not None and ref.shape == x.shape:
        x = np.where(np.isclose(x, ref, rtol=GOLDEN_TOL, atol=GOLDEN_TOL), ref, x)
    return (np.round(x, 6) + 0.0).tolist()


def digest(fx: Fixture, write: bool = False) -> str:
    tabs, second = extract(fx)
    ref = _reference({"second": second} | {n: t.X for n, t in tabs.items()}, write)
    parts: dict[str, list] = {"second": _canon(second, ref.get("second"))}
    for name, t in tabs.items():
        segs = [(lo, hi, [list(p) for p in pairs]) for lo, hi, pairs in t.segs]
        keys = [list(k) for k in t.keys]
        rows = [list(t.columns), _canon(t.X, ref.get(name)), t.y.tolist(), t.groups, keys, segs]
        parts[name] = [*rows, t.n_inkb, t.n_mentions]
    return cache.sha1_hex(json.dumps(parts, sort_keys=True))[:16]


def test_feature_output_is_pinned(fx):
    got = digest(fx, write=WRITE)
    assert FEATURE_DIGESTS[FEATURE_VERSION] == got, (
        f"feature extraction output changed (digest {got}). If the change is intended, rerun with "
        f"LINCE_WRITE_GOLDEN=1 and add {FEATURE_VERSION + 1}: <its digest> to FEATURE_DIGESTS in "
        "src/lince/features/cache.py (append, never edit an entry); otherwise it is a bug."
    )


def test_stage1_group_output_is_pinned(fx):
    """The stage1 group is not in the tables ``FEATURE_DIGESTS`` pins (switching it on there would
    move every cache key for a group no cached table holds), so its own digest is the fingerprint
    cache entries carry for it (``group_fps``): a changed value re-extracts only tables with it."""
    got = stage1_digest(fx, write=WRITE)
    assert GROUP_DIGESTS["stage1"] == got, (
        f"stage1 column output changed (digest {got}): if intended, rerun with "
        "LINCE_WRITE_GOLDEN=1 and set GROUP_DIGESTS['stage1'] in src/lince/features/cache.py"
    )


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        ("lince.features.columns:Columns", "_stage1_columns"),  # the columns
        ("lince.ranking.disambiguate:Disambiguator", "cheap_features"),  # the scored rows
    ],
)
def test_a_changed_stage1_computation_moves_its_digest(fx, monkeypatch, owner, name):
    obj = pkgutil.resolve_name(owner)
    orig = getattr(obj, name)
    monkeypatch.setattr(obj, name, lambda *a, **k: _bump(orig(*a, **k)))
    assert stage1_digest(fx) != GROUP_DIGESTS["stage1"]


def test_stage1_group_only_adds_columns(fx):
    """Same rows and existing values as the table without the group; scores do not depend on the
    cut (rows kept at prune_k 2 have the values they have with no cut)."""
    tabs, _ = extract(fx)
    st = stage1_tables(fx)
    off, on, uncut = tabs["fast_pruned"], st["cut"], st["uncut"]
    assert on.columns == off.columns + STAGE1_COLUMNS
    assert on.keys == off.keys and on.segs == off.segs
    assert np.array_equal(on.select(off.columns), off.X)
    wide = uncut.select(["stage1_score"]).ravel()
    rows = {
        (uncut.keys[lo + j][0], mi, e): wide[lo + j]
        for lo, _, pairs in uncut.segs
        for j, (mi, e) in enumerate(pairs)
    }
    score = on.select(["stage1_score"]).ravel()
    same = [
        rows[(on.keys[lo + j][0], mi, e)] == score[lo + j]
        for lo, _, pairs in on.segs
        for j, (mi, e) in enumerate(pairs)
    ]
    assert all(same) and len(uncut.y) > len(score)
    assert (on.select(["stage1_gap"]) >= 0).all()


def test_cbd_group_output_is_pinned(fx):
    got = cbd_digest(fx)
    assert GROUP_DIGESTS["cbd"] == got, (
        f"cbd column output changed (digest {got}): set GROUP_DIGESTS['cbd'] in "
        "src/lince/features/cache.py if intended"
    )


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        ("lince.artefacts.cbd:CbdIndex", "weights"),  # BM25 term weights
        ("lince.artefacts.cbd", "query_counts"),  # the query of each mention
    ],
)
def test_a_changed_cbd_computation_moves_its_digest(fx, monkeypatch, owner, name):
    obj = pkgutil.resolve_name(owner)
    orig = getattr(obj, name)
    monkeypatch.setattr(obj, name, lambda *a, **k: _bump(orig(*a, **k)))
    assert cbd_digest(fx) != GROUP_DIGESTS["cbd"]


def test_cbd_group_only_adds_columns(fx):
    tabs, _ = extract(fx)
    for name, on in cbd_tables(fx).items():
        off = tabs[name]
        assert on.columns == off.columns + CBD_COLUMNS
        assert on.keys == off.keys and on.segs == off.segs
        assert np.array_equal(on.select(off.columns), off.X)
        assert (on.select(["cbd_gap"]) >= 0).all()


def test_stage1_group_needs_the_prune_model(fx):
    s = dataclasses.replace(fx.full, prune_model_path=None, stage1_score=True, graph_mode="fast")
    assert feature_columns(s)[-2:] == STAGE1_COLUMNS
    doc = cache.load_docs(fx.corpus, str(fx.root))[0]
    with pytest.raises(ValueError, match="prune_model_path"):
        Disambiguator(fx.kb, s).features(doc)


def test_feature_digests_are_append_only():
    """Versions run 1..N with N current, and no output repeats under a second version."""
    assert list(FEATURE_DIGESTS) == list(range(1, FEATURE_VERSION + 1))
    assert len(set(FEATURE_DIGESTS.values())) == len(FEATURE_DIGESTS)


def test_fixture_exercises_every_feature_column(fx):
    """A column the fixture leaves constant is a change the golden digest cannot see."""
    tabs, second = extract(fx)
    varied = {c for i, c in enumerate(SECOND_COLUMNS) if np.ptp(second[:, i]) > 0}
    extra = [*stage1_tables(fx).values(), *cbd_tables(fx).values()]
    for t in [*tabs.values(), *extra, *coref_model_tables(fx).values()]:
        varied |= {c for i, c in enumerate(t.columns) if np.ptp(t.X[:, i]) > 0}
    # the hits group keeps its positions as zeros since #281 removed the subgraph behind it
    assert {c for g in LEAVES.values() for c in g.columns} - varied == set(LEAVES["hits"].columns)
    assert len(tabs["fast_pruned"].y) < len(tabs["unpruned"].y)  # pruning dropped candidates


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
    assert digest(fx) != FEATURE_DIGESTS[FEATURE_VERSION]


def test_a_changed_pruning_moves_the_digest(fx, monkeypatch):
    monkeypatch.setattr("lince.ranking.disambiguate.keep_best", _keep_one_less)
    assert digest(fx) != FEATURE_DIGESTS[FEATURE_VERSION]


class _Numpy:
    """``numpy`` with one function replaced, patched in as one module's ``np``."""

    def __init__(self, **over):
        self.over = over

    def __getattr__(self, name):
        return self.over.get(name) or getattr(np, name)


def _ties_reversed(a, kind=None):
    """``argsort`` with tied values in descending index order. Not ``kind="quicksort"``: on x86-64
    numpy's quicksort kept ties in index order, so the digest did not move (#301)."""
    a = np.asarray(a)
    return len(a) - 1 - np.argsort(a[::-1], kind="stable")


def _reversed_nonzero(a):
    return np.flatnonzero(a)[::-1]


@pytest.mark.parametrize(
    ("module", "over"),
    [
        ("lince.index.candidates", {"log1p": lambda x: np.log(x + 2)}),  # dense popularity weight
        ("lince.index.candidates", {"argsort": _ties_reversed}),  # dense pool and retrieval ties
        ("lince.index.candidates", {"flatnonzero": _reversed_nonzero}),  # dense top-k ties
        ("lince.features.columns", {"argsort": _ties_reversed}),  # mw top-k ties
    ],
)
def test_a_changed_order_or_weight_moves_the_digest(fx, monkeypatch, module, over):
    monkeypatch.setattr(f"{module}.np", _Numpy(**over))
    assert digest(fx) != FEATURE_DIGESTS[FEATURE_VERSION]


def test_a_changed_coref_slice_moves_the_digest(fx, monkeypatch):
    orig = Candidates._add_coref

    def one_more(self, *args):
        self.s = dataclasses.replace(self.s, coref_k=self.s.coref_k + 1)
        return orig(self, *args)

    monkeypatch.setattr(Candidates, "_add_coref", one_more)
    assert digest(fx) != FEATURE_DIGESTS[FEATURE_VERSION]
