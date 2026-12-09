import numpy as np

from lince.artefacts.types import (
    MentionTyper,
    TypeIndex,
    ancestor_closure,
    build_vocab,
    mention_texts,
    type_columns,
)

PARENTS = {
    "club": ["org"],
    "org": ["entity"],
    "city": ["place"],
    "place": ["entity"],
    "loop_a": ["loop_b"],
    "loop_b": ["loop_a"],
}


def test_closure_hops_and_cycles():
    c = ancestor_closure(PARENTS, ["club", "loop_a"], hops=2)
    assert c["club"] == {"club", "org", "entity"}
    assert ancestor_closure(PARENTS, ["club"], hops=1)["club"] == {"club", "org"}
    assert c["loop_a"] == {"loop_a", "loop_b"}  # terminates


def test_build_vocab_prunes_generic_rare_and_frequent():
    classes = ["club", "city", "rare", "Q35120"]
    closure = ancestor_closure({**PARENTS, "city": ["place", "Q35120"]}, classes)
    pairs = (
        [(e, "club") for e in range(1, 31)] + [(e, "city") for e in range(31, 41)] + [(41, "rare")]
    )
    vocab, indptr, indices = build_vocab(
        pairs, closure, n_entities=45, size=10, min_count=5, max_frac=0.9
    )
    # entity (covers everything), Q35120 (generic) and rare (1 entity) are dropped
    assert set(vocab) == {"club", "org", "city", "place"}
    assert vocab[0] == "club" and vocab[1] == "org"  # by frequency, ties by id
    idx = TypeIndex(vocab, indptr, indices)
    assert [vocab[t] for t in idx.types(1)] == ["club", "org"]
    assert sorted(vocab[t] for t in idx.types(35)) == ["city", "place"]
    assert len(idx.types(41)) == 0 and len(idx.types(0)) == 0 and len(idx.types(45)) == 0
    assert indptr.shape == (47,)


def test_build_vocab_max_frac_drops_generic_classes():
    closure = ancestor_closure(PARENTS, ["club", "city"])
    pairs = [(e, "club") for e in range(1, 31)] + [(e, "city") for e in range(31, 41)]
    vocab, _, _ = build_vocab(pairs, closure, 40, size=10, min_count=1, max_frac=0.5)
    assert (
        "club" not in vocab and "org" not in vocab and "entity" not in vocab
    )  # 75% of the entities
    assert {"city", "place"} <= set(vocab)


def test_mention_texts_windows():
    text = "alpha beta gamma delta Boston won the game on friday night at home"
    s = text.index("Boston")
    win, surf, left, right = mention_texts(text, s, s + 6, window=20, near=2)
    assert surf == "Boston" and left == "gamma delta" and right == "won the"
    assert "Boston" in win and len(win) <= 6 + 40


def _index():
    vocab = ["team", "city", "org"]
    # entity 1: team+org, entity 2: city, entity 3: untyped
    indptr = np.array([0, 0, 2, 3, 3])
    indices = np.array([0, 2, 1], dtype=np.int16)
    return TypeIndex(vocab, indptr, indices)


def test_type_columns_prefers_matching_types():
    idx = _index()
    prob = np.array(
        [[0.9, 0.05, 0.8], [0.05, 0.9, 0.1]]
    )  # mention 0 looks like a team, 1 like a city
    cm = np.array([0, 0, 0, 1, 1])
    ent = np.array([1, 2, 3, 1, 2])
    cols = type_columns(prob, cm, ent, idx, [(0, 3), (3, 5)])
    assert cols["type_sum"][0] > cols["type_sum"][1]
    assert cols["type_ll"][0] > cols["type_ll"][1]
    assert cols["type_cos"][0] > cols["type_cos"][1]
    assert cols["type_max"][0] == 0.9
    assert abs(cols["type_mean"][0] - 0.85) < 1e-9
    assert cols["type_ll_gap"][0] == 0 and cols["type_ll_gap"][1] > 0
    # untyped candidate: unknown, never a mismatch
    assert cols["type_n"][2] == 0 and cols["type_ll"][2] == -1 and cols["type_ll_gap"][2] == -1
    assert cols["type_ll"][3] < cols["type_ll"][4]
    assert cols["type_n"].tolist() == [2, 1, 0, 2, 1]


def test_mention_typer_forward_and_load(tmp_path):
    rng = np.random.default_rng(0)
    w1, b1, w2, b2 = (
        rng.normal(size=(8, 4)),
        rng.normal(size=4),
        rng.normal(size=(4, 3)),
        rng.normal(size=3),
    )
    t = MentionTyper(w1, b1, w2, b2, {})
    x = rng.normal(size=(5, 8)).astype(np.float32)
    p = t.predict(x)
    assert p.shape == (5, 3) and ((p > 0) & (p < 1)).all()
    ref = 1 / (1 + np.exp(-(np.maximum(x @ w1 + b1, 0) @ w2 + b2)))
    assert np.allclose(p, ref, atol=1e-5)
    np.savez(tmp_path / "weights.npz", w1=w1, b1=b1, w2=w2, b2=b2)
    (tmp_path / "card.json").write_text("{}")
    assert np.allclose(MentionTyper.load(tmp_path).predict(x), p)
