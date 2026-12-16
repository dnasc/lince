"""The DuckDB prior equals the dict merge it replaced (``reference_prior``), on the toy KG."""

import math
import shutil
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from lince.core.document import Document, Mention
from lince.core.text import label_key
from lince.corpus.format import read_corpus
from lince.project.builder import build_project
from lince.project.prior import corpus_counts, fold_priors, load_prior
from lince.project.project import Project
from lince.project.training import build_prior

TOY = Path(__file__).parent.parent / "examples" / "toy_kg"
EX = "http://example.org/kg/resource/"


def reference_prior(kb, docs, weight: float) -> dict[str, tuple[set[str], dict[str, float]]]:
    """key -> (surfaces with the largest summed count, {uri: count}): the merge before #187."""
    deg = kb.in_degree()
    rows = (
        kb.con.cursor()
        .execute(
            "SELECT DISTINCT l.label, l.entity, e.uri FROM labels l JOIN entities e ON e.id = l.entity"
        )
        .fetchall()
    )
    aliases = {(s, u): weight * (1.0 + math.log1p(float(deg[e]))) for s, e, u in rows}
    freq: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    tot: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for part in (aliases if weight > 0 else {}, dict(corpus_counts(docs))):
        for (surface, uri), n in part.items():
            k = label_key(surface)
            if k:
                tot[k][uri] += n
                freq[k][surface] += n
    out = {}
    for k, f in freq.items():
        top = max(f.values())
        out[k] = ({s for s, n in f.items() if math.isclose(n, top, rel_tol=1e-12)}, dict(tot[k]))
    return out


def written(path) -> dict[str, tuple[str, dict[str, float]]]:
    out: dict[str, tuple[str, dict[str, float]]] = {}
    for r in pq.read_table(path).to_pylist():
        k = label_key(r["mention"])
        mention, counts = out.setdefault(k, (r["mention"], {}))
        assert mention == r["mention"], f"two mentions for key {k!r}"
        counts[r["qid"]] = r["count"]
    return out


def assert_same(got, ref) -> None:
    assert got.keys() == ref.keys()
    for k, (mention, counts) in got.items():
        tops, want = ref[k]
        assert mention in tops, (k, mention, tops)
        assert counts.keys() == want.keys(), k
        for uri, n in counts.items():
            assert n == pytest.approx(want[uri], rel=1e-12), (k, uri)


@pytest.fixture(scope="module")
def project(tmp_path_factory) -> Project:
    root = tmp_path_factory.mktemp("prior") / "project"
    proj, _ = build_project(TOY / "config.yaml", root, only=["kb"], log=lambda _m: None)
    return proj


def tricky_docs() -> list[Document]:
    """Accents, punctuation-only surfaces, a URI outside the KB and case variants of one key."""
    text = "São Paulo, sao paulo, SÃO-PAULO e ... e Atlântida."
    ms = [
        Mention(0, 9, "São Paulo", EX + "estado_sao_paulo"),
        Mention(11, 21, "sao paulo", EX + "estado_sao_paulo"),
        Mention(23, 32, "SÃO-PAULO", EX + "cidade_sao_paulo"),
        Mention(35, 38, "...", EX + "estado_sao_paulo"),
        Mention(41, 50, "Atlântida", EX + "nao_existe"),
        Mention(41, 50, "Atlântida", None),
    ]
    return [Document("t", text, ms)]


@pytest.mark.parametrize("weight", [0.1, 0.0])
def test_prior_equals_the_dict_merge(project, tmp_path, weight):
    docs = read_corpus(TOY / "corpus" / "train.jsonl") + tricky_docs()
    kb = project.kb(read_only=False, load_index=False)
    try:
        ref = reference_prior(kb, docs, weight)
        out = load_prior(kb, docs, tmp_path / "prior.parquet", weight)
        pem = kb.con.execute("SELECT key, entity, count, p FROM pem").fetchall()
    finally:
        kb.close()
    got = written(tmp_path / "prior.parquet")
    assert_same(got, ref)
    assert out["rows"] == sum(len(c) for _, c in got.values())
    assert out["corpus_mentions"] == sum(1 for d in docs for m in d.mentions if m.gold)
    assert len({k for k, *_ in pem}) == out["keys"] and len(pem) == out["pairs"]
    by_key: dict[str, float] = defaultdict(float)
    for k, _, _, p in pem:
        by_key[k] += p
    assert all(s == pytest.approx(1.0) for s in by_key.values())
    assert not list(tmp_path.glob(".aliases*"))


def test_folds_share_one_alias_file(project, tmp_path):
    docs = read_corpus(TOY / "corpus" / "train.jsonl")
    sets = [docs[::2], docs[1::2]]
    path = tmp_path / "fold.parquet"
    kb = project.kb(read_only=False, load_index=False)
    try:
        seen = []
        for out in fold_priors(kb, iter(sets), path, 0.1):
            seen.append(sorted(tmp_path.glob(".fold_aliases.parquet")))
            assert_same(written(path), reference_prior(kb, sets[len(seen) - 1], 0.1))
            assert out["corpus_mentions"] > 0
    finally:
        kb.close()
    assert [len(s) for s in seen] == [1, 1] and not list(tmp_path.glob(".fold_aliases*"))


def test_build_prior_gives_the_same_summary_twice(project, tmp_path):
    root = tmp_path / "copy"
    shutil.copytree(project.root, root)
    proj = Project.open(root)
    train = TOY / "corpus" / "train.jsonl"
    first = build_prior(proj, [train])
    again = build_prior(Project.open(root), [train])
    assert first["summary"] == again["summary"] and "linked mentions" in first["summary"]
