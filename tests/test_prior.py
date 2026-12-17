"""The DuckDB prior against a dict merge keyed like lookup (``reference_prior``), on the toy KG."""

import math
import shutil
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from lince.core.document import Document, Mention
from lince.core.text import label_key, sql_key
from lince.corpus.format import read_corpus
from lince.project import prior as prior_mod
from lince.project.builder import build_project
from lince.project.prior import corpus_counts, fold_priors, load_prior
from lince.project.project import Project
from lince.project.training import build_prior

TOY = Path(__file__).parent.parent / "examples" / "toy_kg"
EX = "http://example.org/kg/resource/"


def reference_prior(kb, docs, weight: float) -> dict[str, tuple[set[str], dict[str, float]]]:
    """key -> (surfaces with the largest summed count, {uri: count}), keyed like lookup."""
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
            k = sql_key(surface)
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
        k = sql_key(r["mention"])
        mention, counts = out.setdefault(k, (r["mention"], {}))
        assert mention == r["mention"], f"two mentions for key {k!r}"
        counts[r["qid"]] = r["count"]
    return out


def assert_same(got, ref) -> None:
    assert got.keys() == ref.keys()
    for k, (mention, counts) in got.items():
        tops, want = ref[k]
        assert mention == min(tops), (k, mention, tops)
        assert counts.keys() == want.keys(), k
        for uri, n in counts.items():
            assert n == pytest.approx(want[uri], rel=1e-12), (k, uri)


@pytest.fixture(scope="module")
def project(tmp_path_factory) -> Project:
    root = tmp_path_factory.mktemp("prior") / "project"
    proj, _ = build_project(TOY / "config.yaml", root, only=["kb"], log=lambda _m: None)
    return proj


def tricky_docs() -> list[Document]:
    """Accents, punctuation-only surfaces, a URI outside the KB, case variants of one key, an exact
    tie between two surfaces and compatibility characters that ``label_key`` would fold."""
    text = "São Paulo, sao paulo, SÃO-PAULO e ... e Atlântida. tie break, Tie-Break, ﬁsh, fish, ™."
    ms = [
        Mention(0, 9, "São Paulo", EX + "estado_sao_paulo"),
        Mention(11, 21, "sao paulo", EX + "estado_sao_paulo"),
        Mention(23, 32, "SÃO-PAULO", EX + "cidade_sao_paulo"),
        Mention(35, 38, "...", EX + "estado_sao_paulo"),
        Mention(41, 50, "Atlântida", EX + "nao_existe"),
        Mention(41, 50, "Atlântida", None),
        Mention(52, 61, "tie break", EX + "cidade_sao_paulo"),
        Mention(63, 72, "Tie-Break", EX + "estado_sao_paulo"),
        Mention(74, 78, "ﬁsh", EX + "estado_sao_paulo"),
        Mention(80, 84, "fish", EX + "cidade_sao_paulo"),
        Mention(86, 87, "™", EX + "estado_sao_paulo"),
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
    assert got["tiebreak"][0] == "Tie-Break" == min(ref["tiebreak"][0])
    # label_key folds these into "fish" and "tm"; lookup (sql_key) keeps "ﬁsh" and drops "™".
    assert label_key("ﬁsh") == "fish" and label_key("™") == "tm"
    assert got["ﬁsh"][1].keys() == {EX + "estado_sao_paulo"}
    assert got["fish"][1].keys() == {EX + "cidade_sao_paulo"} and "tm" not in got
    assert out["rows"] == sum(len(c) for _, c in got.values())
    assert out["corpus_mentions"] == sum(1 for d in docs for m in d.mentions if m.gold)
    assert len({k for k, *_ in pem}) == out["keys"] and len(pem) == out["pairs"]
    by_key: dict[str, float] = defaultdict(float)
    for k, _, _, p in pem:
        by_key[k] += p
    assert all(s == pytest.approx(1.0) for s in by_key.values())
    assert not list(tmp_path.glob(".bounded*"))


def test_the_pem_table_equals_one_loaded_on_the_kb(project, tmp_path):
    docs = read_corpus(TOY / "corpus" / "train.jsonl") + tricky_docs()
    sql = "SELECT key, entity, count, p FROM pem ORDER BY key, entity"
    kb = project.kb(read_only=False, load_index=False)
    try:
        load_prior(kb, docs, tmp_path / "prior.parquet", 0.1)
        bounded_rows = kb.con.execute(sql).fetchall()
        kb.load_pem(tmp_path / "prior.parquet", prefix="")
        rows = kb.con.execute(sql).fetchall()
    finally:
        kb.close()
    # p is a parallel float sum, so its last bit depends on the order rows reach it
    assert [r[:3] for r in rows] == [r[:3] for r in bounded_rows] and rows
    assert [r[3] for r in rows] == pytest.approx([r[3] for r in bounded_rows], rel=1e-12)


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


def test_the_merge_runs_on_its_own_instance(project, tmp_path, monkeypatch):
    seen = []
    write_prior = prior_mod.write_prior

    def spy(b, *args):
        seen.append((b.con.execute(SETTINGS).fetchall()[0], kb.con.execute(SETTINGS).fetchall()[0]))
        return write_prior(b, *args)

    monkeypatch.setattr(prior_mod, "write_prior", spy)
    kb = project.kb(read_only=False, load_index=False)
    try:
        kb.con.execute("SET memory_limit = '3GB'")
        kb.con.execute("SET threads = 3")
        before = kb.con.execute(SETTINGS).fetchall()[0]
        load_prior(kb, [], tmp_path / "prior.parquet", 0.1, "1GB")
        load_prior(kb, [], tmp_path / "prior.parquet", 0.1, "1GB")
        after = kb.con.execute(SETTINGS).fetchall()[0]
    finally:
        kb.close()
    assert seen == [(("953.6 MiB", 2), before)] * 2 and after == before == ("2.7 GiB", 3)


def test_the_index_is_built_after_the_bounded_instance_closes(project, tmp_path, monkeypatch):
    open_dirs = []
    index_pem = prior_mod.index_pem

    def spy(c, t0):
        open_dirs.append(list(tmp_path.glob(".bounded*")))
        return index_pem(c, t0)

    monkeypatch.setattr(prior_mod, "index_pem", spy)
    kb = project.kb(read_only=False, load_index=False)
    try:
        out = load_prior(kb, [], tmp_path / "prior.parquet", 0.1)
        indexed = kb.con.execute(
            "SELECT count(*) FROM duckdb_indexes() WHERE index_name = 'idx_pem_key'"
        ).fetchall()
    finally:
        kb.close()
    assert open_dirs == [[]] and indexed == [(1,)] and out["pairs"] > 0


SETTINGS = "SELECT current_setting('memory_limit'), current_setting('threads')"
