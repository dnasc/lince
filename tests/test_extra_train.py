"""``extra_train``: corpora whose rows are appended to the train split for one variant (issue #4)."""

import json
from pathlib import Path

import numpy as np
import pytest

from lince.experiments.runner import run_experiment
from lince.experiments.scoring import concat_tables
from lince.experiments.spec import ExperimentError, parse_experiment
from lince.features.cache import Table
from lince.project.builder import build_project
from lince.project.project import Project
from lince.project.training import build_prior, train_project

TOY = Path(__file__).parent.parent / "examples" / "toy_kg"


def _table(doc: str, n: int, cols=("a", "b")) -> Table:
    return Table(
        np.ones((n, len(cols))),
        np.r_[1, np.zeros(n - 1, dtype=int)],
        [f"{doc}:0"] * n,
        [(doc, 0, "g")] * n,
        [(0, n, [(0, e) for e in range(n)])],
        cols,
        1,
        1,
        {"key": {"doc": doc}},
    )


def test_concat_tables_shifts_segments_and_sums_counts():
    t = concat_tables([_table("d1", 3), _table("d2", 2)])
    assert t.X.shape == (5, 2) and t.y.tolist() == [1, 0, 0, 1, 0]
    assert [(lo, hi) for lo, hi, _ in t.segs] == [(0, 3), (3, 5)]
    assert t.groups[-1] == "d2:0" and (t.n_inkb, t.n_mentions) == (2, 2)
    assert t.meta["concat"] == [{"doc": "d1"}, {"doc": "d2"}]


def test_concat_tables_refuses_other_columns_and_shared_documents():
    with pytest.raises(ValueError, match="different columns"):
        concat_tables([_table("d1", 2), _table("d2", 2, ("a", "c"))])
    with pytest.raises(ValueError, match="more than one table"):
        concat_tables([_table("d1", 2), _table("d1", 2)])


def test_parse_extra_train():
    exp = parse_experiment(
        {"name": "x", "variants": [{"name": "anchors", "extra_train": "a.jsonl.gz"}]}
    )
    base, v = exp.variants
    assert v.extra_train == ("a.jsonl.gz",) and base.extra_train == ()
    assert v.noop_of is None and v.columns == base.columns and v.extraction == base.extraction
    with pytest.raises(ExperimentError, match="second_pass"):
        parse_experiment(
            {"name": "x", "variants": [{"name": "a", "extra_train": "a", "second_pass": True}]}
        )


def _one_mention_docs(src: Path, dst: Path) -> None:
    """Each mention of ``src`` as its own document, the shape of the anchor corpus."""
    out = []
    for line in src.read_text().splitlines():
        d = json.loads(line)
        for k, m in enumerate(d["mentions"]):
            m = {kk: vv for kk, vv in m.items() if kk != "tag"}
            out.append({"id": f"x{d['id']}:{k}", "text": d["text"], "mentions": [m]})
    dst.write_text("\n".join(json.dumps(d) for d in out) + "\n")


def test_toy_extra_train_end_to_end(tmp_path):
    root = tmp_path / "project"
    proj, _ = build_project(TOY / "config.yaml", root, log=lambda _m: None)
    c = TOY / "corpus"
    build_prior(proj, [c / "train.jsonl"])
    train_project(
        proj, c / "train.jsonl", c / "dev.jsonl", log=lambda _m: None, iterations=30,
        prior_folds=2, threads=2,
    )  # fmt: skip
    extra = tmp_path / "extra.jsonl"
    _one_mention_docs(c / "test.jsonl", extra)
    raw = {
        "name": "toy_extra",
        "project": str(Project.open(root).root),
        "variants": [{"name": "anchors", "extra_train": str(extra)}],
        "seeds": [0],
        "splits": {
            "train": str(c / "train.jsonl"),
            "select": str(c / "dev.jsonl"),
            "report": [],
        },
        "catboost": {"iterations": 30, "threads": 2},
        "tag_dropout": 0.0,
    }
    kw = {"work_dir": tmp_path / "work", "cache_root": tmp_path / "fc", "log": lambda *_: None}
    res = run_experiment(parse_experiment(raw), out_dir=tmp_path / "out", **kw)
    base, anchors = (v["runs"][0] for v in res["variants"])
    assert anchors["train_rows"] > base["train_rows"] > 0
    assert res["meta"]["cache"]["extract"] == 3  # train, dev, extra
    alone = dict(raw, variants=[])
    res2 = run_experiment(parse_experiment(alone), out_dir=tmp_path / "out2", **kw)
    assert res2["variants"][0]["runs"][0] == base  # the base run is cached under the same name
