"""Extract stage-2 feature tables for the neural spike (the only step that loads the KB).

    PYTHONPATH=src python bench/neural_extract.py

Uses the exact settings of config D (+ every graph group and doc features, i.e. the all-groups cache of
bench/train_ranker.py) and writes data/spike/{split}.pkl = (X, y, groups, keys, segs, n_inkb).
Train features are reused from the main checkout's cache (identical build); testa / testb are rebuilt
WITHOUT tag dropout (as at serving), plus testa with dropout 0.3 as a consistency check.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from train_ranker import build

from lince.adapters import WIKIDATA
from lince.aida import read_aida
from lince.disambiguate import Disambiguator, Settings
from lince.graphfeat import GROUPS
from lince.kb import KnowledgeBase

CARD = "data/kb/ranker_combo_D_s0.cbm.json"
CACHE = "/Users/daniel/Documents/projects/data-ml/lince/.tmp/featcache/"


def count_inkb(kb, docs) -> int:
    known = set(kb.ids({m.gold for dd in docs for m in dd.mentions if m.gold}))
    return sum(1 for dd in docs for m in dd.mentions if m.gold in known)


def main() -> None:
    d = json.loads(Path(CARD).read_text())["settings"]
    d = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}
    d.update(
        algorithm="hits",
        model_path=None,
        doc_context=True,
        graph_extra=tuple(GROUPS),
        drop_features=(),
    )
    kb = KnowledgeBase("data/kb/wd5m.duckdb", WIKIDATA, read_only=True)
    kb.load_index()
    dis = Disambiguator(kb, Settings(**d))
    names = dis.feature_names()
    print(len(names), names, flush=True)
    out = Path("data/spike")
    out.mkdir(parents=True, exist_ok=True)
    (out / "feature_names.json").write_text(json.dumps(names))
    chk = pickle.loads(Path(CACHE + "testa_98edaf14d865c22b.pkl").read_bytes())
    mine = build(dis, kb, "testa", 0.3, "full", cache=False)
    print(
        "testa dropout-0.3 matches cache:",
        chk[0].shape == mine[0].shape and np.allclose(chk[0], mine[0], atol=1e-4, equal_nan=True),
        flush=True,
    )
    for split in ("testa", "testb", "train"):
        if split == "train":
            continue  # train comes from the cache
        r = build(dis, kb, split, 0.0, "full", cache=False)
        docs = read_aida(split)
        n_inkb = count_inkb(kb, docs)
        (out / f"{split}.pkl").write_bytes(pickle.dumps((*r, n_inkb)))
        print(split, "in-KB mentions", n_inkb, flush=True)
    # train in-KB mention count
    docs = read_aida("train")
    n = count_inkb(kb, docs)
    (out / "train_n_inkb.json").write_text(json.dumps(n))


if __name__ == "__main__":
    main()
