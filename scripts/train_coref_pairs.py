"""Fit and score the pairwise mention coreference model on AIDA (config D's coref_pair.cbm).

    uv run python scripts/train_coref_pairs.py top KB OUT.json   # top prior entity per surface (KB lock)
    uv run python scripts/train_coref_pairs.py fit TOP.json MODEL.cbm REPORT_DIR [SEED]

A pair is positive when both mentions carry the same non-NIL gold. The model trains on train and
stops early on testa; the direct-link and closure thresholds are the testa F1 maxima. "agdistis"
is ``heuristic_expansion`` as candidate generation applies it, "tokens" the token-suffix rule;
both rules (and the model's closure) also link mentions with the same folded text, which share
candidates without any rule.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from lince.core.text import heuristic_expansion
from lince.features.cache import load_docs
from lince.index.coref import (
    PAIR_FEATURES,
    fold,
    link_probability,
    pair_features,
    token_links,
)

SPLITS = ("train", "testa")


def top_prior(kb_path: str, out: str) -> None:
    from lince.kb.store import KnowledgeBase

    surfaces = sorted({m.surface for s in SPLITS for d in load_docs(s) for m in d.mentions})
    kb = KnowledgeBase(kb_path, read_only=True)
    t = time.time()
    res = kb.prior(surfaces, k=1)
    top = {s: (r[0][0] if r else -1) for s, r in zip(surfaces, res, strict=True)}
    Path(out).write_text(json.dumps(top))
    print(
        f"{len(surfaces)} surfaces, {sum(v >= 0 for v in top.values())} with a prior, "
        f"{time.time() - t:.1f}s"
    )


def _gold(m) -> str:
    return m.gold if m.gold and "NME" not in m.gold else ""


def _rows(split: str, top: dict[str, int]):
    docs = load_docs(split)
    x, y, idx = [], [], []
    for di, d in enumerate(docs):
        pairs, feats = pair_features(d.mentions, [top.get(m.surface, -1) for m in d.mentions])
        for (i, j), f in zip(pairs, feats, strict=True):
            gi, gj = _gold(d.mentions[i]), _gold(d.mentions[j])
            x.append(f)
            y.append(int(bool(gi) and gi == gj))
            idx.append((di, i, j))
    return docs, x, np.array(y), idx


def _agdistis_links(mentions) -> set[tuple[int, int]]:
    order = sorted(range(len(mentions)), key=lambda i: len(mentions[i].surface), reverse=True)
    seen: list[str] = []
    label = {i: heuristic_expansion(seen, mentions[i].surface) for i in order}
    out = set()
    for i, lab in label.items():
        if lab != mentions[i].surface:
            out |= {(min(i, j), max(i, j)) for j, m in enumerate(mentions) if m.surface == lab}
    return out


def _same_text(mentions) -> set[tuple[int, int]]:
    f = [fold(m.surface) for m in mentions]
    return {(i, j) for i in range(len(f)) for j in range(i + 1, len(f)) if f[i] and f[i] == f[j]}


def _closure(n: int, links: set[tuple[int, int]]) -> set[tuple[int, int]]:
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in links:
        parent[find(i)] = find(j)
    return {(i, j) for i in range(n) for j in range(i + 1, n) if find(i) == find(j)}


def _prf(pred: set, gold: set) -> dict[str, float]:
    tp = len(pred & gold)
    p = tp / max(1, len(pred))
    r = tp / max(1, len(gold))
    return {"P": p, "R": r, "F1": 2 * p * r / max(1e-9, p + r), "pred": len(pred)}


def _by_doc(idx, keep) -> dict[int, set[tuple[int, int]]]:
    out: dict[int, set[tuple[int, int]]] = {}
    for (d, i, j), k in zip(idx, keep, strict=True):
        if k:
            out.setdefault(d, set()).add((i, j))
    return out


def _flat(per_doc: dict[int, set]) -> set:
    return {(d, i, j) for d, s in per_doc.items() for i, j in s}


def _score_rules(docs, gold: set) -> dict[str, dict]:
    ag = {d: _agdistis_links(doc.mentions) | _same_text(doc.mentions) for d, doc in enumerate(docs)}
    tk = {
        d: {(min(i, j), max(i, j)) for i, (j, _) in token_links(doc.mentions).items()}
        | _same_text(doc.mentions)
        for d, doc in enumerate(docs)
    }
    same = {d: _same_text(doc.mentions) for d, doc in enumerate(docs)}
    return {
        "same text only": _prf(_flat(same), gold),
        "agdistis (substring)": _prf(_flat(ag), gold),
        "tokens (suffix, PER guard)": _prf(_flat(tk), gold),
    }


def _best_threshold(score, fn) -> tuple[float, dict]:
    best = (0.5, fn(0.5))
    for t in np.arange(0.05, 0.96, 0.05):
        r = fn(float(t))
        if r["F1"] > best[1]["F1"]:
            best = (float(t), r)
    return best


def fit(top_path: str, model_path: str, report_dir: str, seed: int = 0) -> None:
    top = json.loads(Path(top_path).read_text())
    _, xt, yt, _ = _rows("train", top)
    docs, xa, ya, ia = _rows("testa", top)
    t = time.time()
    model = CatBoostClassifier(
        iterations=1000,
        depth=6,
        learning_rate=0.1,
        od_type="Iter",
        od_wait=50,
        random_seed=seed,
        verbose=False,
        thread_count=8,
    )
    model.fit(xt, yt, eval_set=(xa, ya), use_best_model=True)
    fit_s = time.time() - t
    t = time.time()
    p = np.array(link_probability(model, xa))
    infer_s = time.time() - t
    gold = _flat(_by_doc(ia, ya))
    t_direct, direct = _best_threshold(p, lambda th: _prf(_flat(_by_doc(ia, p >= th)), gold))

    def closure_at(th: float) -> dict:
        links = _by_doc(ia, p >= th)
        return _prf(
            _flat(
                {d: _closure(len(docs[d].mentions), links.get(d, set())) for d in range(len(docs))}
            ),
            gold,
        )

    t_close, closed = _best_threshold(p, closure_at)
    rows = _score_rules(docs, gold)
    rows[f"model, direct (t={t_direct:.2f})"] = direct
    rows[f"model, closure (t={t_close:.2f})"] = closed
    model.save_model(model_path)
    imp = sorted(
        zip(PAIR_FEATURES, model.get_feature_importance(), strict=True), key=lambda r: -r[1]
    )
    out = {
        "seed": seed,
        "train_pairs": len(yt),
        "train_pos": int(yt.sum()),
        "testa_pairs": len(ya),
        "testa_pos": int(ya.sum()),
        "iterations": model.get_best_iteration(),
        "fit_s": fit_s,
        "testa_infer_s": infer_s,
        "testa_docs": len(docs),
        "model_bytes": Path(model_path).stat().st_size,
        "t_direct": t_direct,
        "t_closure": t_close,
        "rows": rows,
        "importance": imp,
    }
    Path(report_dir).mkdir(parents=True, exist_ok=True)
    Path(report_dir, f"pairwise_s{seed}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "importance"}, indent=1))


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "top":
        top_prior(*args)
    else:
        fit(args[0], args[1], args[2], int(args[3]) if len(args) > 3 else 0)
