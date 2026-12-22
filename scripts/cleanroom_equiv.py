"""Clean-room equivalence harness (#271, #281): what candidate generation and the classic graph
stage produce, to compare a clean-room reimplementation with the code it replaces.

    python -I scripts/cleanroom_equiv.py dump OUT_DIR [--kb wd5m|dbp]   # under the KB lock
    python -I scripts/cleanroom_equiv.py ngram OUT_DIR                  # no KB
    python -I scripts/cleanroom_equiv.py classic OUT_DIR [--kb wd5m|dbp] # under the KB lock
    python -I scripts/cleanroom_equiv.py features OUT_DIR CARD          # under the KB lock
    python -I scripts/cleanroom_equiv.py compare BASELINE_DIR NEW_DIR

``dump`` writes, per settings profile and split, every mention's normalised label, its candidate
list in order, its candidate metadata (source flags, string similarity) and its priors, and once
per KB the label-side table: each candidate label the two search passes return, normalised, with
its similarity to the query. ``ngram`` pins ``ngram_similarity``, ``preprocess``,
``clean_corporation_affix`` and ``heuristic_expansion`` on a fixed sample, in Python and in the
Rust extension. ``classic`` writes, per classic profile and split, every mention's ranked
candidates with their scores and the subgraph size. ``features`` writes the sha256 of each
document's ranker feature matrix under a card's settings, computed without the feature cache.
``compare`` reports the first differences per file and exits 1 on any.
"""

from __future__ import annotations

import gzip
import json
import random
import sys
import time
from pathlib import Path

SPLITS = ("train", "testa", "testb", "kore50", "reuters128")
TOKEN_LIMIT = 2000  # the token search's default row limit
KBS = {"wd5m": "data/kb/wd5m.duckdb", "dbp": "data/kb/dbp_full_2016-10.duckdb"}


def _profiles(kb: str) -> dict:
    from lince.core.settings import Settings

    if kb == "dbp":
        return {
            "dbp_classic": Settings(),
            "dbp_classic_common": Settings(common_entities=True),
            "dbp_extras": Settings(acronym=True, stem_fallback=True, partial_names_k=3),
        }
    d = {"fuzzy_kind": 0, "common_entities": True, "prior_k": 30}
    return {
        "wd_classic": Settings(fuzzy_kind=0),
        "wd_d_expand": Settings(**d),
        "wd_d_coref": Settings(
            **d,
            heuristic_expansion=False,
            coref=True,
            coref_links="model",
            coref_model_path="data/kb/coref_pair.cbm",
            coref_threshold=0.35,
        ),
        "wd_extras": Settings(**d, acronym=True, stem_fallback=True, partial_names_k=3),
    }


CLASSIC_SPLITS = SPLITS


def _classic_profiles(kb: str) -> dict:
    from lince.core.settings import Settings

    base = {"algorithm": "hits", "graph_mode": "bfs"}
    if kb == "dbp":
        return {
            f"dbp_{alg}": Settings(**{**base, "algorithm": alg})
            for alg in ("hits", "pagerank", "coherence")
        } | {"dbp_hits_common": Settings(**base, common_entities=True)}
    wd = {**base, "fuzzy_kind": 0, "common_entities": True, "max_out_degree": 200}
    return {
        f"wd_{alg}": Settings(**{**wd, "algorithm": alg})
        for alg in ("hits", "pagerank", "coherence")
    } | {
        "wd_hybrid": Settings(**{**wd, "algorithm": "hybrid", "prior_k": 30}),
        "wd_prior": Settings(**{**wd, "algorithm": "prior", "prior_k": 30}),
        "wd_hits_depth1": Settings(**{**wd, "max_depth": 1}),
    }


def _classic_rows(dis, docs):
    for d in docs:
        results, tr = dis.run(d)
        yield {
            "doc": d.id,
            "subgraph": [tr.n_candidates, tr.subgraph_nodes, tr.subgraph_edges],
            "mentions": [
                {"start": r.mention.start, "end": r.mention.end, "uri": r.uri, "score": float(r.score),
                 "ranked": [[u, float(v)] for u, v in r.candidates]}
                for r in results
            ],
        }  # fmt: skip


def classic(out: Path, kb_name: str) -> None:
    from lince.features.cache import load_docs
    from lince.kb.store import KnowledgeBase
    from lince.ranking.disambiguate import Disambiguator

    kb = KnowledgeBase(KBS[kb_name], read_only=True)
    kb.load_index()
    for name, s in _classic_profiles(kb_name).items():
        dis = Disambiguator(kb, s)
        for sp in CLASSIC_SPLITS:
            t = time.time()
            n = _write(out / "classic" / name / f"{sp}.jsonl.gz", _classic_rows(dis, load_docs(sp)))
            print(name, sp, n, round(time.time() - t, 1), flush=True)
    kb.close()


def features(out: Path, card: str) -> None:
    import hashlib

    from lince.features.cache import load_docs
    from lince.kb.store import KnowledgeBase
    from lince.ranking.disambiguate import Disambiguator
    from lince.ranking.modelcard import serving_settings

    s = serving_settings(card)
    kb = KnowledgeBase(KBS["wd5m"], read_only=True)
    kb.load_index()
    dis = Disambiguator(kb, s)
    for sp in ("train", "testa", "kore50", "reuters128"):
        t = time.time()

        def rows(sp=sp):
            for d in load_docs(sp):
                pairs, x = dis.features(d)
                yield {"doc": d.id, "pairs": [[int(m), int(e)] for m, e in pairs],
                       "shape": list(x.shape), "dtype": str(x.dtype),
                       "sha256": hashlib.sha256(x.tobytes()).hexdigest()}  # fmt: skip

        n = _write(out / "features" / Path(card).stem / f"{sp}.jsonl.gz", rows())
        print("features", sp, n, round(time.time() - t, 1), flush=True)
    kb.close()


def mention_labels(doc, s) -> list[str]:
    """The normalised label of each mention, from the public text functions."""
    from lince.core.text import clean_corporation_affix, heuristic_expansion, preprocess

    order = sorted(
        range(len(doc.mentions)), key=lambda i: len(doc.mentions[i].surface), reverse=True
    )
    seen: list[str] = []
    out = [""] * len(doc.mentions)
    for i in order:
        m = doc.mentions[i]
        label = doc.text[m.start : m.end]
        if s.heuristic_expansion:
            label = heuristic_expansion(seen, label)
        out[i] = preprocess(clean_corporation_affix(label))
    return out


def _write(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


def _doc_rows(dis, docs, s):
    for d in docs:
        per, all_ids, priors = dis._candidates(d)
        meta = dis._tl.meta
        labels = mention_labels(d, s)
        ms = []
        for i, m in enumerate(d.mentions):
            ms.append(
                {
                    "start": m.start,
                    "end": m.end,
                    "surface": m.surface,
                    "label": labels[i],
                    "cands": [int(e) for e in per[i]],
                    "meta": [
                        [int(e), {k: float(v) for k, v in meta.get((i, e), {}).items()}]
                        for e in per[i]
                    ],
                    "prior": sorted([int(e), float(p)] for (mi, e), p in priors.items() if mi == i),
                }
            )
        yield {"doc": d.id, "all_ids": [int(e) for e in all_ids], "mentions": ms}


def _label_rows(kb, s, queries: list[str]):
    """Raw rows of both passes for each distinct query label, with the label-side normal form."""
    from lince.core.text import ngram_similarity, preprocess
    from lince.kb.store import LABEL

    window = 2 * (1 - s.threshold_trigram)
    for kind, exact in ((LABEL, True), (s.fuzzy_kind, False)):
        for k in range(0, len(queries), 2000):
            chunk = queries[k : k + 2000]
            if exact:
                res = kb.search_exact(chunk, kind)
            else:
                res = kb.search_tokens(chunk, kind, length_window=window)
            for q, rows in zip(chunk, res, strict=True):
                if len(rows) >= TOKEN_LIMIT:  # the cut at the limit falls inside ties
                    yield {"query": q, "pass": "exact" if exact else "fuzzy", "truncated": True}
                    continue
                yield {
                    "query": q,
                    "pass": "exact" if exact else "fuzzy",
                    # sorted: the token search orders ties (same length and entity) arbitrarily
                    "rows": sorted(
                        [int(e), lab, preprocess(lab), ngram_similarity(preprocess(lab), q)]
                        for e, lab in rows
                    ),
                }


def dump(out: Path, kb_name: str) -> None:
    from lince.features.cache import load_docs
    from lince.kb.store import KnowledgeBase
    from lince.ranking.disambiguate import Disambiguator

    kb = KnowledgeBase(KBS[kb_name], read_only=True)
    kb.load_index()
    docs = {sp: load_docs(sp) for sp in SPLITS}
    report = {}
    profiles = _profiles(kb_name)
    for name, s in profiles.items():
        dis = Disambiguator(kb, s)
        for sp, ds in docs.items():
            t = time.time()
            n = _write(out / "candidates" / name / f"{sp}.jsonl.gz", _doc_rows(dis, ds, s))
            report[f"{name}/{sp}"] = {"docs": n, "s": round(time.time() - t, 1)}
            print(name, sp, report[f"{name}/{sp}"], flush=True)
    s = next(iter(profiles.values()))
    queries = set()
    for ds in docs.values():
        for d in ds:
            for lab in mention_labels(d, s):
                queries.add(lab)
                if lab.endswith("'s"):
                    queries.add(lab[:-2])
                elif lab.endswith("s"):
                    queries.add(lab[:-1])
    n = _write(out / "labels" / f"{kb_name}.jsonl.gz", _label_rows(kb, s, sorted(queries)))
    report[f"labels/{kb_name}"] = {"queries": len(queries), "rows": n}
    kb.close()
    (out / f"report_{kb_name}.json").write_text(json.dumps(report, indent=1))


NGRAM_EDGE = [
    ("", ""), ("", "x"), ("x", ""), ("a", "a"), ("a", "b"), ("ab", "ab"), ("ab", "ba"),
    ("ab", "abc"), ("abc", "ab"), ("abc", "abd"), ("ab", "abcdef"), ("Berlin", "Merlin"),
    ("Paris", "paris"), ("José", "Jose"), ("\0ab", "ab"), ("aaa", "aaaa"), ("日本", "日本国"),
]  # fmt: skip
TEXT_EDGE = [
    "", " ", "_", "  U.S. ", "EUROPEAN UNION", "european union", "Barack_Obama", "New-York",
    "iPhone", "McDonald's", "AlexanderTheGreat", "#1,000.5", "ABCD", "ABCDE", "abcd", "abcde",
    "Apple Inc", "Apple Inc.", "Apple Corp Ltd", "Apple  Inc", "Costco", "Inc", " eBay",
    "ÉCOLE NORMALE", "Straße", "ǆungla", "ΣΊΣΥΦΟΣ", "x\tY", "aB\u00a0cD", "Ltd Co", "co",
]  # fmt: skip


def ngram(out: Path) -> None:
    import lince_core

    from lince.core import text

    rng = random.Random(271)  # noqa: S311 (a fixed sample, not a secret)
    words = list(TEXT_EDGE)
    for sp in SPLITS:
        from lince.features.cache import load_docs

        words += [m.surface for d in load_docs(sp) for m in d.mentions]
    words = sorted(set(words))
    sample = rng.sample(words, min(3000, len(words)))
    pairs = list(NGRAM_EDGE)
    for a in sample[:1500]:
        b = rng.choice(sample)
        pairs.append((a, b))
        pairs.append(
            (a, a[: max(0, len(a) - rng.randint(0, 3))] + rng.choice(["", "s", "x", " Inc"]))
        )
    rows = []
    for a, b in pairs:
        py = text.ngram_similarity(a, b)
        rows.append(
            {
                "f": "ngram_similarity",
                "in": [a, b],
                "py": py,
                "rs": lince_core.ngram_similarity(a, b),
            }
        )
    for w in sample + TEXT_EDGE:
        for f in ("preprocess", "clean_corporation_affix"):
            rows.append(
                {"f": f, "in": [w], "py": getattr(text, f)(w), "rs": getattr(lince_core, f)(w)}
            )
    seq = rng.sample(sample, 400) + ["Barack Obama", "Barack", "Obama", "Bama", "US", "U"]
    seq.sort(key=len, reverse=True)
    seen_py: list[str] = []
    seen_rs: list[str] = []
    for w in seq:
        rows.append(
            {
                "f": "heuristic_expansion",
                "in": [w],
                "py": text.heuristic_expansion(seen_py, w),
                "rs": lince_core.heuristic_expansion(seen_rs, w),
            }
        )
    bad = [r for r in rows if r["py"] != r["rs"]]
    n = _write(out / "ngram" / "pinned.jsonl.gz", rows)
    print(f"{n} pinned values, {len(bad)} where Rust and Python differ")


def _read(path: Path) -> list:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def compare(a: Path, b: Path) -> int:
    files = sorted(p.relative_to(a) for p in a.rglob("*.jsonl.gz"))
    bad = 0
    for rel in files:
        if not (b / rel).exists():
            print(f"MISSING {rel}")
            bad += 1
            continue
        ra, rb = _read(a / rel), _read(b / rel)
        diffs = [(k, x, y) for k, (x, y) in enumerate(zip(ra, rb, strict=False)) if x != y]
        if len(ra) != len(rb):
            diffs.append((-1, len(ra), len(rb)))
        print(f"{'OK  ' if not diffs else 'DIFF'} {rel}: {len(ra)} rows, {len(diffs)} differ")
        for k, x, y in diffs[:3]:
            print(
                f"  row {k}\n    baseline {json.dumps(x, ensure_ascii=False)[:600]}\n    new      {json.dumps(y, ensure_ascii=False)[:600]}"
            )
        bad += bool(diffs)
    return int(bad > 0)


def main() -> None:
    cmd, *rest = sys.argv[1:]
    if cmd == "dump":
        kb = rest[2] if len(rest) > 2 and rest[1] == "--kb" else "wd5m"
        dump(Path(rest[0]), kb)
    elif cmd == "classic":
        classic(Path(rest[0]), rest[2] if len(rest) > 2 and rest[1] == "--kb" else "wd5m")
    elif cmd == "features":
        features(Path(rest[0]), rest[1])
    elif cmd == "ngram":
        ngram(Path(rest[0]))
    elif cmd == "compare":
        sys.exit(compare(Path(rest[0]), Path(rest[1])))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
