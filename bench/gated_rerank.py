"""Gated cross-encoder second stage over config D (#7): collect, choose on testa, measure docs/s.

    uv run python bench/gated_rerank.py collect \
        --models data/kb/ranker_combo_D_s0.cbm,data/kb/ranker_combo_D_s1.cbm \
        --ce data/kb/rerank/minilm6b --out .tmp/gated_rerank
    uv run python bench/gated_rerank.py choose .tmp/gated_rerank --json experiments/gated_rerank/results.json
    uv run python bench/gated_rerank.py speed .tmp/gated_rerank \
        --choice experiments/gated_rerank/results.json --json experiments/gated_rerank/speed.json

``collect`` runs ``Disambiguator.run`` once per model on every corpus and scores the top ``k``
candidates of every mention with more than one candidate with the cross-encoder, using the inputs
``RerankingDisambiguator`` builds (``mention_text`` with the document title, ``candidate_text`` of
the shortest main label and the description). ``choose`` needs no KB: it replays
``rerank_choice`` for every gate share and weight of the grid, picks one on testa by the rule
fixed on #7 and reports every corpus at it. ``speed`` times ``Disambiguator.run`` against
``RerankingDisambiguator.run`` on AIDA testb in the same process, interleaved, and checks that
the served reranker makes the predictions ``choose`` replayed. ``collect`` and ``speed`` hold
the KB (about 5 GB) and its lock.
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.kb_lock import lock_path  # noqa: E402

from lince.ranking.rerank import candidate_text, mention_text, rerank_choice  # noqa: E402

WD = "http://www.wikidata.org/entity/"
CORPORA = ("testa", "testb", "kore50", "reuters128")
SHARES = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
WEIGHTS = (0.1, 0.2, 0.3, 0.5, 1.0, 2.0)
MIN_TESTA_GAIN = 0.30


def load_kb(path: str):
    from lince.kb.adapters import WIKIDATA
    from lince.kb.store import KnowledgeBase

    kb = KnowledgeBase(path, WIKIDATA, read_only=True)
    _ = kb.graph
    kb.load_index()
    return kb


def settings_of(model: str):
    from lince.ranking.disambiguate import Settings, model_card_path

    d = json.loads(Path(model_card_path(model)).read_text())["settings"]
    d = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}
    return Settings(**{**d, "algorithm": "ranker", "model_path": model})


def disambiguators(kb, models: list[str]):
    """One Disambiguator per model; they share the KB and differ only in the CatBoost model."""
    from lince.ranking.disambiguate import Disambiguator

    out = []
    for m in models:
        dis = Disambiguator(kb, settings_of(m))
        dis.warm()
        out.append(dis)
    return out


def labels(kb, uris: list[str]) -> dict[str, str]:
    """The label ``RerankingDisambiguator._texts`` uses: the shortest main label."""
    return dict(
        kb.con.cursor()
        .execute(
            "SELECT e.uri, arg_min(l.label, length(l.label)) FROM labels l JOIN entities e "
            "ON e.id = l.entity WHERE l.kind = 0 AND e.uri IN (SELECT unnest(?::VARCHAR[])) "
            "GROUP BY e.uri",
            [uris],
        )
        .fetchall()
    )


def descriptions(uris: set[str], path: str) -> dict[str, str]:
    import pyarrow.parquet as pq

    want = {u[len(WD) :] for u in uris if u.startswith(WD)}
    out: dict[str, str] = {}
    for b in pq.ParquetFile(path).iter_batches(batch_size=200_000, columns=["qid", "text"]):
        for q, t in zip(b.column(0).to_pylist(), b.column(1).to_pylist(), strict=True):
            if q in want:
                out[WD + q] = t or ""
    return out


def collect(args) -> None:
    from lince.features.cache import load_docs
    from lince.ranking.rerank import CrossEncoder

    kb = load_kb(args.kb)
    models = args.models.split(",")
    diss = disambiguators(kb, models)
    scorer = CrossEncoder(args.ce, device=args.device, max_length=args.max_len)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"models": models, "ce": args.ce, "k": args.k, "window": args.window, "n": {}}
    # One corpus per run frees the KB lock in between; the runs must share every setting.
    if (out / "meta.json").exists():
        old = json.loads((out / "meta.json").read_text())
        assert {k: old[k] for k in meta if k != "n"} == {k: meta[k] for k in meta if k != "n"}
        meta["n"] = old["n"]
    for corpus in args.corpora.split(","):
        docs = load_docs(corpus)
        in_kb = set(kb.ids({m.gold for d in docs for m in d.mentions if m.gold}))
        rows, need = [], set()
        t0 = time.time()
        for d in docs:
            per_model = [dis.run(d)[0] for dis in diss]
            for mi, m in enumerate(d.mentions):
                cands = [[[u, float(s)] for u, s in res[mi].candidates] for res in per_model]
                rows.append(
                    {
                        "doc": d.id,
                        "mi": mi,
                        "gold": m.gold,
                        "in_kb": m.gold in in_kb,
                        "top": [res[mi].uri for res in per_model],
                        "cands": [c[: args.k] for c in cands],
                        "n_cands": [len(c) for c in cands],
                    }
                )
                need.update(u for c in cands if len(c) > 1 for u, _ in c[: args.k])
        run_s = time.time() - t0
        lab, desc = labels(kb, sorted(need)), descriptions(need, args.descriptions)
        text = {u: candidate_text(lab.get(u), desc.get(u)) for u in need}
        by_doc = {d.id: d for d in docs}
        pairs, keys = [], []
        for r in rows:
            uris = {u for c, n in zip(r["cands"], r["n_cands"], strict=True) if n > 1 for u, _ in c}
            if uris:
                m = by_doc[r["doc"]].mentions[r["mi"]]
                q = mention_text(by_doc[r["doc"]].text, m.start, m.end, args.window)
                for u in sorted(uris):
                    pairs.append((q, text[u]))
                    keys.append((r, u))
        t0 = time.time()
        logits = scorer.score(pairs)
        for r in rows:
            r["ce"] = {}
        for (r, u), x in zip(keys, logits, strict=True):
            r["ce"][u] = x
        meta["n"][corpus] = {
            "docs": len(docs),
            "mentions": len(rows),
            "in_kb": sum(r["in_kb"] for r in rows),
            "pairs": len(pairs),
            "run_s": round(run_s, 1),
            "ce_s": round(time.time() - t0, 1),
        }
        print(corpus, meta["n"][corpus], flush=True)
        with gzip.open(out / f"{corpus}.jsonl.gz", "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


def load_rows(path: Path, corpus: str) -> list[dict]:
    with gzip.open(path / f"{corpus}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def pick(r: dict, m: int, t: float, w: float) -> str | None:
    """The served choice (``RerankingDisambiguator.run``): rerank the top k only when the
    mention has more than one candidate and its top score is below ``t``."""
    cands = r["cands"][m]
    if not cands:
        return None
    if r["n_cands"][m] < 2:
        return cands[0][0]
    j = rerank_choice([s for _, s in cands], [r["ce"][u] for u, _ in cands], w, t)
    return cands[j][0]


def accuracy(rows: list[dict], m: int, t: float, w: float) -> float:
    k = [r for r in rows if r["in_kb"]]
    return 100 * sum(pick(r, m, t, w) == r["gold"] for r in k) / len(k)


def gated(rows: list[dict], m: int, t: float) -> float:
    return 100 * sum(r["n_cands"][m] > 1 and r["cands"][m][0][1] < t for r in rows) / len(rows)


def cut(rows: list[dict], m: int, share: float) -> float:
    """The top score below which ``share`` of the corpus's scored mentions fall."""
    s = sorted(r["cands"][m][0][1] for r in rows if r["cands"][m])
    return s[int(share * len(s))]


def choose_grid(data: dict[str, list[dict]], nmod: int) -> dict:
    """The rule posted on #7: the (share, weight) with the best mean testa gain over the seeds,
    ties to the smaller share, then the smaller weight; adopted only if that gain is at least
    ``MIN_TESTA_GAIN`` and the pooled KORE50 + Reuters-128 gain is not negative."""
    ta = data["testa"]
    base = [accuracy(ta, m, float("-inf"), 0.0) for m in range(nmod)]
    grid = []
    for q in SHARES:
        ts = [cut(ta, m, q) for m in range(nmod)]
        for w in WEIGHTS:
            gain = statistics.mean(accuracy(ta, m, ts[m], w) - base[m] for m in range(nmod))
            grid.append({"share": q, "w": w, "t": ts, "testa_gain": round(gain, 3)})
    best = max(grid, key=lambda g: (round(g["testa_gain"], 6), -g["share"], -g["w"]))
    report = {}
    for c, rows in data.items():
        per = []
        for m in range(nmod):
            b = accuracy(rows, m, float("-inf"), 0.0)
            a = accuracy(rows, m, best["t"][m], best["w"])
            per.append(
                {
                    "base": round(b, 2),
                    "gated": round(a, 2),
                    "share_gated": round(gated(rows, m, best["t"][m]), 1),
                }
            )
        report[c] = per
    ood = [c for c in ("kore50", "reuters128") if c in data]
    pool = [r for c in ood for r in data[c]]
    ood_gain = (
        statistics.mean(
            accuracy(pool, m, best["t"][m], best["w"]) - accuracy(pool, m, float("-inf"), 0.0)
            for m in range(nmod)
        )
        if pool
        else 0.0
    )
    adopt = best["testa_gain"] >= MIN_TESTA_GAIN and ood_gain >= 0
    return {
        "grid": grid,
        "chosen": best,
        "corpora": report,
        "ood_pooled_gain": round(ood_gain, 3),
        "adopt": adopt,
    }


def choose(args) -> None:
    path = Path(args.path)
    meta = json.loads((path / "meta.json").read_text())
    data = {c: load_rows(path, c) for c in args.corpora.split(",")}
    res = choose_grid(data, len(meta["models"])) | {"meta": meta}
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, indent=1))
    c = res["chosen"]
    print(
        f"chosen on testa: share {c['share']}, w {c['w']}, t {c['t']}, testa gain {c['testa_gain']:+.2f}"
    )
    for corpus, per in res["corpora"].items():
        print(corpus, per)
    print("ood pooled gain", res["ood_pooled_gain"], "adopt", res["adopt"])


def speed(args) -> None:
    from lince.features.cache import load_docs
    from lince.ranking.rerank import CrossEncoder, RerankingDisambiguator

    choice = json.loads(Path(args.choice).read_text())
    meta = choice["meta"]
    c = choice["chosen"]
    kb = load_kb(args.kb)
    (dis,) = disambiguators(kb, meta["models"][:1])
    scorer = CrossEncoder(meta["ce"], device=args.device, max_length=args.max_len)
    desc = Path(args.uri_descriptions)
    if not desc.exists():
        uri_parquet(args.descriptions, desc)
    rd = RerankingDisambiguator(
        dis, scorer, desc, threshold=c["t"][0], weight=c["w"], k=meta["k"], window=meta["window"]
    )
    docs = load_docs("testb")
    for d in docs[:5]:
        rd.run(d)
    times: dict[str, list[float]] = {"ranker": [], "gated": []}
    preds: list[str | None] = []
    for rep in range(args.reps):
        for name, run in (("ranker", dis.run), ("gated", rd.run)):
            t0 = time.perf_counter()
            res = [run(d)[0] for d in docs]
            times[name].append(time.perf_counter() - t0)
            if rep == 0 and name == "gated":
                preds = [r.uri for rs in res for r in rs]
    rows = load_rows(Path(args.path), "testb")
    replay = [pick(r, 0, c["t"][0], c["w"]) for r in rows]
    agree = sum(a == b for a, b in zip(preds, replay, strict=True))
    out = {
        "docs": len(docs),
        "reps": args.reps,
        "device": args.device or "auto",
        "docs_per_s": {k: round(len(docs) / min(v), 2) for k, v in times.items()},
        "seconds": {k: [round(x, 2) for x in v] for k, v in times.items()},
        "served_vs_replayed_agree": f"{agree}/{len(replay)}",
    }
    print(json.dumps(out), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))
    assert agree == len(replay), "the served reranker differs from the replay"


def uri_parquet(src: str, dst: Path) -> None:
    """``RerankingDisambiguator`` reads (uri, text); the KB's descriptions file has (qid, text)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    dst.parent.mkdir(parents=True, exist_ok=True)
    w = None
    for b in pq.ParquetFile(src).iter_batches(batch_size=200_000, columns=["qid", "text"]):
        t = pa.table({"uri": [WD + q for q in b.column(0).to_pylist()], "text": b.column(1)})
        w = w or pq.ParquetWriter(dst, t.schema)
        w.write_table(t)
    if w:
        w.close()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--lock", type=Path, default=lock_path(), help="held by collect and speed (KB lock)"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--models", required=True)
    c.add_argument("--ce", required=True)
    c.add_argument("--corpora", default=",".join(CORPORA))
    c.add_argument("--out", default=".tmp/gated_rerank")
    ch = sub.add_parser("choose")
    ch.add_argument("path")
    ch.add_argument("--corpora", default=",".join(CORPORA))
    ch.add_argument("--json", default=None)
    s = sub.add_parser("speed")
    s.add_argument("path")
    s.add_argument("--choice", required=True)
    s.add_argument("--reps", type=int, default=3)
    s.add_argument("--uri-descriptions", default=".tmp/gated_rerank/descriptions_uri.parquet")
    s.add_argument("--json", default=None)
    for p in (c, s):
        p.add_argument("--kb", default="data/kb/wd5m.duckdb")
        p.add_argument("--descriptions", default="data/kb/descriptions.parquet")
        p.add_argument("--k", type=int, default=3)
        p.add_argument("--window", type=int, default=300)
        p.add_argument("--max-len", type=int, default=160)
        p.add_argument("--device", default=None)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    os.chdir(os.environ.get("LINCE_DATA_ROOT", ROOT))
    if args.cmd == "choose":
        choose(args)
        return
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        {"collect": collect, "speed": speed}[args.cmd](args)


if __name__ == "__main__":
    main()
