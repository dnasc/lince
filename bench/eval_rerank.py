"""Evaluate the cross-encoder reranker on cached ranker candidates (bench/train_cross_encoder.py dump).

    uv run --no-sync python bench/eval_rerank.py --name minilm6 --json bench/results/rerank_minilm6.json

(w, t) are tuned on AIDA testa ONLY; AIDA testb, KORE50 and Reuters128 are reported with the
chosen pair. Accuracy is in-KB accuracy (gold in the KB), as in bench/evaluate.py.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
from train_cross_encoder import load_cache

from lince.rerank import candidate_text, mention_text

SPLITS = {
    "testa": "aida:testa",
    "testb": "aida:testb",
    "kore50": "data/corpus/kore50.ttl",
    "reuters128": "data/corpus/reuters128.ttl",
}
W_GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 1e3]


def pick_device(name: str | None) -> str:
    import torch

    return name or ("mps" if torch.backends.mps.is_available() else "cpu")


def mention_inputs(data: dict, k: int, window: int):
    """In-KB mentions with candidates -> list of (index in data['mentions'], mention text, cand texts)."""
    out = []
    for i, m in enumerate(data["mentions"]):
        if not m["in_kb"] or not m["cands"]:
            continue
        uris = [u for u, _ in m["cands"][:k]]
        mt = mention_text(data["texts"][m["doc"]], m["start"], m["end"], window)
        cts = [candidate_text(*data["entities"].get(u, ("", ""))) for u in uris]
        out.append((i, mt, cts))
    return out


def score_split(ce, data: dict, k: int, window: int) -> dict[int, list[float]]:
    items = mention_inputs(data, k, window)
    flat = [(mt, c) for _, mt, cts in items for c in cts]
    t0 = time.time()
    s = ce.score(flat)
    print(f"  scored {len(flat)} pairs in {time.time() - t0:.0f}s", flush=True)
    out, j = {}, 0
    for i, _, cts in items:
        out[i] = s[j : j + len(cts)]
        j += len(cts)
    return out


def table(data: dict, ce_scores: dict[int, list[float]], k: int):
    """Arrays per in-KB mention (including those without candidates, counted wrong):
    ranker scores (padded -inf), ce logits (padded -inf), gold position in top-k (-1 if absent)."""
    rows = []
    for i, m in enumerate(data["mentions"]):
        if not m["in_kb"]:
            continue
        cands = m["cands"][:k]
        r = [s for _, s in cands]
        pos = next((j for j, (u, _) in enumerate(cands) if u == m["gold"]), -1)
        rows.append((r, ce_scores.get(i, []), pos, m["doc"]))
    n = len(rows)
    R = np.full((n, k), -np.inf)
    C = np.full((n, k), -np.inf)
    pos = np.full(n, -1)
    docs = []
    for a, (r, c, p, d) in enumerate(rows):
        R[a, : len(r)] = r
        C[a, : len(c)] = c
        pos[a] = p
        docs.append(d)
    return R, C, pos, np.array(docs)


def apply(R, C, w, t):
    """Chosen candidate index per mention: ranker argmax, or argmax(R + w*C) when top score < t."""
    top = R[:, 0]  # candidates come sorted by ranker score
    base = np.argmax(R, axis=1)
    if w >= 1e3:
        alt = np.argmax(np.where(np.isfinite(C), C, -np.inf), axis=1)
    else:
        alt = np.argmax(R + w * np.where(np.isfinite(C), C, 0.0), axis=1)
        alt = np.where(np.isfinite(R).any(axis=1), alt, 0)
    gated = top < t
    return np.where(gated, alt, base), gated


def acc(choice, pos):
    return float((choice == pos).mean())


def summarize(R, C, pos, w, t) -> dict:
    ch, g = apply(R, C, w, t)
    base = np.argmax(R, axis=1)
    out = {
        "n": len(pos),
        "ranker_acc": acc(base, pos),
        "acc": acc(ch, pos),
        "gated_frac": float(g.mean()),
        "gated_n": int(g.sum()),
    }
    if g.any():
        alt, _ = apply(R, C, 1e3, np.inf)
        out.update(
            gated_ranker_acc=acc(base[g], pos[g]),
            gated_rerank_acc=acc(ch[g], pos[g]),
            gated_ce_alone_acc=acc(alt[g], pos[g]),
            gated_oracle=float((pos[g] >= 0).mean()),
            errors_covered=float(((base != pos) & g).sum() / max((base != pos).sum(), 1)),
        )
    return out


def tune(R, C, pos, ts, tol: float = 0.0005):
    """Best testa accuracy; among settings within ``tol`` of it, the one that reranks the fewest."""
    grid = []
    for t in ts:
        for w in W_GRID:
            ch, g = apply(R, C, w, t)
            grid.append((acc(ch, pos), float(g.mean()), w, t))
    top = max(a for a, _, _, _ in grid)
    _, _, w, t = min((g, -a, w, t) for a, g, w, t in grid if a >= top - tol)
    return w, t


def latency(
    ce_path: str, data: dict, k: int, window: int, t: float, device: str, max_docs: int = 60
) -> dict:
    """Time the CE forward for the gated mentions of each document (batch = gated x k pairs)."""
    from lince.rerank import CrossEncoder

    ce = CrossEncoder(ce_path, device=device, batch_size=32)
    per_doc: dict[str, list] = {}
    for i, mt, cts in mention_inputs(data, k, window):
        m = data["mentions"][i]
        if m["cands"][0][1] < t:
            per_doc.setdefault(m["doc"], []).extend((mt, c) for c in cts)
    docs = list(per_doc)[:max_docs]
    all_docs = len({m["doc"] for m in data["mentions"]})
    if not docs:
        return {"device": device}
    ce.score(per_doc[docs[0]][:8])  # warm-up
    ms, pairs = [], []
    for d in docs:
        t0 = time.perf_counter()
        ce.score(per_doc[d])
        ms.append((time.perf_counter() - t0) * 1e3)
        pairs.append(len(per_doc[d]))
    mean_all = sum(len(v) for v in per_doc.values()) / all_docs
    return {
        "device": device,
        "docs_timed": len(docs),
        "pairs_per_doc_mean_all_docs": round(mean_all, 1),
        "ms_per_doc_p50": round(float(np.percentile(ms, 50)), 1),
        "ms_per_doc_mean_gated_docs": round(float(np.mean(ms)), 1),
        "ms_per_doc_p90": round(float(np.percentile(ms, 90)), 1),
        "pairs_per_s": round(sum(pairs) / (sum(ms) / 1e3), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="minilm6")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--window", type=int, default=300)
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--skip-latency", action="store_true")
    args = ap.parse_args()

    ce_path = str(Path("data/kb/rerank") / args.name)
    device = pick_device(args.device)
    datas, tabs = {}, {}
    ce = None
    for key, corpus in SPLITS.items():
        datas[key] = load_cache(corpus)
        cp = Path(f".tmp/rerank/ce_{args.name}_k{args.k}_{key}.pkl")
        if cp.exists():
            scores = pickle.loads(cp.read_bytes())
        else:
            if ce is None:
                from lince.rerank import CrossEncoder

                ce = CrossEncoder(ce_path, device=device, batch_size=32)
            print(f"scoring {key}", flush=True)
            scores = score_split(ce, datas[key], args.k, args.window)
            cp.write_bytes(pickle.dumps(scores))
        tabs[key] = table(datas[key], scores, args.k)

    Ra, Ca, pa, _ = tabs["testa"]
    ts = sorted(set(np.round(np.percentile(Ra[:, 0], np.arange(5, 101, 5)), 3).tolist()))
    w, t = tune(Ra, Ca, pa, ts)
    print(f"chosen on testa: w={w} t={t}")
    out = {
        "name": args.name,
        "k": args.k,
        "window": args.window,
        "w": w,
        "t": t,
        "splits": {},
        "curves": {},
    }
    for key, (R, C, pos, _) in tabs.items():
        out["splits"][key] = summarize(R, C, pos, w, t)
        out["splits"][key]["oracle_topk"] = float((pos >= 0).mean())
        print(key, json.dumps({k: round(v, 4) for k, v in out["splits"][key].items()}))
    # curve over t (same absolute thresholds for every split), w fixed to the chosen one
    for key in ("testa", "testb"):
        R, C, pos, _ = tabs[key]
        curve = []
        for tt in ts + [float("inf")]:
            s = summarize(R, C, pos, w, tt)
            curve.append(
                {"t": tt if np.isfinite(tt) else "inf", **{k: round(v, 4) for k, v in s.items()}}
            )
        out["curves"][key] = curve
    # tuned-per-t curve on testa only (w re-tuned per t) to show the w sensitivity
    out["w_sweep_testa_at_t"] = {
        str(wv): round(acc(apply(Ra, Ca, wv, t)[0], pa), 4) for wv in W_GRID
    }
    if not args.skip_latency:
        out["latency_testb"] = {}
        for tt_name, tt in (("chosen", t), ("all", float("inf"))):
            for dev in ("cpu", device):
                if dev == "cpu" and tt_name == "all":
                    continue
                key = f"{tt_name}_{dev}"
                out["latency_testb"][key] = latency(
                    ce_path, datas["testb"], args.k, args.window, tt, dev
                )
                print(key, out["latency_testb"][key], flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
