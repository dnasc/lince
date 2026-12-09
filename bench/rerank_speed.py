"""Speed/accuracy study of the cross-encoder reranker, from the cached dumps in .tmp/rerank/.

Library + CLI (no KB is loaded). Scorers: torch (cpu/mps, fp32/fp16) and onnxruntime (fp32/int8),
all with length-sorted batches and dynamic padding.

    uv run --no-sync python bench/rerank_speed.py acc --model data/kb/rerank/minilm6b --tag base \
        --window 300 --cand-chars 300 --max-len 160 --device mps
    uv run --no-sync python bench/rerank_speed.py export --model data/kb/rerank/minilm6b --out data/kb/rerank/minilm6b_onnx
    uv run --no-sync python bench/rerank_speed.py lat --backend torch-cpu --threads 1 --model ...

Scores are cached in .tmp/rerank/speed_<tag>_<split>.pkl (gated mentions only, top-5, T_CACHE).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from eval_rerank import SPLITS, W_GRID, acc, apply, table
from train_cross_encoder import load_cache

from lince.rerank import candidate_text, mention_text

T_FIXED = 5.533  # gate threshold of the prototype (tuned on testa for minilm6b)
K_MAX = 5
OUT = Path("bench/results/rerank_speed.json")


def items_for(data: dict, k: int, window: int, cand_chars: int, t: float = T_FIXED):
    """Gated in-KB mentions -> (index in data['mentions'], mention text, candidate texts)."""
    out = []
    for i, m in enumerate(data["mentions"]):
        if not m["in_kb"] or not m["cands"] or m["cands"][0][1] >= t:
            continue
        uris = [u for u, _ in m["cands"][:k]]
        mt = mention_text(data["texts"][m["doc"]], m["start"], m["end"], window)
        cts = [
            candidate_text(*data["entities"].get(u, ("", "")), max_chars=cand_chars) for u in uris
        ]
        out.append((i, mt, cts))
    return out


# ----- scorers ------------------------------------------------------------------------------


class Scorer:
    """score(pairs) -> list[float]; length-sorted batches with dynamic padding."""

    def __init__(
        self,
        model: str,
        backend: str,
        max_len: int,
        threads: int | None = None,
        batch: int = 32,
        sort: bool = True,
        onnx_file: str | None = None,
    ):
        from transformers import AutoTokenizer

        self.backend, self.max_len, self.batch, self.sort = backend, max_len, batch, sort
        self.tok = AutoTokenizer.from_pretrained(model)
        if backend.startswith("torch"):
            import torch
            from transformers import AutoModelForSequenceClassification

            if threads:
                torch.set_num_threads(threads)
            dev = backend.split("-")[1].split("+")[0]
            self.dev = dev
            self.half = backend.endswith("+fp16")
            self.m = AutoModelForSequenceClassification.from_pretrained(model).eval().to(dev)
            if self.half:
                self.m = self.m.half()
        else:  # ort
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = threads or 1
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.sess = ort.InferenceSession(
                str(Path(model) / (onnx_file or "model.onnx")),
                so,
                providers=["CPUExecutionProvider"],
            )
            self.names = {i.name for i in self.sess.get_inputs()}

    def _run(self, enc) -> np.ndarray:
        if self.backend.startswith("torch"):
            import torch

            with torch.inference_mode():
                enc = {k: v.to(self.dev) for k, v in enc.items()}
                out = self.m(**enc).logits.squeeze(-1).float().cpu().numpy()
            return out
        feed = {k: v.numpy().astype(np.int64) for k, v in enc.items() if k in self.names}
        return self.sess.run(None, feed)[0].reshape(-1)

    def score(self, pairs) -> list[float]:
        if not pairs:
            return []
        enc = self.tok(
            [a for a, _ in pairs],
            [b for _, b in pairs],
            truncation=True,
            max_length=self.max_len,
            padding=False,
        )
        n = len(pairs)
        order = (
            sorted(range(n), key=lambda i: len(enc["input_ids"][i]))
            if self.sort
            else list(range(n))
        )
        out = np.zeros(n, dtype=np.float32)
        for b in range(0, n, self.batch):
            idx = order[b : b + self.batch]
            feats = [{k: enc[k][i] for k in enc} for i in idx]
            batch = self.tok.pad(feats, padding=True, return_tensors="pt")
            out[idx] = self._run(batch)
        return out.tolist()


def new_scorer(a) -> Scorer:
    return Scorer(a.model, a.backend, a.max_len, a.threads, a.batch, not a.no_sort, a.onnx_file)


# ----- accuracy -----------------------------------------------------------------------------


def tune_w(R, C, pos, t=T_FIXED):
    best = max(W_GRID, key=lambda w: (acc(apply(R, C, w, t)[0], pos), -w))
    return best


def acc_cmd(a) -> None:
    sc = new_scorer(a)
    res = {}
    tabs = {}
    for key in ("testa", "testb"):
        data = load_cache(SPLITS[key])
        cp = Path(f".tmp/rerank/speed_{a.tag}_{key}.pkl")
        if cp.exists():
            scores = pickle.loads(cp.read_bytes())
        else:
            its = items_for(data, K_MAX, a.window, a.cand_chars)
            flat = [(mt, c) for _, mt, cts in its for c in cts]
            t0 = time.time()
            s = sc.score(flat)
            print(f"  {key}: {len(flat)} pairs in {time.time() - t0:.0f}s", flush=True)
            scores, j = {}, 0
            for i, _, cts in its:
                scores[i] = s[j : j + len(cts)]
                j += len(cts)
            cp.write_bytes(pickle.dumps(scores))
        tabs[key] = (data, scores)
    res = evaluate_tabs(tabs)
    print(a.tag, json.dumps(res))
    merge_json(
        "accuracy",
        a.tag,
        {
            "window": a.window,
            "cand_chars": a.cand_chars,
            "max_len": a.max_len,
            "model": a.model,
            **res,
        },
    )


def evaluate_tabs(tabs, ks=(5, 3, 2)) -> dict:
    out = {}
    for k in ks:
        ta, tb = (table(*tabs[s][:1], tabs[s][1], K_MAX) for s in ("testa", "testb"))
        Ra, Ca, pa, _ = ta
        Rb, Cb, pb, _ = tb
        sl = slice(0, k)
        w = tune_w(Ra[:, sl], Ca[:, sl], pa)
        # a gold at position >= k is unreachable: set to -1 so accuracy counts it wrong
        pa_k, pb_k = np.where(pa < k, pa, -1), np.where(pb < k, pb, -1)
        out[f"k{k}"] = {
            "w": w,
            "testa": round(acc(apply(Ra[:, sl], Ca[:, sl], w, T_FIXED)[0], pa_k), 4),
            "testb": round(acc(apply(Rb[:, sl], Cb[:, sl], w, T_FIXED)[0], pb_k), 4),
            "testa_ranker": round(acc(np.argmax(Ra, 1), pa), 4),
            "testb_ranker": round(acc(np.argmax(Rb, 1), pb), 4),
        }
    return out


def merge_json(section: str, key: str, val) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d = json.loads(OUT.read_text()) if OUT.exists() else {}
    d.setdefault(section, {})[key] = val
    OUT.write_text(json.dumps(d, indent=1))


# ----- export -------------------------------------------------------------------------------


def export_cmd(a) -> None:
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.save_pretrained(out)
    m = AutoModelForSequenceClassification.from_pretrained(a.model).eval()
    enc = tok([("a b c", "d e f g")] * 2, return_tensors="pt", padding=True)
    names = ["input_ids", "attention_mask", "token_type_ids"]
    torch.onnx.export(
        m,
        (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"]),
        str(out / "model.onnx"),
        input_names=names,
        output_names=["logits"],
        dynamic_axes={n: {0: "batch", 1: "seq"} for n in names} | {"logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(
        str(out / "model.onnx"), str(out / "model_int8.onnx"), weight_type=QuantType.QInt8
    )
    for f in ("model.onnx", "model_int8.onnx"):
        print(f, round((out / f).stat().st_size / 2**20, 1), "MB")


# ----- latency ------------------------------------------------------------------------------


def doc_pairs(k: int, window: int, cand_chars: int, max_docs: int):
    data = load_cache(SPLITS["testb"])
    per: dict[str, list] = {}
    for i, mt, cts in items_for(data, k, window, cand_chars):
        per.setdefault(data["mentions"][i]["doc"], []).extend((mt, c) for c in cts)
    n_docs = len({m["doc"] for m in data["mentions"]})
    docs = list(per)
    step = max(1, len(docs) // max_docs)
    return [per[d] for d in docs[::step][:max_docs]], sum(len(v) for v in per.values()) / n_docs


def lat_cmd(a) -> None:
    docs, pairs_all = doc_pairs(a.k, a.window, a.cand_chars, a.docs)
    sc = new_scorer(a)
    for d in docs[:2]:
        sc.score(d)  # warm-up
    best = [1e9] * len(docs)
    for _ in range(a.reps):
        for j, d in enumerate(docs):
            t0 = time.perf_counter()
            sc.score(d)
            best[j] = min(best[j], (time.perf_counter() - t0) * 1e3)
    npairs = [len(d) for d in docs]
    res = {
        "backend": a.backend,
        "threads": a.threads,
        "k": a.k,
        "window": a.window,
        "cand_chars": a.cand_chars,
        "max_len": a.max_len,
        "docs": len(docs),
        "pairs_per_gated_doc": round(statistics.mean(npairs), 1),
        "pairs_per_doc_all": round(pairs_all, 1),
        "ms_per_gated_doc_p50": round(statistics.median(best), 1),
        "ms_per_gated_doc_mean": round(statistics.mean(best), 1),
        "pairs_per_s": round(sum(npairs) / (sum(best) / 1e3), 1),
        "ms_per_doc_all_docs": round(
            sum(best) / len(docs) * pairs_all / statistics.mean(npairs), 1
        ),
        "load1": round(os.getloadavg()[0], 1),
    }
    print(a.tag, json.dumps(res), flush=True)
    merge_json("latency", a.tag, res)


def batch_cmd(a) -> None:
    """Throughput mode: pool the gated pairs of N documents into big length-sorted batches."""
    docs, _ = doc_pairs(a.k, a.window, a.cand_chars, 10**6)
    sc = new_scorer(a)
    sc.score(docs[0])
    res = {}
    for n in (1, 8, 64):
        groups = [[p for d in docs[i : i + n] for p in d] for i in range(0, min(len(docs), 128), n)]
        best = 1e9
        for _ in range(a.reps):
            t0 = time.perf_counter()
            for g in groups:
                sc.score(g)
            best = min(best, time.perf_counter() - t0)
        npairs = sum(len(g) for g in groups)
        nd = sum(min(n, len(docs) - i) for i in range(0, min(len(docs), 128), n))
        res[f"docs{n}"] = {
            "pairs_per_s": round(npairs / best, 1),
            "gated_docs_per_s": round(nd / best, 2),
        }
    out = {
        "backend": a.backend,
        "threads": a.threads,
        "batch": a.batch,
        "k": a.k,
        **res,
        "load1": round(os.getloadavg()[0], 1),
    }
    print(a.tag, json.dumps(out), flush=True)
    merge_json("throughput", a.tag, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["acc", "export", "lat", "batch"])
    ap.add_argument("--model", default="data/kb/rerank/minilm6b")
    ap.add_argument("--onnx-file", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="base")
    ap.add_argument(
        "--backend", default="torch-mps"
    )  # torch-cpu | torch-mps | torch-mps+fp16 | ort
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--window", type=int, default=300)
    ap.add_argument("--cand-chars", type=int, default=300)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--docs", type=int, default=40)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--no-sort", action="store_true")
    a = ap.parse_args()
    {"acc": acc_cmd, "export": export_cmd, "lat": lat_cmd, "batch": batch_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
