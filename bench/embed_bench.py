"""Encoder benchmark. Run: uv run --with model2vec --with sentence-transformers --with fastembed python bench/embed_bench.py [name ...]"""

import json
import os
import random
import resource
import subprocess
import sys
import time

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "embed_bench.json")
N_ENT = 4_800_000
# name: (backend, model id, device, passage prefix, query prefix, offline n texts)
BGE_Q = "Represent this sentence for searching relevant passages: "
SPECS = {
    "potion-base-8M": ("m2v", "minishlab/potion-base-8M", "cpu", "", "", 20000),
    "potion-retrieval-32M": ("m2v", "minishlab/potion-retrieval-32M", "cpu", "", "", 20000),
    "bge-small-mps": ("st", "BAAI/bge-small-en-v1.5", "mps", "", BGE_Q, 4096),
    "bge-small-cpu": ("st", "BAAI/bge-small-en-v1.5", "cpu", "", BGE_Q, 1024),
    "e5-small-mps": ("st", "intfloat/e5-small-v2", "mps", "passage: ", "query: ", 4096),
    "e5-small-cpu": ("st", "intfloat/e5-small-v2", "cpu", "passage: ", "query: ", 1024),
    "minilm-mps": ("st", "sentence-transformers/all-MiniLM-L6-v2", "mps", "", "", 4096),
    "minilm-cpu": ("st", "sentence-transformers/all-MiniLM-L6-v2", "cpu", "", "", 2048),
    "bge-small-onnx": ("fe", "BAAI/bge-small-en-v1.5", "cpu", "", BGE_Q, 1024),
    "minilm-onnx": ("fe", "sentence-transformers/all-MiniLM-L6-v2", "cpu", "", "", 2048),
}
W = [
    "the",
    "american",
    "businessman",
    "and",
    "engineer",
    "founded",
    "a",
    "large",
    "technology",
    "company",
    "in",
    "california",
    "where",
    "he",
    "later",
    "served",
    "as",
    "chief",
    "executive",
    "officer",
    "born",
    "in",
    "new",
    "york",
    "city",
    "studied",
    "physics",
    "university",
    "football",
    "club",
    "played",
    "national",
    "team",
    "season",
    "league",
    "actor",
    "director",
    "politician",
    "member",
    "party",
    "senate",
    "river",
    "village",
    "province",
    "located",
    "district",
    "northern",
    "southern",
    "century",
    "film",
    "album",
    "novel",
]


def sent(rng, n):
    s = ""
    while len(s) < n:
        s += rng.choice(W) + " "
    return (s[:n]).strip().capitalize() + "."


def texts(n, L, seed):
    r = random.Random(seed)
    return [sent(r, L) for _ in range(n)]


QS = [
    (
        "Steve showed the new iPhone at the keynote in Cupertino",
        [
            "Steve Jobs: American businessman, co-founder of Apple Inc.",
            "Steve Wozniak: American computer engineer, co-founder of Apple",
            "Steve Nash: Canadian basketball player",
            "Steve Martin: American actor and comedian",
        ],
    ),
    (
        "Apple shares rose on Wall Street",
        ["Apple Inc.: American technology company", "apple: fruit of the apple tree"],
    ),
    (
        "JAPAN beat Syria 2-1 in the Asian Cup",
        [
            "Japan: island country in East Asia",
            "Japan national football team: men's association football team representing Japan",
        ],
    ),
]


def load(spec):
    kind, mid, dev, *_ = spec
    if kind == "m2v":
        from model2vec import StaticModel

        m = StaticModel.from_pretrained(mid)
        return lambda t, bs=256: np.asarray(m.encode(t, batch_size=bs)), m
    if kind == "st":
        from sentence_transformers import SentenceTransformer

        m = SentenceTransformer(mid, device=dev)
        m.max_seq_length = 128
        return lambda t, bs=256: m.encode(
            t, batch_size=bs, normalize_embeddings=True, convert_to_numpy=True
        ), m
    from fastembed import TextEmbedding

    m = TextEmbedding(mid)
    return lambda t, bs=256: np.array(list(m.embed(t, batch_size=bs))), m


def dir_size(mid):
    from huggingface_hub import snapshot_download

    try:
        p = snapshot_download(mid, local_files_only=True)
        return (
            sum(
                os.path.getsize(os.path.join(d, f))
                for d, _, fs in os.walk(p, followlinks=True)
                for f in fs
            )
            / 1e6
        )
    except Exception:
        return None


def run_one(name):
    spec = SPECS[name]
    kind, mid, dev, pp, qp, n_off = spec
    enc, m = load(spec)
    res = {"model": name, "hf_id": mid, "backend": kind, "device": dev}
    if kind == "m2v":
        res["params_M"] = round(m.embedding.size / 1e6, 1)
    elif kind == "st":
        res["params_M"] = round(sum(p.numel() for p in m.parameters()) / 1e6, 1)
    cache = dir_size(mid)  # includes onnx+torch weights for repos shipping both; indicative
    res["repo_cache_MB"] = round(cache, 1) if cache else None
    # (a) offline
    T = [pp + t for t in texts(n_off, 400, 1)]
    enc(T[:256])
    t0 = time.perf_counter()
    E = enc(T, 256)
    dt = time.perf_counter() - t0
    res["dim"] = int(E.shape[1])
    tps = n_off / dt
    res["offline_texts_per_s"] = round(tps, 1)
    res["offline_n"] = n_off
    res["hours_4.8M"] = round(N_ENT / tps / 3600, 2)
    # (b) online
    Q = [qp + t for t in texts(32, 200, 2)]
    for _ in range(10):
        enc(Q, 32)
    lat = []
    for _ in range(50):
        t0 = time.perf_counter()
        enc(Q, 32)
        lat.append((time.perf_counter() - t0) * 1000)
    res["online32_p50_ms"] = round(float(np.percentile(lat, 50)), 2)
    res["online32_p90_ms"] = round(float(np.percentile(lat, 90)), 2)
    # (d)
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    res["peak_rss_MB"] = round(ru / 1e6 if sys.platform == "darwin" else ru / 1e3, 0)
    # quality
    rk = []
    for q, ds in QS:
        qe = enc([qp + q], 1)[0]
        de = enc([pp + d for d in ds], 8)
        qe = qe / np.linalg.norm(qe)
        de = de / np.linalg.norm(de, axis=1, keepdims=True)
        s = de @ qe
        o = np.argsort(-s)
        rk.append({"query": q, "ranking": [(ds[i][:40], round(float(s[i]), 3)) for i in o]})
    res["quality"] = rk
    return res


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        print("JSON:" + json.dumps(run_one(sys.argv[2])))
        sys.exit()
    names = sys.argv[1:] or list(SPECS)
    allr = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for n in names:
        print("running", n, flush=True)
        p = subprocess.run([sys.executable, __file__, "--one", n], capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("JSON:")]
        if line:
            allr[n] = json.loads(line[0][5:])
        else:
            allr[n] = {"error": p.stderr[-800:]}
            print(p.stderr[-800:])
        json.dump(allr, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("done")
