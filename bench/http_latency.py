"""End-to-end HTTP latency of POST /disambiguate over NIF corpora (sequential client)."""

import json
import sys
import time

import httpx
import numpy as np

from lince.nif import read_nif

url = sys.argv[1]
client = httpx.Client(timeout=120)
for _ in range(120):  # wait for the server to be up
    try:
        client.get(url + "/kb/stats")
        break
    except httpx.HTTPError:
        time.sleep(0.5)

for corpus in sys.argv[2:]:
    texts = []
    for d in read_nif(corpus):
        out, pos = [], 0
        for m in sorted(d.mentions, key=lambda m: m.start):
            if m.start < pos:
                continue  # overlapping mention
            out += [d.text[pos : m.start], "<entity>", d.text[m.start : m.end], "</entity>"]
            pos = m.end
        texts.append("".join(out) + d.text[pos:])
    client.post(url + "/disambiguate", json={"text": texts[0]})  # warm-up
    lat = []
    for t in texts:
        s = time.perf_counter()
        r = client.post(url + "/disambiguate", json={"text": t})
        r.raise_for_status()
        lat.append((time.perf_counter() - s) * 1e3)
    print(
        json.dumps(
            {
                "corpus": corpus.rsplit("/", 1)[-1],
                "requests": len(lat),
                "p50_ms": round(float(np.percentile(lat, 50)), 1),
                "p90_ms": round(float(np.percentile(lat, 90)), 1),
                "p99_ms": round(float(np.percentile(lat, 99)), 1),
                "max_ms": round(max(lat), 1),
                "mean_ms": round(float(np.mean(lat)), 1),
            }
        )
    )
