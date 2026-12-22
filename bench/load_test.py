"""HTTP load test: AIDA testb documents at several concurrency levels against a running server.

    uv run lince --kb data/kb/wd5m.duckdb --wikidata serve --algorithm ranker ... &
    uv run python bench/load_test.py --url http://127.0.0.1:8080 --levels 1,4,16 --json out.json

Each level sends the same documents (``--docs``) with that many requests in flight and reports
throughput and latency percentiles. Responses are checked against the level-1 answers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

import httpx
import numpy as np

from lince.corpus.aida import read_aida


def annotate(doc) -> dict:
    """The ``/disambiguate`` request of a corpus document (overlapping mentions dropped)."""
    mentions, pos = [], 0
    for m in doc.mentions:
        if m.start < pos:
            continue
        mentions.append({"start": m.start, "end": m.end})
        pos = m.end
    return {"text": doc.text, "mentions": mentions}


async def level(url: str, texts: list[dict], conc: int) -> tuple[dict, list]:
    sem = asyncio.Semaphore(conc)
    lat: list[float] = [0.0] * len(texts)
    answers: list = [None] * len(texts)
    async with httpx.AsyncClient(timeout=300, limits=httpx.Limits(max_connections=conc)) as client:

        async def one(i: int) -> None:
            async with sem:
                t = time.perf_counter()
                r = await client.post(f"{url}/disambiguate", json=texts[i])
                lat[i] = (time.perf_counter() - t) * 1e3
                r.raise_for_status()
                answers[i] = [e["entity"] for e in r.json()["entities"]]

        t0 = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(len(texts))))
        wall = time.perf_counter() - t0
    a = np.array(lat)
    return {
        "concurrency": conc,
        "docs": len(texts),
        "docs_per_s": round(len(texts) / wall, 1),
        "p50": round(float(np.percentile(a, 50)), 1),
        "p90": round(float(np.percentile(a, 90)), 1),
        "p99": round(float(np.percentile(a, 99)), 1),
        "max": round(float(a.max()), 1),
    }, answers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--levels", default="1,4,16")
    ap.add_argument("--docs", type=int, default=231)
    ap.add_argument("--label", default="")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    texts = [annotate(d) for d in read_aida("testb")[: args.docs]]
    asyncio.run(level(args.url, texts[:10], 2))  # warm-up
    rows, ref = [], None
    for c in [int(x) for x in args.levels.split(",")]:
        row, answers = asyncio.run(level(args.url, texts, c))
        if ref is None:
            ref = answers
        row["same_answers_as_first_level"] = answers == ref
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"label": args.label, "levels": rows}, f, indent=1)


if __name__ == "__main__":
    main()
