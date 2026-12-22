"""Fresh-process peak RSS for a synthetic long annotation request on the toy project.

Run once per configuration:
  uv run python bench/serving_limits.py python --mentions 1000 --limit 1000
  uv run python bench/serving_limits.py python --mentions 1000 --limit 160
The same comparison accepts `rust` for the Rust batch engine.
"""

import argparse
import json
import resource
import sys
import tempfile
from pathlib import Path

from batch_throughput import toy_apps
from fastapi.testclient import TestClient

from lince.core.env import AnnotationEnv
from lince.serving.api import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("python", "rust"))
    parser.add_argument("--mentions", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=160)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        kb, dis, rust, _ = toy_apps(Path(directory), threads=1)
        limits = AnnotationEnv(max_mentions=args.limit, batch_threads=1)
        app = create_app(
            kb,
            writable=False,
            disambiguator=dis,
            batch_engine=rust if args.engine == "rust" else None,
            limits=limits,
        )
        divisor = 2**20 if sys.platform == "darwin" else 2**10
        with TestClient(app) as client:
            warm = {"documents": [{"text": "Santos", "mentions": [{"start": 0, "end": 6}]}]}
            client.post("/disambiguate/batch", json=warm).raise_for_status()
            warm_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor
            text = " ".join(["Santos"] * args.mentions)
            mentions = [{"start": 7 * k, "end": 7 * k + 6} for k in range(args.mentions)]
            document = {"text": text, "mentions": mentions}
            response = client.post("/disambiguate/batch", json={"documents": [document]})
            response.raise_for_status()
            item = response.json()["results"][0]
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor
        kb.close()
    print(
        json.dumps(
            {
                "engine": args.engine,
                "mentions": args.mentions,
                "limit": args.limit,
                "document_status": item.get("error", {}).get("status", 200),
                "warm_peak_mib": round(warm_peak, 2),
                "peak_mib": round(peak, 2),
            }
        )
    )


if __name__ == "__main__":
    main()
