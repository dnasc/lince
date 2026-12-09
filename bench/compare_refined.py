"""ReFinED on AIDA testb with given spans. Run with the isolated venv:
.tmp/bench-venvs/refined/bin/python bench/compare_refined.py --model wikipedia_model_with_numbers --device cpu
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from compare_common import in_kb_uris, load_avg, load_docs, score

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="wikipedia_model_with_numbers")
ap.add_argument("--entity-set", default="wikipedia")
ap.add_argument("--device", default="cpu")
ap.add_argument("--repeats", type=int, default=2)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", default=None)
a = ap.parse_args()

from refined.data_types.base_types import Span
from refined.inference.processor import Refined

t0 = time.time()
r = Refined.from_pretrained(
    model_name=a.model,
    entity_set=a.entity_set,
    device=a.device,
    data_dir=".tmp/refined-data",
    use_precomputed_descriptions=True,
)
load_s = time.time() - t0
docs = load_docs()
if a.limit:
    docs = docs[: a.limit]
kb = in_kb_uris(docs)


def run():
    pred, _nodoc = {}, 0
    t = time.perf_counter()
    for d in docs:
        spans = [Span(text=m.surface, start=m.start, ln=m.end - m.start) for m in d.mentions]
        out = r.process_text(d.text, spans=spans)
        by = {(s.start, s.ln): s for s in out}
        for m in d.mentions:
            s = by.get((m.start, m.end - m.start))
            e = s.predicted_entity if s is not None else None
            q = getattr(e, "wikidata_entity_id", None) if e is not None else None
            pred[(d.id, m.start, m.end)] = (
                f"http://www.wikidata.org/entity/{q}" if q and q.startswith("Q") else None
            )
    return time.perf_counter() - t, pred


times = []
for _ in range(a.repeats):
    dt, pred = run()
    times.append(dt)
    print("run", dt, load_avg(), flush=True)
res = {
    "system": "ReFinED",
    "model": a.model,
    "device": a.device,
    "entity_set": a.entity_set,
    "docs": len(docs),
    "model_load_s": round(load_s, 1),
    "run_s": [round(x, 1) for x in times],
    "docs_per_s_best": round(len(docs) / min(times), 3),
    "loadavg_end": load_avg(),
    **score(docs, pred, kb),
    "none_predictions": sum(v is None for v in pred.values()),
}
print(json.dumps(res))
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
