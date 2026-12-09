"""DBpedia Spotlight /rest/disambiguate with given spots on AIDA testb. NOT RUN in the original session
(downloads.dbpedia.org and api.dbpedia-spotlight.org refused connections on 2026-12-08).
   uv run --no-sync python bench/compare_spotlight.py --endpoint http://localhost:2222/rest   (local docker)
DBpedia URIs -> QIDs via data/corpus/gold_wikidata.tsv, else Wikipedia pageprops (cached in .tmp/dbp2qid.json).
"""

import argparse
import html
import json
import os
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(__file__))
from compare_common import in_kb_uris, load_avg, load_docs, score

UA = "lince-research/0.1"
ap = argparse.ArgumentParser()
ap.add_argument("--endpoint", default="http://localhost:2222/rest")
ap.add_argument("--repeats", type=int, default=2)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", default=None)
a = ap.parse_args()
docs = load_docs()[: a.limit or None]
kb = in_kb_uris(docs)
tsv = dict(l.rstrip("\n").split("\t") for l in open("data/corpus/gold_wikidata.tsv") if "\t" in l)
cache_p = ".tmp/dbp2qid.json"
cache = json.load(open(cache_p)) if os.path.exists(cache_p) else {}


def annotate(d):
    out, last = [], 0
    for m in d.mentions:
        out.append(html.escape(d.text[last : m.start]))
        out.append(f'<a href="x">{html.escape(d.text[m.start : m.end])}</a>')
        last = m.end
    out.append(html.escape(d.text[last:]))
    body = urllib.parse.urlencode(
        {"text": "<div>" + "".join(out) + "</div>", "confidence": "0", "support": "0"}
    ).encode()
    req = urllib.request.Request(
        a.endpoint.rstrip("/") + "/disambiguate",
        body,
        {"Accept": "application/json", "User-Agent": UA},
    )
    return json.load(urllib.request.urlopen(req, timeout=120))


def qid(uri):
    if uri in tsv:
        return tsv[uri]
    if uri in cache:
        return cache[uri]
    title = urllib.parse.unquote(uri.rsplit("/", 1)[1])
    url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
        {
            "action": "query",
            "titles": title,
            "prop": "pageprops",
            "ppprop": "wikibase_item",
            "redirects": 1,
            "format": "json",
        }
    )
    time.sleep(0.2)
    r = json.load(
        urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=30)
    )
    v = next(iter(r["query"]["pages"].values())).get("pageprops", {}).get("wikibase_item")
    cache[uri] = v
    return v


def run():
    raw, t = {}, time.perf_counter()
    for d in docs:
        raw[d.id] = annotate(d)
    return time.perf_counter() - t, raw


times = []
for _ in range(a.repeats):
    dt, raw = run()
    times.append(dt)
    print("run", dt, load_avg(), flush=True)
pred = {}
for d in docs:
    res = raw[d.id].get("Resources", [])
    by = {
        int(r["@offset"]): r for r in res
    }  # offsets are in the wrapped text: shift by len("<div>")
    for m in d.mentions:
        r = by.get(m.start + 5)
        q = qid(r["@URI"]) if r else None
        pred[(d.id, m.start, m.end)] = f"http://www.wikidata.org/entity/{q}" if q else None
json.dump(cache, open(cache_p, "w"))
res = {
    "system": "DBpedia Spotlight",
    "endpoint": a.endpoint,
    "docs": len(docs),
    "run_s": [round(x, 1) for x in times],
    "docs_per_s_best": round(len(docs) / min(times), 3),
    "loadavg_end": load_avg(),
    **score(docs, pred, kb),
}
print(json.dumps(res))
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
