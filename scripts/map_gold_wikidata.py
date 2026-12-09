"""Map DBpedia gold URIs of NIF corpora to Wikidata QIDs via enwiki titles (Wikidata API)."""

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from lince.corpus.nif import read_nif

DBR = "http://dbpedia.org/resource/"
API = "https://en.wikipedia.org/w/api.php"


def titles_to_qids(titles):
    """enwiki API: follows normalisation and redirects, returns {requested title: QID}."""
    out = {}
    for i in range(0, len(titles), 50):
        chunk = titles[i : i + 50]
        q = urllib.parse.urlencode(
            {
                "action": "query",
                "titles": "|".join(chunk),
                "redirects": 1,
                "prop": "pageprops",
                "ppprop": "wikibase_item",
                "format": "json",
                "formatversion": 2,
            }
        )
        req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": "lince-research/0.1"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.load(r)["query"]
                break
            except urllib.error.HTTPError as e:
                if e.code != 429 or attempt == 4:
                    raise
                time.sleep(int(e.headers.get("Retry-After", 10)))
        back = {t: t for t in chunk}
        for n in data.get("normalized", []):
            back[n["to"]] = back.get(n["from"], n["from"])
        for n in data.get("redirects", []):
            back[n["to"]] = back.get(n["from"], n["from"])
        for page in data.get("pages", []):
            qid = page.get("pageprops", {}).get("wikibase_item")
            if qid and page["title"] in back:
                out[back[page["title"]]] = qid
        time.sleep(1.0)
    return out


def main():
    golds = set()
    for f in sys.argv[1:]:
        for d in read_nif(f):
            golds.update(m.gold for m in d.mentions if m.gold and m.gold.startswith(DBR))
    title = {g: urllib.parse.unquote(g[len(DBR) :]).replace("_", " ") for g in golds}
    found = titles_to_qids(sorted(set(title.values())))
    rows = sorted((g, found.get(title[g], "")) for g in golds)
    Path("data/corpus/gold_wikidata.tsv").write_text(
        "".join(f"{g}\t{q}\n" for g, q in rows), encoding="utf-8"
    )
    print(f"{sum(1 for _, q in rows if q)}/{len(rows)} gold URIs mapped")


main()
