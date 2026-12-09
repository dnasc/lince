"""Build a DBpedia subset for a NIF corpus from the public SPARQL endpoint.

downloads.dbpedia.org (the dump host) refused connections when this was
written, so the subset is pulled from https://dbpedia.org/sparql instead. It
holds every triple AGDISTIS can touch for the corpus with ``maxDepth = 2``:

1. labels, redirects and disambiguation links for each mention's label forms
   (redirect and disambiguation labels become ``skos:altLabel`` surface forms);
2. ``rdf:type``, redirect and disambiguation facts for every candidate;
3. out-edges (``dbo:`` predicate, ``dbr:`` object) of the candidates, then of
   their neighbours: the exact edge set a depth-2 BFS can reach.

Output: N-Triples files in ``--out``, ready for ``lince ingest``.

Usage: uv run python scripts/fetch_dbpedia_subset.py data/corpus/kore50.ttl --out data/raw/kore50
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lince.nif import read_nif
from lince.text import domain_whitelist, label_variants

ENDPOINT = "https://dbpedia.org/sparql"
DBR = "http://dbpedia.org/resource/"
DBO = "http://dbpedia.org/ontology/"
RDFS_LABEL = "http://www.w3.org/2000/01/rdf-schema#label"
SKOS_ALT = "http://www.w3.org/2004/02/skos/core#altLabel"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
REDIRECT = DBO + "wikiPageRedirects"
DISAMB = DBO + "wikiPageDisambiguates"
OTHER_TYPE = "urn:agdistis:non-whitelisted-type"
ROW_CAP = 10_000  # Virtuoso's result-size limit on the public endpoint
# dbo: predicates that are page metadata, not facts (absent from the 2016 mappingbased files)
SKIP_PRED = {
    DBO + "wikiPageWikiLink",
    DBO + "wikiPageExternalLink",
    DBO + "wikiPageID",
    DBO + "wikiPageRevisionID",
    DBO + "wikiPageLength",
    DBO + "wikiPageOutDegree",
    DBO + "thumbnail",
    DBO + "wikiPageUsesTemplate",
    DBO + "abstract",
}


class PartialRows(list):
    """Rows from a query the endpoint cut short."""


_lock = threading.Lock()
_stats = {"queries": 0, "rows": 0, "retries": 0}


def sparql(query: str, tries: int = 6) -> list[dict]:
    data = urllib.parse.urlencode({"query": query, "format": "application/sparql-results+json"})
    for attempt in range(tries):
        try:
            req = urllib.request.Request(
                ENDPOINT,
                data=data.encode(),
                headers={
                    "Accept": "application/sparql-results+json",
                    "User-Agent": "lince-research/0.1",
                },
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                rows = json.load(resp)["results"]["bindings"]
                # Virtuoso "anytime" queries return partial results with HTTP 200
                if resp.headers.get("X-SQL-State") or resp.headers.get(
                    "X-Exec-Milliseconds-Partial"
                ):
                    with _lock:
                        _stats["partial"] = _stats.get("partial", 0) + 1
                    rows = PartialRows(rows)
            with _lock:
                _stats["queries"] += 1
                _stats["rows"] += len(rows)
            return rows
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ConnectionError) as exc:
            with _lock:
                _stats["retries"] += 1
            if attempt == tries - 1:
                raise RuntimeError(f"SPARQL failed after {tries} tries: {exc}") from exc
            time.sleep(2**attempt)
    return []


def lit(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)  # N-Triples string escaping is JSON-compatible here


def iri(u: str) -> str:
    return "<" + u.replace(">", "%3E").replace(" ", "%20") + ">"


def values_iris(uris: list[str]) -> str:
    return " ".join(iri(u) for u in uris)


def fetch_split(make_query, items: list[str], parse) -> list[tuple]:
    """Run a batched query; split the batch in two while the row cap is hit."""
    try:
        rows = sparql(make_query(items), tries=3 if len(items) == 1 else 4)
    except RuntimeError as exc:
        if len(items) > 1:
            mid = len(items) // 2
            return fetch_split(make_query, items[:mid], parse) + fetch_split(
                make_query, items[mid:], parse
            )
        print(f"  skipped {items[0]!r}: {exc}", file=sys.stderr, flush=True)
        with _lock:
            _stats["skipped"] = _stats.get("skipped", 0) + 1
        return []
    if (len(rows) >= ROW_CAP or isinstance(rows, PartialRows)) and len(items) > 1:
        mid = len(items) // 2
        return fetch_split(make_query, items[:mid], parse) + fetch_split(
            make_query, items[mid:], parse
        )
    if len(rows) >= ROW_CAP or isinstance(rows, PartialRows):
        print(f"  warning: {items[0]} returned partial/capped results", file=sys.stderr)
    return [t for r in rows for t in parse(r)]


def run_batches(
    name: str, items: list[str], size: int, make_query, parse, workers: int
) -> list[tuple]:
    batches = [items[i : i + size] for i in range(0, len(items), size)]
    out: list[tuple] = []
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(lambda b: fetch_split(make_query, b, parse), batches)):
            out.extend(res)
            if (i + 1) % 25 == 0 or i + 1 == len(batches):
                print(
                    f"  {name}: {i + 1}/{len(batches)} batches, {len(out):,} triples, "
                    f"{time.time() - t0:.0f}s",
                    flush=True,
                )
    return out


def q_labels(forms: list[str]) -> str:
    """One form per query: VALUES over literals makes Virtuoso time out silently."""
    (f,) = forms
    lab, dis = lit(f) + "@en", lit(f + " (disambiguation)") + "@en"
    return f"""SELECT ?kind ?src ?e ?form WHERE {{
      BIND({lit(f)} AS ?form)
      {{ ?e <{RDFS_LABEL}> {lab} . BIND("label" AS ?kind) BIND(?e AS ?src) }}
      UNION {{ ?src <{RDFS_LABEL}> {lab} . ?src <{REDIRECT}> ?e . BIND("redirect" AS ?kind) }}
      UNION {{ ?src <{RDFS_LABEL}> {lab} . ?src <{DISAMB}> ?e . BIND("disamb" AS ?kind) }}
      UNION {{ ?src <{RDFS_LABEL}> {dis} . ?src <{DISAMB}> ?e . BIND("disamb" AS ?kind) }}
      FILTER(STRSTARTS(STR(?e), "{DBR}"))
    }}"""


def p_labels(r: dict) -> list[tuple]:
    kind, src, e, form = r["kind"]["value"], r["src"]["value"], r["e"]["value"], r["form"]["value"]
    if kind == "label":
        return [(e, RDFS_LABEL, form, True)]
    if kind == "redirect":
        return [(src, RDFS_LABEL, form, True), (src, REDIRECT, e, False), (e, SKOS_ALT, form, True)]
    return [(src, DISAMB, e, False), (e, SKOS_ALT, form, True)]


def q_facts(uris: list[str]) -> str:
    return f"""SELECT ?s ?p ?o WHERE {{
      VALUES ?s {{ {values_iris(uris)} }}
      ?s ?p ?o . FILTER(?p IN (<{RDF_TYPE}>, <{REDIRECT}>, <{DISAMB}>))
    }}"""


def p_facts(r: dict) -> list[tuple]:
    return [(r["s"]["value"], r["p"]["value"], r["o"]["value"], False)]


def q_edges(uris: list[str]) -> str:
    return f"""SELECT ?s ?p ?o WHERE {{
      VALUES ?s {{ {values_iris(uris)} }}
      ?s ?p ?o .
      FILTER(STRSTARTS(STR(?p), "{DBO}") && isIRI(?o) && STRSTARTS(STR(?o), "{DBR}"))
      FILTER(?p NOT IN ({", ".join(iri(p) for p in sorted(SKIP_PRED))}))
    }}"""


def write_nt(path: Path, triples: list[tuple]) -> None:
    seen = set()
    with path.open("w", encoding="utf-8") as fh:
        for s, p, o, is_lit in triples:
            key = (s, p, o, is_lit)
            if key in seen:
                continue
            seen.add(key)
            obj = lit(o) + "@en" if is_lit else iri(o)
            fh.write(f"{iri(s)} {iri(p)} {obj} .\n")
    print(f"  wrote {len(seen):,} triples to {path}")


def compress_types(facts: list[tuple]) -> list[tuple]:
    """Keep whitelisted types; collapse every other type into one marker per entity.

    ``DomainWhiteLister.fitsIntoDomain`` only asks "no type at all, or any
    whitelisted type", so this keeps its answer while dropping ~20 rows per entity.
    """
    white = domain_whitelist()
    out, marked = [], set()
    for s, p, o, is_lit in facts:
        if p != RDF_TYPE or o in white:
            out.append((s, p, o, is_lit))
        elif s not in marked and "wordnet" not in o and "wikicategory" not in o:
            marked.add(s)
            out.append((s, p, OTHER_TYPE, False))
        elif s not in marked:
            # wordnet/wikicategory types still mean "has a type" for fitsIntoDomain
            marked.add(s)
            out.append((s, p, OTHER_TYPE, False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpora", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-depth", type=int, default=2)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    forms: set[str] = set()
    for c in args.corpora:
        for doc in read_nif(c):
            for m in doc.mentions:
                forms.update(v for v in label_variants(m.surface) if v)
                forms.add(m.surface)
    forms_l = sorted(forms)
    print(f"{len(forms_l)} label forms from {len(args.corpora)} corpora")

    t0 = time.time()
    labels = run_batches("labels", forms_l, 1, q_labels, p_labels, args.workers)
    write_nt(out / "01_labels.nt", labels)

    cands = sorted(
        {t[0] for t in labels if t[1] in (SKOS_ALT, RDFS_LABEL)}
        | {t[2] for t in labels if t[1] == REDIRECT}
    )
    print(f"{len(cands):,} candidate resources")
    facts = run_batches("facts", cands, 60, q_facts, p_facts, args.workers)
    targets = sorted({o for _, p, o, _ in facts if p == REDIRECT} - set(cands))
    print(f"{len(targets):,} redirect targets outside the candidate set")
    facts += run_batches("facts (targets)", targets, 60, q_facts, p_facts, args.workers)
    facts = compress_types(facts)
    write_nt(out / "02_facts.nt", facts)

    redirect_of = {s: o for s, p, o, _ in facts if p == REDIRECT}
    disamb = {s for s, p, _, _ in facts if p == DISAMB}
    level = sorted({redirect_of.get(c, c) for c in cands} - disamb)
    seen = set(level)
    for depth in range(args.max_depth):
        print(f"depth {depth}: expanding {len(level):,} nodes")
        edges = run_batches(f"edges d{depth}", level, 40, q_edges, p_facts, args.workers)
        write_nt(out / f"03_edges_d{depth}.nt", edges)
        nxt = {o for _, _, o, _ in edges} - seen
        seen |= nxt
        level = sorted(nxt)

    print(f"done in {time.time() - t0:.0f}s; {_stats}")


if __name__ == "__main__":
    main()
