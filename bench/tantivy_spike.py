"""Spike: tantivy vs the numpy MemIndex for label lookups on the same KB.

Builds a tantivy index from the DuckDB ``labels`` table (key = exact-match key,
label = letters-only, lower-cased, ASCII-folded tokens like Lucene's LiteralAnalyzer),
then runs the exact and conjunctive (AND + length window) lookups for every
mention of the corpora with both engines and compares time and results.

    uv run python bench/tantivy_spike.py data/kb/wd5m.duckdb .tmp/tantivy_wd5m [--build]
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import tantivy

from lince.adapters import WIKIDATA
from lince.kb import LABEL, KnowledgeBase
from lince.nif import read_nif
from lince.text import clean_corporation_affix, label_key, preprocess, tokens

ANALYZER = "letters"


def schema() -> tantivy.Schema:
    b = tantivy.SchemaBuilder()
    b.add_text_field("key", stored=False, tokenizer_name="raw", index_option="basic")
    b.add_text_field("label", stored=True, tokenizer_name=ANALYZER, index_option="basic")
    b.add_integer_field("entity", stored=True, indexed=False, fast=True)
    b.add_integer_field("kind", stored=False, indexed=True)
    b.add_integer_field("len", stored=False, indexed=True, fast=True)
    return b.build()


def analyzer() -> tantivy.TextAnalyzer:
    return (
        tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.regex(r"\p{L}+"))
        .filter(tantivy.Filter.lowercase())
        .filter(tantivy.Filter.ascii_fold())
        .build()
    )


def open_index(path: Path) -> tantivy.Index:
    idx = tantivy.Index(schema(), path=str(path), reuse=True)
    idx.register_tokenizer(ANALYZER, analyzer())
    return idx


def build(db: str, path: Path) -> dict:
    path.mkdir(parents=True, exist_ok=True)
    idx = tantivy.Index(schema(), path=str(path), reuse=False)
    idx.register_tokenizer(ANALYZER, analyzer())
    w = idx.writer(heap_size=1_500_000_000, num_threads=8)
    con = duckdb.connect(db, read_only=True)
    t0 = time.time()
    n = 0
    reader = con.sql(
        "SELECT key, label, entity, kind, length(label) AS len FROM labels"
    ).to_arrow_reader(200_000)
    for batch in reader:
        cols = batch.to_pydict()
        for k, lab, e, kd, ln in zip(
            cols["key"], cols["label"], cols["entity"], cols["kind"], cols["len"]
        ):
            w.add_document(tantivy.Document(key=k, label=lab, entity=e, kind=kd, len=ln))
        n += batch.num_rows
    w.commit()
    w.wait_merging_threads()
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return {"docs": n, "build_s": round(time.time() - t0, 1), "disk_mb": size // 2**20}


def mention_labels(corpora: list[str]) -> list[list[str]]:
    docs = []
    for c in corpora:
        for d in read_nif(c):
            docs.append(
                [preprocess(clean_corporation_affix(d.text[m.start : m.end])) for m in d.mentions]
            )
    return docs


def main() -> None:
    db, path = sys.argv[1], Path(sys.argv[2])
    out: dict = {}
    if "--build" in sys.argv:
        out["build"] = build(db, path)
        print(json.dumps(out["build"]), flush=True)

    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t = time.time()
    idx = open_index(path)
    idx.reload()
    searcher = idx.searcher()
    out["tantivy_open_s"] = round(time.time() - t, 2)
    sch = schema()
    win = 2 * (1 - 0.87)

    def _rows(hits) -> set:
        out = set()
        for _, a in hits:  # one stored-document read per hit
            d = searcher.doc(a)
            out.add((d.get_first("entity"), d.get_first("label")))
        return out

    def tv_exact(q: str) -> set:
        k = label_key(q)
        if not k:
            return set()
        query = tantivy.Query.boolean_query(
            [
                (tantivy.Occur.Must, tantivy.Query.term_query(sch, "key", k)),
                (tantivy.Occur.Must, tantivy.Query.term_query(sch, "kind", LABEL)),
            ]
        )
        return _rows(searcher.search(query, limit=10_000).hits)

    def tv_and(q: str) -> set:
        ts = sorted(set(tokens(q)))
        if not ts:
            return set()
        lo, hi = int(len(q) * (1 - win)), int(len(q) * (1 + win)) + 1
        clauses = [(tantivy.Occur.Must, tantivy.Query.term_query(sch, "label", t)) for t in ts]
        clauses.append((tantivy.Occur.Must, tantivy.Query.term_query(sch, "kind", LABEL)))
        clauses.append(
            (
                tantivy.Occur.Must,
                tantivy.Query.range_query(sch, "len", tantivy.FieldType.Integer, lo, hi),
            )
        )
        return _rows(searcher.search(tantivy.Query.boolean_query(clauses), limit=2000).hits)

    docs = mention_labels(["data/corpus/kore50.ttl", "data/corpus/reuters128.ttl"])
    for ms in docs[:3]:  # warm-up
        for q in ms:
            tv_exact(q), tv_and(q)
    tv_ms, agree_exact, agree_and, total = [], 0, 0, 0
    tv_res = []
    for ms in docs:
        s = time.perf_counter()
        r = [(tv_exact(q), tv_and(q)) for q in ms]
        tv_ms.append((time.perf_counter() - s) * 1e3)
        tv_res.append(r)
    out["tantivy_rss_mb"] = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0) // 2**20

    kb = KnowledgeBase(db, WIKIDATA, read_only=True)
    t = time.time()
    mem = kb.load_index()
    out["memindex_build_s"] = round(time.time() - t, 1)
    out["memindex_mb"] = mem.nbytes() // 2**20
    for ms in docs[:3]:
        mem.search_exact(ms, LABEL), mem.search_tokens(ms, LABEL, length_window=win)
    mem_ms = []
    for ms, r in zip(docs, tv_res):
        s = time.perf_counter()
        ex = mem.search_exact(ms, LABEL)
        an = mem.search_tokens(ms, LABEL, length_window=win)
        mem_ms.append((time.perf_counter() - s) * 1e3)
        for (te, ta), me, ma in zip(r, ex, an):
            total += 1
            agree_exact += te == set(me)
            agree_and += ta == set(ma)

    def stats(xs):
        return {
            "p50": round(float(np.percentile(xs, 50)), 2),
            "p90": round(float(np.percentile(xs, 90)), 2),
            "max": round(max(xs), 1),
        }

    out["per_document_lookup_ms"] = {"tantivy": stats(tv_ms), "memindex": stats(mem_ms)}
    out["result_agreement"] = {
        "mentions": total,
        "exact_equal": agree_exact,
        "and_equal": agree_and,
    }
    print(json.dumps(out, indent=1))
    Path("bench/results/tantivy_spike.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
