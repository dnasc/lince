"""Accuracy and latency of the disambiguator on NIF corpora.

    uv run python bench/evaluate.py data/kb/wd5m.duckdb data/corpus/kore50.ttl --wikidata
    (corpus may also be aida:testb / aida:testa / aida:train)

Two scores on the same predictions. In-KB accuracy: correct / mentions whose gold entity is
in the linker's KB. GERBIL D2KB micro-F1 (``gerbil_d2kb``): every gold mention, NIL included,
against the reference KB (Wikidata with ``--wikidata``, else the linker's KB), so a gold entity
missing from the linker's KB counts as an error instead of leaving the denominator.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from lince.corpus.aida import read_aida
from lince.corpus.format import read_corpus
from lince.corpus.nif import read_nif
from lince.kb.adapters import WIKIDATA
from lince.kb.store import LABEL, Config, KnowledgeBase
from lince.ranking.disambiguate import Disambiguator, Settings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.kb_lock import hold, lock_path  # noqa: E402

WIKIDATA_ENTITY = "http://www.wikidata.org/entity/"


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "p": round(p, 4), "r": round(r, 4), "f1": round(f1, 4)}


def _d2kb(pairs: list[tuple[str | None, str | None]], omit_unlinked: bool) -> dict[str, dict]:
    micro, kb, ee = [0, 0, 0], [0, 0, 0], [0, 0, 0]
    for gold, pred in pairs:
        annotated = pred is not None or not omit_unlinked
        if annotated and gold == pred:
            micro[0] += 1
            (ee if gold is None else kb)[0] += 1
            continue
        micro[2] += 1
        (ee if gold is None else kb)[2] += 1
        if annotated:
            micro[1] += 1
            (ee if pred is None else kb)[1] += 1
    return {"micro": _prf(*micro), "in_kb": _prf(*kb), "ee": _prf(*ee)}


def gerbil_d2kb(pairs: Iterable[tuple[str | None, str | None]]) -> dict[str, dict]:
    """GERBIL D2KB micro scores over one (gold, predicted) pair per gold mention.

    ``None`` is NIL on both sides: a gold outside the reference KB, or a mention left unlinked.
    GERBIL matches a gold and a system marking on the same span when both URIs are in the same
    KB, or when neither is in a known KB, so two NILs match
    (``matching/impl/AbstractMeaningMatchingsSearcher.findMatchings``). Gold URIs that do not
    resolve become synthetic, hence NIL (``dataset/check/impl/EntityCheckerManagerImpl``). What
    an unlinked mention scores depends on what the adapter sends. The top-level scores assume it
    sends the span with a non-KB URI: one prediction per gold span, a mismatch is a false
    positive and a false negative, and micro P = R = F1 = accuracy over all mentions.
    ``strict`` assumes the adapter omits the span: an unlinked mention is only a false negative
    and never matches a NIL gold (``matching/impl/MatchingsCounterImpl``). ``in_kb`` and ``ee``
    are GERBIL's InKB and EE columns.
    """
    pairs = list(pairs)
    return {**_d2kb(pairs, omit_unlinked=False), "strict": _d2kb(pairs, omit_unlinked=True)}


def reference_gold(gold: str | None, wikidata: bool, in_kb: set[str]) -> str | None:
    """The gold as GERBIL sees it: an entity of the reference KB, or None (NIL)."""
    if gold is None:
        return None
    if wikidata:
        return gold if gold.startswith(WIKIDATA_ENTITY) else None
    return gold if gold in in_kb else None


def read_docs(corpus: str):
    if corpus.startswith("aida:"):
        return read_aida(corpus.split(":", 1)[1])
    path = Path(corpus)
    if path.is_dir() or path.suffix in (".jsonl", ".parquet") or path.name.endswith(".jsonl.gz"):
        return read_corpus(path)
    return read_nif(path)


def pct(xs, q):
    return float(np.percentile(xs, q)) if xs else float("nan")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", type=Path, default=lock_path(), help="KB lock, held for the run")
    ap.add_argument("kb")
    ap.add_argument("corpus")
    ap.add_argument(
        "--wikidata", action="store_true", help="KB uses Wikidata ids; map gold via TSV"
    )
    ap.add_argument("--gold-map", default="data/corpus/gold_wikidata.tsv")
    ap.add_argument("--algorithm", default="hits")
    ap.add_argument("--max-depth", type=int, default=2)
    ap.add_argument("--max-out-degree", type=int, default=None)
    ap.add_argument("--partial-names-k", type=int, default=0)
    ap.add_argument("--acronym", action="store_true", help="MAG acronym-first alias lookup")
    ap.add_argument("--stem-fallback", action="store_true", help="MAG Lancaster-stem retry")
    ap.add_argument("--dense", default=None, help="dense index dir (scripts/build_dense.py)")
    ap.add_argument("--dense-k", type=int, default=0)
    ap.add_argument("--dense-pool", type=int, default=50_000)
    ap.add_argument("--kge", default=None, help="graph embedding dir (scripts/build_fastrp.py)")
    ap.add_argument("--prune-model", default=None)
    ap.add_argument("--prune-k", type=int, default=10)
    ap.add_argument("--graph-mode", choices=["bfs", "fast"], default="bfs")
    ap.add_argument("--prior-k", type=int, default=0)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--model", default=None, help="CatBoost model for --algorithm ranker")
    ap.add_argument(
        "--coref", action="store_true", help="in-document coreference candidates + features"
    )
    ap.add_argument("--coref-k", type=int, default=5)
    ap.add_argument("--team", default=None, help="team flags dir (scripts/build_team_flags.py)")
    ap.add_argument(
        "--gnn", default=None, help="relational-SIGN embedding dir (scripts/train_gnn.py)"
    )
    ap.add_argument(
        "--types", default=None, help="entity type dir (scripts/build_types.py + train_typer.py)"
    )
    ap.add_argument(
        "--doc-context", action="store_true", help="whole-document description similarity"
    )
    ap.add_argument("--model2", default=None, help="second-pass model (enables the second pass)")
    ap.add_argument("--graph-extra", default="", help="extra graph feature groups: pr,mw,ppr")
    ap.add_argument(
        "--drop-features", default="", help="feature names the model was trained without"
    )
    ap.add_argument("--memindex", action="store_true", help="in-memory lookup index")
    ap.add_argument("--json", default=None)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    with hold(args.lock):
        measure(args)


def measure(args) -> None:
    cfg = WIKIDATA if args.wikidata else Config()
    kb = KnowledgeBase(args.kb, cfg, read_only=True)
    t0 = time.time()
    _ = kb.graph  # load CSR
    load_s = time.time() - t0
    index_s = index_mb = None
    if args.memindex:
        t1 = time.time()
        idx = kb.load_index()
        index_s, index_mb = round(time.time() - t1, 1), idx.nbytes() // 2**20
    settings = Settings(
        algorithm=args.algorithm,
        max_depth=args.max_depth,
        max_out_degree=args.max_out_degree,
        fuzzy_kind=LABEL if args.wikidata else 1,
        common_entities=args.wikidata,
        partial_names_k=args.partial_names_k,
        acronym=args.acronym,
        stem_fallback=args.stem_fallback,
        prior_k=args.prior_k,
        beta=args.beta,
        model_path=args.model,
        dense_path=args.dense,
        dense_k=args.dense_k,
        dense_pool=args.dense_pool,
        kge_path=args.kge,
        prune_model_path=args.prune_model,
        prune_k=args.prune_k,
        graph_mode=args.graph_mode,
        coref=args.coref,
        coref_k=args.coref_k,
        team_path=args.team,
        type_path=args.types,
        doc_context=args.doc_context,
        gnn_path=args.gnn,
        second_pass=bool(args.model2),
        model2_path=args.model2,
        graph_extra=tuple(x for x in args.graph_extra.split(",") if x),
        drop_features=tuple(x for x in args.drop_features.split(",") if x),
    )
    dis = Disambiguator(kb, settings)

    gold_map = {}
    if args.wikidata and not args.corpus.startswith("aida:"):
        for line in Path(args.gold_map).read_text(encoding="utf-8").splitlines():
            g, q = line.split("\t")
            if q:
                gold_map[g] = "http://www.wikidata.org/entity/" + q

    is_aida = args.corpus.startswith("aida:")
    docs = read_docs(args.corpus)
    all_gold = {gold_map.get(m.gold, m.gold) for d in docs for m in d.mentions if m.gold}
    in_kb = set(kb.ids(all_gold))

    if docs:
        dis.run(docs[0])  # warm-up (lazy init, first page touches) outside the timings
    n = correct = no_cand = gold_in_cands = 0
    n_all = sum(1 for d in docs for m in d.mentions if m.gold)
    lat, cand_ms, graph_ms, rank_ms, nodes, edges = [], [], [], [], [], []
    errors = []
    pairs: list[tuple[str | None, str | None]] = []
    for d in docs:
        t = time.perf_counter()
        results, tr = dis.run(d)
        lat.append((time.perf_counter() - t) * 1e3)
        cand_ms.append(tr.ms_candidates)
        graph_ms.append(tr.ms_graph)
        rank_ms.append(tr.ms_rank)
        nodes.append(tr.subgraph_nodes)
        edges.append(tr.subgraph_edges)
        for r in results:
            g = gold_map.get(r.mention.gold, r.mention.gold)
            pairs.append((reference_gold(g, args.wikidata, in_kb), r.uri))
            if g not in in_kb:
                continue
            n += 1
            ok = r.uri == g
            correct += ok
            no_cand += not r.candidates
            gold_in_cands += any(u == g for u, _ in r.candidates)
            if not ok and len(errors) < 15:
                errors.append(
                    (
                        r.mention.surface,
                        g.rsplit("/", 1)[-1],
                        (r.uri or "-").rsplit("/", 1)[-1],
                        len(r.candidates),
                    )
                )

    out = {
        "corpus": args.corpus if is_aida else Path(args.corpus).name,
        "kb": Path(args.kb).name,
        "settings": {k: v for k, v in vars(args).items() if k != "lock"},
        "docs": len(docs),
        "mentions_in_kb": n,
        "accuracy": round(correct / n, 4) if n else None,
        "mentions_all": n_all,
        "accuracy_all_mentions": round(correct / n_all, 4) if n_all else None,
        "gerbil_d2kb": gerbil_d2kb(pairs),
        "candidate_recall": round(gold_in_cands / n, 4) if n else None,
        "no_candidate": no_cand,
        "csr_load_s": round(load_s, 2),
        "index_build_s": index_s,
        "index_mb": index_mb,
        "latency_ms": {
            "p50": round(pct(lat, 50), 1),
            "p90": round(pct(lat, 90), 1),
            "max": round(max(lat), 1),
            "mean": round(statistics.mean(lat), 1),
        },
        "stage_ms_p50": {
            "candidates": round(pct(cand_ms, 50), 1),
            "bfs": round(pct(graph_ms, 50), 2),
            "rank": round(pct(rank_ms, 50), 2),
        },
        "subgraph_p50": {"nodes": int(pct(nodes, 50)), "edges": int(pct(edges, 50))},
        "subgraph_max": {"nodes": max(nodes), "edges": max(edges)},
        "sample_errors": errors,
    }
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
