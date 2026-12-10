"""Split linking errors into recall misses (gold never reaches the ranker) and ranking misses.

    uv run python bench/error_split.py collect --models data/kb/ranker_combo_D_s0.cbm,... \
        --corpora kore50,testb --out .tmp/error_split
    uv run python bench/error_split.py report .tmp/error_split --corpus kore50
    uv run python bench/error_split.py whatif --model data/kb/ranker_combo_D_s0.cbm \
        --variants '{};{"prune_k": 30}' --corpora kore50,testb

``collect`` loads the KB once, runs the stages of ``Disambiguator.run`` one by one (candidates,
stage-1 prune, ranker) and writes one JSON line per mention: candidate sources of the gold, its
rank in the prior, the stage-1 pool and the final list, the ranker features of gold and
prediction, and for golds missing from the pool, whether a longer search list, partial names or
an acronym rule could have found them. The first model's predictions are checked against
``Disambiguator.run``. ``report`` needs no KB and prints markdown tables
(docs/reviews/2026-12-09-kore50-errors/report.md). ``whatif`` scores candidate-setting variants
with the unchanged models. ``collect`` and ``whatif`` hold the KB (about 5 GB): one at a time.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import re
from pathlib import Path

from lince.features.cache import load_docs
from lince.index.candidates import Candidates
from lince.kb.adapters import WIKIDATA
from lince.kb.store import LABEL, KnowledgeBase
from lince.ranking.disambiguate import Disambiguator, Settings, model_card_path
from lince.ranking.prune import keep_best, needs_pruning

WD = "http://www.wikidata.org/entity/"
CORPORA = {
    "testa": "testa",
    "testb": "testb",
    "kore50": "kore50",
    "reuters128": "reuters128",
}
STOP = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "but",
    "by",
    "for",
    "from",
    "had",
    "has",
    "have",
    "he",
    "her",
    "his",
    "i",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "she",
    "that",
    "the",
    "their",
    "they",
    "this",
    "to",
    "was",
    "were",
    "which",
    "who",
    "with",
    "after",
    "before",
    "over",
    "said",
    "also",
    "than",
    "there",
    "then",
    "them",
    "we",
    "you",
    "our",
    "not",
    "no",
    "all",
    "one",
    "two",
    "new",
    "more",
    "most",
    "other",
    "some",
    "such",
}


def settings_of(model: str) -> Settings:
    d = json.loads(Path(model_card_path(model)).read_text())["settings"]
    d = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}
    return Settings(**{**d, "algorithm": "ranker", "model_path": model})


def qid(uri: str | None) -> str | None:
    return uri[len(WD) :] if uri and uri.startswith(WD) else uri


def titles(root: str = "data/corpus") -> dict[str, str]:
    """Q id -> human title: AIDA's Wikipedia titles, then the DBpedia names behind the NIF golds."""
    import pyarrow.parquet as pq

    out: dict[str, str] = {}
    gm = Path(root) / "gold_wikidata.tsv"
    if gm.exists():
        for line in gm.read_text(encoding="utf-8").splitlines():
            g, _, q = line.partition("\t")
            if q:
                out[q] = re.sub(
                    r"%([0-9A-F]{2})", lambda m: chr(int(m[1], 16)), g.rsplit("/", 1)[1]
                )
    for f in sorted((Path(root) / "aida").glob("*.parquet")):
        for r in pq.read_table(f, columns=["entities"]).to_pylist():
            for e in r["entities"] or []:
                if e.get("qid") is not None and e.get("title"):
                    out.setdefault(f"Q{e['qid']}", e["title"])
    return {q: t.replace("_", " ") for q, t in out.items()}


def descriptions(qids: set[str], path: str = "data/kb/descriptions.parquet") -> dict[str, str]:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    t = pq.read_table(path, filters=[("qid", "in", sorted(qids))])
    return dict(zip(pc.cast(t["qid"], "string").to_pylist(), t["text"].to_pylist(), strict=True))


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOP}


class Collector:
    def __init__(self, kb: KnowledgeBase, models: list[str]):
        from catboost import CatBoost

        self.kb = kb
        self.dis = Disambiguator(kb, settings_of(models[0]))
        assert self.dis.s.graph_mode == "fast", "only graph_mode=fast is mirrored"
        self.names = self.dis.feature_names()
        self.cbs = []
        for m in models:
            card = json.loads(Path(model_card_path(m)).read_text())
            assert tuple(card["features"]) == self.names, m
            cb = CatBoost()
            cb.load_model(m)
            self.cbs.append(cb)
        self.deg = kb.in_degree()
        self.mismatch = 0

    def doc(self, doc, corpus: str) -> list[dict]:  # noqa: PLR0915
        dis, kb, s = self.dis, self.kb, self.dis.s
        gold_ids = kb.ids({m.gold for m in doc.mentions if m.gold})
        per_mention, seeds, priors = dis._candidates(doc)
        meta = {k: dict(v) for k, v in dis._tl.meta.items()}
        order = sorted(
            range(len(doc.mentions)), key=lambda i: len(doc.mentions[i].surface), reverse=True
        )
        labels = Candidates(kb, s, dis._tl, dis._memo, dis._pool_cache)._labels(doc, order)
        s1: dict[tuple[int, int], float] = {}
        kept, kseeds = per_mention, seeds
        if needs_pruning(s, per_mention):
            pairs, x = dis.cheap_features(doc, per_mention, priors)
            sc = dis._prune_model().predict(x, prediction_type="RawFormulaVal")
            s1 = {p: float(v) for p, v in zip(pairs, sc, strict=True)}
            kept, kseeds = keep_best(s, per_mention, seeds, pairs, sc, None)
        dis._tl.graph = kb.graph
        local = {int(u): k for k, u in enumerate(kseeds)}
        pairs, x = dis._features(doc, kept, priors, None, local)
        preds = [cb.predict(x, prediction_type="RawFormulaVal") for cb in self.cbs] if pairs else []
        row = {p: k for k, p in enumerate(pairs)}
        pos = {e: k for k, e in enumerate(kseeds)}
        ids = {e for c in per_mention for e in c} | set(gold_ids.values())
        uris = kb.uris(ids)
        check, _ = dis.run(doc)
        out = []
        for mi, m in enumerate(doc.mentions):
            g = gold_ids.get(m.gold, -1) if m.gold else -1
            pool = per_mention[mi]
            ranked = [
                sorted(kept[mi], key=lambda e, p=p: (-p[row[(mi, e)]], pos[e])) for p in preds
            ]
            if not preds:
                ranked = [[] for _ in self.cbs]
            pruned = [e for e in pool if e not in set(kept[mi])]
            pruned.sort(key=lambda e: -s1.get((mi, e), -1e9))
            full = (ranked[0] if ranked else []) + pruned
            pri = sorted(((p, e) for (j, e), p in priors.items() if j == mi), reverse=True)
            prank = {e: r + 1 for r, (_, e) in enumerate(pri)}
            s1rank = {
                e: r + 1 for r, e in enumerate(sorted(pool, key=lambda e: -s1.get((mi, e), -1e9)))
            }
            top0 = ranked[0][0] if ranked and ranked[0] else None
            if top0 is not None and uris[top0] != check[mi].uri:
                self.mismatch += 1

            def feats(e, mi=mi):
                k = row.get((mi, e))
                return None if k is None else dict(zip(self.names, map(float, x[k]), strict=True))

            rec = {
                "corpus": corpus,
                "doc": doc.id,
                "mi": mi,
                "start": m.start,
                "surface": m.surface,
                "label": labels[mi],
                "tag": m.tag,
                "gold": qid(m.gold),
                "in_kb": g >= 0,
                "gold_coarse": kb.COARSE[int(kb.coarse_types()[g])] if g >= 0 else None,
                "gold_deg": int(self.deg[g]) if g >= 0 else None,
                "pool_n": len(pool),
                "kept_n": len(kept[mi]),
                "top_prior": pri[0][0] if pri else 0.0,
                "gold_in_pool": g in pool,
                "gold_in_kept": g in kept[mi],
                "gold_src": sorted(meta.get((mi, g), {}).keys() - {"sim"}) if g >= 0 else [],
                "gold_prior": priors.get((mi, g), 0.0),
                "gold_prior_rank": prank.get(g),
                "gold_s1_rank": s1rank.get(g) if s1 else None,
                "gold_rank_all": full.index(g) + 1 if g in full else None,
                "gold_rank": [r.index(g) + 1 if g in r else None for r in ranked],
                "pred": [qid(uris[r[0]]) if r else None for r in ranked],
                "top": [
                    (qid(uris[e]), round(float(preds[0][row[(mi, e)]]), 3))
                    for e in (ranked[0][:5] if ranked else [])
                ],
                "gold_score": [float(p[row[(mi, g)]]) if (mi, g) in row else None for p in preds],
                "f_gold": feats(g),
                "f_pred": feats(top0) if top0 is not None else None,
                "f_second": feats(ranked[0][1]) if ranked and len(ranked[0]) > 1 else None,
            }
            if g >= 0 and g not in pool:
                rec |= self.probe(labels[mi], m.surface, g)
            out.append(rec)
        return out

    def probe(self, label: str, surface: str, g: int) -> dict:
        """Would another candidate rule have found ``g``? Ranks are by in-degree, as the rules cap."""
        kb, deg = self.kb, self.deg
        exact = [e for e, _ in kb.search_exact([label], LABEL)[0]]
        facts = kb.entity_facts(exact)
        exact_t = {facts[e][0] for e in exact}
        tok = kb.entities_with_tokens(label)
        tok_rank = None
        if g in set(tok.tolist()):
            tok_rank = int((deg[tok] > deg[g]).sum()) + 1
        pri = kb.prior([label, surface], k=100_000)
        pfacts = kb.entity_facts(e for lst in pri for e, _ in lst)
        prior_rank = None
        for lst in pri:
            for r, (e, _) in enumerate(lst):
                if pfacts[e][0] == g:
                    prior_rank = r + 1 if prior_rank is None else min(prior_rank, r + 1)
                    break
        labs = [
            r[0]
            for r in kb.con.execute(
                "SELECT label FROM labels WHERE entity = ? LIMIT 400", [g]
            ).fetchall()
        ]
        return {
            "p_exact_n": len(exact),
            "p_exact_has_gold": g in exact_t,
            "p_exact_deg_rank": (int(sum(deg[e] > deg[g] for e in exact_t)) + 1)
            if g in exact_t
            else None,
            "p_tokens_n": len(tok),
            "p_tokens_deg_rank": tok_rank,
            "p_prior_rank": prior_rank,
            "gold_labels": sorted(set(labs), key=len)[:60],
        }


def collect(args) -> None:
    kb = KnowledgeBase(args.kb, WIKIDATA, read_only=True)
    _ = kb.graph
    kb.load_index()
    col = Collector(kb, args.models.split(","))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tmap = titles()
    for name in args.corpora.split(","):
        docs = load_docs(CORPORA.get(name) or name)
        recs = []
        texts = {}
        for d in docs:
            recs += col.doc(d, name)
            texts[d.id] = d.text
        want = {q for r in recs for q in [r["gold"], *r["pred"]] if q and q.startswith("Q")}
        want |= {q for r in recs for q, _ in r["top"]}
        desc = descriptions(want)
        for r in recs:
            r["gold_title"] = tmap.get(r["gold"] or "")
            r["pred_title"] = tmap.get(r["pred"][0] or "") if r["pred"] else None
            r["gold_desc"] = (desc.get(r["gold"] or "") or "")[:160]
            r["pred_desc"] = (desc.get(r["pred"][0] or "") or "")[:160] if r["pred"] else ""
            r["top_desc"] = [(desc.get(q) or "")[:80] for q, _ in r["top"]]
            ctx = words(texts[r["doc"]]) - words(r["surface"])
            r["lex_gold"] = len(ctx & words(desc.get(r["gold"] or "") or ""))
            r["lex_pred"] = len(ctx & words(desc.get(r["pred"][0] or "") or "")) if r["pred"] else 0
            second = r["top"][1][0] if len(r["top"]) > 1 else ""
            r["lex_second"] = len(ctx & words(desc.get(second) or ""))
        with gzip.open(out / f"{name}.jsonl.gz", "wt", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        n = sum(r["in_kb"] for r in recs)
        ok = sum(r["in_kb"] and r["pred"] and r["pred"][0] == r["gold"] for r in recs)
        print(
            f"{name}: in-KB {n}, correct {ok}, run() mismatches so far {col.mismatch}", flush=True
        )


def whatif(args) -> None:
    """Candidate-setting variants scored with the unchanged stage-1 and ranker models (no
    retraining): pool recall, post-prune recall and accuracy per corpus."""
    import dataclasses

    from lince.ranking.modelcard import load_catboost

    kb = KnowledgeBase(args.kb, WIKIDATA, read_only=True)
    _ = kb.graph
    kb.load_index()
    base = settings_of(args.model)
    ranker = load_catboost(args.model)
    prune = load_catboost(base.prune_model_path) if base.prune_model_path else None
    corp = {c: load_docs(CORPORA.get(c) or c) for c in args.corpora.split(",")}
    out = {}
    for spec in args.variants.split(";"):
        ov = json.loads(spec) if spec.strip() else {}
        dis = Disambiguator(kb, dataclasses.replace(base, **ov))
        dis._cb = ranker
        if prune is not None:
            dis._cb1 = prune
        name = json.dumps(ov, sort_keys=True)
        out[name] = {}
        for c, docs in corp.items():
            n = pool = kept = ok = size = 0
            for d in docs:
                gold_ids = kb.ids({m.gold for m in d.mentions if m.gold})
                per_mention, _, _ = dis._candidates(d)
                res, _ = dis.run(d)
                for m, cands, r in zip(d.mentions, per_mention, res, strict=True):
                    g = gold_ids.get(m.gold) if m.gold else None
                    if g is None:
                        continue
                    n += 1
                    pool += g in cands
                    size += len(cands)
                    kept += any(u == m.gold for u, _ in r.candidates)
                    ok += r.uri == m.gold
            out[name][c] = {
                "n": n,
                "pool": pool,
                "kept": kept,
                "correct": ok,
                "pool_size": round(size / n, 1),
            }
        print(name, out[name], flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


def load(path: Path, corpus: str) -> list[dict]:
    with gzip.open(path / f"{corpus}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def norm(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def base_title(t: str | None) -> str:
    return re.sub(r"\s*\(.*\)$", "", t or "").strip()


def kind(r: dict) -> str:
    """Mention kind from surface vs gold title (heuristic; hand-checked on KORE50)."""
    surf = r["surface"]
    st = norm(surf)
    title = base_title(r.get("gold_title"))
    tt = norm(title)
    if not tt:
        return "unknown_title"
    if st == tt or (len(st) >= len(tt) and set(tt) <= set(st)):
        return "full"
    letters = re.sub(r"[^A-Za-z]", "", surf)
    initials = "".join(w[0] for w in re.findall(r"[A-Za-z]+", title) if w[0].isupper()).lower()
    if (
        letters.isupper()
        and 2 <= len(letters) <= 6
        and (len(st) == 1 or initials == letters.lower())
    ):
        return "acronym"
    if set(st) <= set(tt):
        person = r.get("gold_coarse") == "PER" or "born" in (r.get("gold_desc") or "")
        if person and st == tt[:1]:
            return "first_name"
        if person and st == tt[-1:]:
            return "surname"
        return "name_part"
    return "alias"


def bucket(r: dict, m: int = 0) -> str:
    if r["pred"] and r["pred"][m] == r["gold"]:
        return "correct"
    if not r["gold_in_pool"]:
        return "recall_nocand"
    if not r["gold_in_kept"]:
        return "recall_pruned"
    return "ranking"


def table(rows: list[list], head: list[str]) -> str:
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    return s + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)


def report(args) -> None:  # noqa: PLR0915
    path = Path(args.path)
    recs = [r for r in load(path, args.corpus) if r["in_kb"]]
    n = len(recs)
    nmod = len(recs[0]["pred"]) if recs else 0
    print(f"## {args.corpus}: {n} in-KB mentions, {nmod} models\n")
    rows = []
    for m in range(nmod):
        c = collections.Counter(bucket(r, m) for r in recs)
        rows.append([m, c["correct"], c["recall_nocand"], c["recall_pruned"], c["ranking"]])
    print(table(rows, ["model", "correct", "recall: no candidate", "recall: pruned", "ranking"]))

    ks = [1, 5, 10, 50]
    rk = [r["gold_rank_all"] for r in recs]
    rows = [
        [
            f"@{k}",
            sum(1 for x in rk if x and x <= k),
            f"{sum(1 for x in rk if x and x <= k) / n:.3f}",
        ]
        for k in ks
    ]
    rows.append(["@all", sum(1 for x in rk if x), f"{sum(1 for x in rk if x) / n:.3f}"])
    print("recall@k (post-prune ranker order, then pruned candidates by stage-1 score)\n")
    print(table(rows, ["k", "mentions", "recall"]))

    print("by mention kind (model 0)\n")
    kinds = collections.defaultdict(collections.Counter)
    for r in recs:
        kinds[kind(r)][bucket(r)] += 1
    rows = [
        [k, sum(c.values()), c["correct"], c["recall_nocand"], c["recall_pruned"], c["ranking"]]
        for k, c in sorted(kinds.items(), key=lambda x: -sum(x[1].values()))
    ]
    print(table(rows, ["kind", "n", "correct", "no cand", "pruned", "ranking"]))

    print("gold candidate source (gold in pool; a mention can have several)\n")
    src = collections.defaultdict(collections.Counter)
    for r in recs:
        if r["gold_in_pool"]:
            key = "+".join(r["gold_src"]) or "none"
            src[key][bucket(r)] += 1
    rows = [
        [k, sum(c.values()), c["correct"], c["recall_pruned"], c["ranking"]]
        for k, c in sorted(src.items(), key=lambda x: -sum(x[1].values()))
    ]
    print(table(rows, ["sources of gold", "n", "correct", "pruned", "ranking"]))

    rank = collections.Counter(r["gold_rank"][0] for r in recs if bucket(r) == "ranking")
    print("final rank of the gold in ranking misses:", dict(sorted(rank.items())), "\n")
    s1 = collections.Counter(
        min(r["gold_s1_rank"], 99) // 10 * 10 for r in recs if bucket(r) == "recall_pruned"
    )
    print("stage-1 rank of pruned golds (bins of 10):", dict(sorted(s1.items())), "\n")
    pruned = [r for r in recs if bucket(r) == "recall_pruned"]
    print(
        "pruned golds by source:",
        collections.Counter("+".join(r["gold_src"]) for r in pruned),
        "\n",
    )
    pr = collections.Counter(
        "none"
        if r["gold_prior_rank"] is None
        else ("<=30" if r["gold_prior_rank"] <= 30 else ">30")
        for r in pruned
    )
    print("pruned golds by prior rank:", dict(pr), "\n")

    nc = [r for r in recs if bucket(r) == "recall_nocand"]
    print(f"### no-candidate probes ({len(nc)})\n")
    probes = collections.Counter()
    for r in nc:
        probes["exact label match (any rank)"] += r["p_exact_has_gold"]
        probes["exact match cut by search_limit=100"] += bool(
            r["p_exact_deg_rank"] and r["p_exact_deg_rank"] > 100
        )
        probes["label tokens contained (partial/dense pool)"] += r["p_tokens_deg_rank"] is not None
        for k in (10, 50, 100, 1000):
            probes[f"partial-names rank by in-degree <= {k}"] += bool(
                r["p_tokens_deg_rank"] and r["p_tokens_deg_rank"] <= k
            )
        probes["dense pool (top 5000 by deg) holds gold"] += bool(
            r["p_tokens_deg_rank"] and r["p_tokens_deg_rank"] <= 5000
        )
        probes["dense gated off (top prior >= 0.9)"] += r["top_prior"] >= 0.9
        probes["in anchor prior, rank > 30"] += bool(r["p_prior_rank"] and r["p_prior_rank"] > 30)
        probes["not in anchor prior at all"] += r["p_prior_rank"] is None
        probes["acronym-shaped surface"] += kind(r) == "acronym"
    print(table([[k, v] for k, v in probes.items()], ["probe", "mentions"]))

    rm = [r for r in recs if bucket(r) == "ranking"]
    print(f"### ranking-miss signals ({len(rm)})\n")
    sig = collections.Counter()
    for r in rm:
        fg, fp = r["f_gold"], r["f_pred"]
        gap = r["top"][0][1] - r["gold_score"][0]
        for t in (0.25, 0.5, 1.0):
            sig[f"score gap < {t}"] += gap < t
            sig[f"score gap < {t} and gold PageRank > pred"] += (
                gap < t and fg["log_pagerank"] > fp["log_pagerank"]
            )
        sig["gold PageRank > pred"] += fg["log_pagerank"] > fp["log_pagerank"]
        sig["gold prior > pred"] += fg["prior"] > fp["prior"]
        sig["gold in-degree > pred"] += fg["log_indegree"] > fp["log_indegree"]
        for c in ("kge_coh", "gnn_coh", "ppr", "dense_sim", "type_match"):
            sig[f"gold {c} > pred"] += fg[c] > fp[c]
        sig["gold beats pred on kge_coh, gnn_coh and ppr"] += all(
            fg[c] > fp[c] for c in ("kge_coh", "gnn_coh", "ppr")
        )
        sig["lexical overlap gold > pred (description vs doc)"] += r["lex_gold"] > r["lex_pred"]
        sig["lexical overlap gold > pred, gap < 1"] += r["lex_gold"] > r["lex_pred"] and gap < 1
    print(table([[k, v] for k, v in sig.items()], ["signal (gold vs predicted)", "mentions"]))

    ok = [r for r in recs if bucket(r) == "correct" and r["f_second"]]
    brk = collections.Counter()
    for r in ok:
        gap = r["top"][0][1] - r["top"][1][1]
        f1, f2 = r["f_pred"], r["f_second"]
        for t in (0.25, 0.5, 1.0):
            brk[f"correct with top-2 gap < {t}"] += gap < t
            brk[f"gap < {t} and runner-up PageRank > gold"] += (
                gap < t and f2["log_pagerank"] > f1["log_pagerank"]
            )
        brk["runner-up beats gold on kge_coh, gnn_coh and ppr"] += all(
            f2[c] > f1[c] for c in ("kge_coh", "gnn_coh", "ppr")
        )
        brk["lexical overlap runner-up > gold, gap < 1"] += (
            r["lex_second"] > r["lex_gold"] and gap < 1
        )
    print("break risk (correct mentions a tie-break could flip)\n")
    print(table([[k, v] for k, v in brk.items()], ["", "mentions"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--models", required=True, help="comma-separated model cards; the first drives")
    c.add_argument("--corpora", default="kore50,testb")
    c.add_argument("--kb", default="data/kb/wd5m.duckdb")
    c.add_argument("--out", default=".tmp/error_split")
    r = sub.add_parser("report")
    r.add_argument("path")
    r.add_argument("--corpus", default="kore50")
    w = sub.add_parser("whatif")
    w.add_argument("--model", required=True)
    w.add_argument("--variants", required=True, help='JSON Settings overrides separated by ";"')
    w.add_argument("--corpora", default="kore50,testb")
    w.add_argument("--kb", default="data/kb/wd5m.duckdb")
    w.add_argument("--out", default=".tmp/error_split/whatif.json")
    args = ap.parse_args()
    {"collect": collect, "report": report, "whatif": whatif}[args.cmd](args)


if __name__ == "__main__":
    main()
