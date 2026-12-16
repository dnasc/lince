"""Split linking errors into recall misses (gold never reaches the ranker) and ranking misses.

    uv run python bench/error_split.py collect --corpora kore50,testb,testa,reuters128 \
        --models data/kb/ranker_combo_D_s0.cbm,data/kb/ranker_combo_D_s1.cbm,data/kb/ranker_combo_D_s2.cbm \
        --eval bench/results/combo/eval.json --eval-keys D@0,D@1,D@2
    uv run python bench/error_split.py report .tmp/error_split --corpora kore50,testb,testa,reuters128
    uv run python bench/error_split.py whatif --model data/kb/ranker_combo_D_s0.cbm \
        --variants '{};{"prune_k": 30}' --corpora kore50,testb

``collect`` loads the KB once and walks the stages of ``Disambiguator.run`` (candidates, stage-1
prune, ranker) for every mention, writing one JSON line per mention: candidate sources of the
gold, its rank in the prior, the stage-1 pool and the final list, and every scored candidate with
its scores under each model and the columns the rule simulation uses. For golds missing from the
pool it also probes whether a longer search list, partial names or the dense pool could have found
them. It fails unless every model's argmax equals ``Disambiguator.run`` (and, with ``--eval``,
unless the correct counts equal that file). ``report`` needs no KB and prints every table of
docs/reviews/2026-12-09-kore50-errors/report.md. ``whatif`` scores candidate-setting variants with
the unchanged models. ``collect`` and ``whatif`` hold the KB (about 5 GB): run one at a time.
Paths are relative to the repository root (``LINCE_DATA_ROOT`` when set), whatever the working
directory. ``report`` also prints the error categories (``category``) and the top-score decile and
gate tables of docs/reviews/2026-12-16-config-d-errors/report.md.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import gzip
import json
import os
import random
import re
import statistics
import sys
import urllib.parse
from pathlib import Path

import numpy as np

from lince.features.cache import load_docs
from lince.kb.adapters import WIKIDATA
from lince.kb.store import LABEL, KnowledgeBase
from lince.ranking.disambiguate import Disambiguator, Settings, model_card_path
from lince.ranking.modelcard import check_model_card, load_catboost
from lince.ranking.prune import keep_best, load_prune_model, needs_pruning

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.kb_lock import hold, lock_path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WD = "http://www.wikidata.org/entity/"
STOP = frozenset(
    re.findall(
        r"\w+",
        """a an and are as at be been but by for from had has have he her his i in into is it its
        of on or she that the their they this to was were which who with after before over said
        also than there then them we you our not no all one two new more most other some such""",
    )
)
COH = ("coherence", "kge_coh", "gnn_coh", "ppr")
CAND_COLS = ("prior", "log_pagerank", *COH)
GAPS = (0.25, 0.5, 1.0)
WEIGHTS = (0.25, 0.5, 1.0, 2.0)


def settings_of(model: str) -> Settings:
    d = json.loads(Path(model_card_path(model)).read_text())["settings"]
    d = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}
    return Settings(**{**d, "algorithm": "ranker", "model_path": model})


def qid(uri: str | None) -> str | None:
    return uri[len(WD) :] if uri and uri.startswith(WD) else uri


def short_doc(doc: str) -> str:
    """KORE50/Reuters NIF ids end in ``.../CEL01#char=0,``: keep ``CEL01``."""
    return doc.rsplit("/", 1)[-1].split("#", 1)[0]


def titles(root: str = "data/corpus") -> dict[str, str]:
    """Q id -> human title: AIDA's Wikipedia titles, then the DBpedia names behind the NIF golds."""
    import pyarrow.parquet as pq

    out: dict[str, str] = {}
    gm = Path(root) / "gold_wikidata.tsv"
    if gm.exists():
        for line in gm.read_text(encoding="utf-8").splitlines():
            g, _, q = line.partition("\t")
            if q:
                out[q] = urllib.parse.unquote(g.rsplit("/", 1)[1])
    for f in sorted((Path(root) / "aida").glob("*.parquet")):
        for r in pq.read_table(f, columns=["entities"]).to_pylist():
            for e in r["entities"] or []:
                if e.get("qid") is not None and e.get("title"):
                    out.setdefault(f"Q{e['qid']}", e["title"])
    return {q: t.replace("_", " ") for q, t in out.items()}


def descriptions(qids: set[str], path: str = "data/kb/descriptions.parquet") -> dict[str, str]:
    """Streams the parquet in batches: a filtered full read peaks at a few GB next to the KB."""
    import pyarrow.parquet as pq

    out: dict[str, str] = {}
    for b in pq.ParquetFile(path).iter_batches(batch_size=200_000, columns=["qid", "text"]):
        for q, t in zip(b.column(0).to_pylist(), b.column(1).to_pylist(), strict=True):
            if q in qids:
                out[q] = t or ""
    return out


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOP}


def score_adjacent(doc, mi: int, gap: int = 12) -> bool:
    """A neighbouring mention with only a short run holding a digit between them, as in a results
    row ("Leeds 2 Chelsea 1"). AIDA texts carry no line breaks, so this stands in for "same line"."""
    ms = sorted(doc.mentions, key=lambda m: m.start)
    k = next(i for i, m in enumerate(ms) if m is doc.mentions[mi])
    for a, b in ((k - 1, k), (k, k + 1)):
        if a >= 0 and b < len(ms):
            between = doc.text[ms[a].end : ms[b].start]
            if len(between) <= gap and re.search(r"\d", between):
                return True
    return False


def _private_labels(dis: Disambiguator, doc) -> dict[int, str]:
    """The expanded, preprocessed label per mention the candidate search used. No public API
    exposes it; this is the one place the script reaches into the generator."""
    from lince.index.candidates import Candidates

    order = sorted(
        range(len(doc.mentions)), key=lambda i: len(doc.mentions[i].surface), reverse=True
    )
    gen = Candidates(dis.kb, dis.s, dis._tl, dis._memo, dis._pool_cache)
    return gen._labels(doc, order)


def _attach(dis: Disambiguator, ranker=None, prune=None) -> None:
    """Install already-checked models (no public setter; ``bench/combo_eval.py`` does the same)."""
    if ranker is not None:
        dis._cb = ranker
    if prune is not None:
        dis._cb1 = prune


class Collector:
    def __init__(self, kb: KnowledgeBase, models: list[str]):
        self.kb = kb
        s = settings_of(models[0])
        assert not s.coref, "coref candidates are not mirrored"
        assert not s.second_pass, "the second stage is not mirrored"
        assert s.graph_mode == "fast", "only graph_mode=fast is mirrored"
        for m in models[1:]:
            other = dataclasses.replace(settings_of(m), model_path=s.model_path)
            assert other == s, f"{m}: settings differ from {models[0]}"
        self.s = s
        self.dis = Disambiguator(kb, s)
        self.names = self.dis.feature_names()
        self.col = {c: self.names.index(c) for c in CAND_COLS}
        self.rankers = []
        for m in models:
            check_model_card(m, self.names, dataclasses.replace(s, model_path=m))
            self.rankers.append(load_catboost(m))
        self.prune = load_prune_model(s, self.dis.CHEAP_FEATURES) if s.prune_model_path else None
        self.src = {
            k: self.dis.CHEAP_FEATURES.index(f"src_{k}")
            for k in ("exact", "fuzzy", "prior", "partial", "dense")
        }
        self.deg = kb.in_degree()
        self.coarse = kb.coarse_types()
        self.mismatch = [0] * len(models)

    def doc(self, doc, corpus: str) -> list[dict]:
        dis, kb, s = self.dis, self.kb, self.s
        gold_ids = kb.ids({m.gold for m in doc.mentions if m.gold})
        per_mention, seeds, priors = dis.candidates_only(doc)
        labels = _private_labels(dis, doc)
        cpairs, cx = dis.cheap_features(doc, per_mention, priors)
        crow = {p: k for k, p in enumerate(cpairs)}
        s1: dict[tuple[int, int], float] = {}
        kept = per_mention
        if self.prune is not None and needs_pruning(s, per_mention):
            sc = self.prune.predict(cx, prediction_type="RawFormulaVal")
            s1 = {p: float(v) for p, v in zip(cpairs, sc, strict=True)}
            kept, _ = keep_best(s, per_mention, seeds, cpairs, sc, None)
        pairs, x = dis.features(doc)
        assert sorted(pairs) == sorted((mi, e) for mi, c in enumerate(kept) for e in c)
        preds = (
            [r.predict(x, prediction_type="RawFormulaVal") for r in self.rankers] if pairs else []
        )
        row = {p: k for k, p in enumerate(pairs)}
        ids = {e for c in per_mention for e in c} | set(gold_ids.values())
        uris = kb.uris(ids)
        tops: list[list[str | None]] = []
        for k, ranker in enumerate(self.rankers):
            _attach(dis, ranker=ranker)
            check, _ = dis.run(doc)
            mine = []
            for mi in range(len(doc.mentions)):
                ranked = sorted(kept[mi], key=lambda e, mi=mi: -preds[k][row[(mi, e)]])
                top = uris[ranked[0]] if ranked else None
                mine.append(qid(top))
                self.mismatch[k] += top != check[mi].uri
            tops.append(mine)
        _attach(dis, ranker=self.rankers[0])
        out = []
        for mi, m in enumerate(doc.mentions):
            g = gold_ids.get(m.gold, -1) if m.gold else -1
            pool = per_mention[mi]
            pri = sorted(((p, e) for (j, e), p in priors.items() if j == mi), reverse=True)
            prank = {e: r + 1 for r, (_, e) in enumerate(pri)}
            by_s1 = sorted(pool, key=lambda e, mi=mi: -s1.get((mi, e), 0.0))
            cands = [
                [
                    qid(uris[e]),
                    [round(float(p[row[(mi, e)]]), 4) for p in preds],
                    *(round(float(x[row[(mi, e)], c]), 5) for c in self.col.values()),
                ]
                for e in kept[mi]
            ]
            srcs = (
                sorted(k for k, c in self.src.items() if cx[crow[(mi, g)], c] > 0)
                if (mi, g) in crow
                else []
            )
            rec = {
                "corpus": corpus,
                "doc": doc.id,
                "mi": mi,
                "surface": m.surface,
                "label": labels[mi],
                "tag": m.tag,
                "gold": qid(m.gold),
                "in_kb": g >= 0,
                "gold_coarse": kb.COARSE[int(self.coarse[g])] if g >= 0 else None,
                "pool_n": len(pool),
                "kept_n": len(kept[mi]),
                "top_prior": pri[0][0] if pri else 0.0,
                "gold_in_pool": g in pool,
                "gold_in_kept": g in kept[mi],
                "gold_src": srcs,
                "gold_prior": priors.get((mi, g), 0.0),
                "gold_prior_rank": prank.get(g),
                "gold_s1_rank": by_s1.index(g) + 1 if s1 and g in pool else None,
                "pruned_by_s1": [qid(uris[e]) for e in by_s1 if e not in set(kept[mi])],
                "pred": [t[mi] for t in tops],
                "cands": cands,
                "start": m.start,
                "score_adj": score_adjacent(doc, mi),
                "cand_coarse": {qid(uris[e]): kb.COARSE[int(self.coarse[e])] for e in kept[mi]},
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
        tok_rank = int((deg[tok] > deg[g]).sum()) + 1 if g in set(tok.tolist()) else None
        pri = kb.prior([label, surface], k=100_000)
        pfacts = kb.entity_facts(e for lst in pri for e, _ in lst)
        ranks = [
            next((r + 1 for r, (e, _) in enumerate(lst) if pfacts[e][0] == g), None) for lst in pri
        ]
        ranks = [r for r in ranks if r is not None]
        return {
            "p_exact_has_gold": g in exact_t,
            "p_exact_deg_rank": int(sum(deg[e] > deg[g] for e in exact_t)) + 1
            if g in exact_t
            else None,
            "p_tokens_n": len(tok),
            "p_tokens_deg_rank": tok_rank,
            "p_prior_rank": min(ranks) if ranks else None,
        }


def collect(args) -> None:
    kb = KnowledgeBase(args.kb, WIKIDATA, read_only=True)
    _ = kb.graph
    kb.load_index()
    models = args.models.split(",")
    col = Collector(kb, models)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s = col.s
    meta = {
        "models": models,
        "settings": {
            k: getattr(s, k)
            for k in (
                "prior_k",
                "prune_k",
                "search_limit",
                "dense_k",
                "dense_gate",
                "dense_pool",
                "partial_names_k",
            )
        },
        "cand_cols": ["qid", "scores", *CAND_COLS, "lex"],
        "correct": {},
    }
    texts: dict[str, dict[str, str]] = {}
    recs: dict[str, list[dict]] = {}
    for name in args.corpora.split(","):
        docs = load_docs(name)
        recs[name] = [r for d in docs for r in col.doc(d, name)]
        texts[name] = {d.id: d.text for d in docs}
        meta["correct"][name] = [
            sum(r["in_kb"] and r["pred"][k] == r["gold"] for r in recs[name])
            for k in range(len(models))
        ]
        n = sum(r["in_kb"] for r in recs[name])
        print(f"{name}: in-KB {n}, correct {meta['correct'][name]}", flush=True)
    assert not any(col.mismatch), f"argmax differs from Disambiguator.run: {col.mismatch}"
    print("run() mismatches per model:", col.mismatch, flush=True)
    if args.eval:
        ev = json.loads(Path(args.eval).read_text())
        for k, key in enumerate(args.eval_keys.split(",")):
            for name, c in meta["correct"].items():
                if name in ev[key]:
                    assert ev[key][name]["correct"] == c[k], (key, name, ev[key][name], c[k])
        print(f"correct counts equal {args.eval} for {args.eval_keys}", flush=True)
    want = {
        q
        for rs in recs.values()
        for r in rs
        for q in [r["gold"], *(c[0] for c in r["cands"])]
        if q and q.startswith("Q")
    }
    desc = descriptions(want)
    tmap = titles()
    for name, rs in recs.items():
        for r in rs:
            ctx = words(texts[name][r["doc"]]) - words(r["surface"])
            for c in r["cands"]:
                c.append(len(ctx & words(desc.get(c[0], ""))))
            r["gold_title"] = tmap.get(r["gold"] or "")
            r["gold_desc"] = desc.get(r["gold"] or "", "")[:160]
            r["pred_title"] = tmap.get(r["pred"][0] or "")
            r["pred_desc"] = desc.get(r["pred"][0] or "", "")[:160]
            r["cand_desc"] = {c[0]: desc.get(c[0], "")[:160] for c in r["cands"]}
        with gzip.open(out / f"{name}.jsonl.gz", "wt", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


def whatif(args) -> None:
    """Candidate-setting variants scored with the unchanged stage-1 and ranker models (no
    retraining): pool recall, post-prune recall and accuracy per corpus. Candidates are generated
    twice per document (``candidates_only`` for the pool, ``run`` for the rest); the label
    searches are memoised, so the second pass is cheap."""
    kb = KnowledgeBase(args.kb, WIKIDATA, read_only=True)
    _ = kb.graph
    kb.load_index()
    base = settings_of(args.model)
    assert not base.coref and not base.second_pass
    ranker = load_catboost(args.model)
    prune = load_catboost(base.prune_model_path) if base.prune_model_path else None
    corp = {c: load_docs(c) for c in args.corpora.split(",")}
    out = {}
    for spec in args.variants.split(";"):
        ov = json.loads(spec) if spec.strip() else {}
        s = dataclasses.replace(base, **ov)
        dis = Disambiguator(kb, s)
        check_model_card(args.model, dis.feature_names(), s, ignore=tuple(ov))
        _attach(dis, ranker=ranker, prune=prune)
        name = json.dumps(ov, sort_keys=True)
        out[name] = {}
        for c, docs in corp.items():
            n = pool = kept = ok = size = 0
            for d in docs:
                gold_ids = kb.ids({m.gold for m in d.mentions if m.gold})
                per_mention, _, _ = dis.candidates_only(d)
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
    """Mention kind from surface vs gold title (heuristic; hand-checked on KORE50 only). The
    all-capitals test also catches headline place names on AIDA ("VANCOUVER")."""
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
    if r["pred"][m] == r["gold"]:
        return "correct"
    if not r["gold_in_pool"]:
        return "recall_nocand"
    if not r["gold_in_kept"]:
        return "recall_pruned"
    return "ranking"


def ranked(r: dict, m: int = 0) -> list[list]:
    """Candidates in the ranker's order for model ``m`` (stable: the kept order breaks ties)."""
    return sorted(r["cands"], key=lambda c: -c[1][m])


def field(c: list, name: str):
    return c[2 + CAND_COLS.index(name)] if name in CAND_COLS else c[-1]


def coh_score(cands: list[list]) -> list[float]:
    """Mean over the coherence columns of the candidate's min-max position within the mention."""
    out = np.zeros(len(cands))
    for name in COH:
        v = np.array([field(c, name) for c in cands], dtype=float)
        span = v.max() - v.min()
        if span > 0:
            out += (v - v.min()) / span
    return (out / len(COH)).tolist()


def rule_pick(r: dict, m: int, rule: str, p: float) -> str | None:
    """The candidate a rule picks. ``pagerank``/``lexical``: among candidates within ``p`` of the
    top score, the highest signal (ties: ranker order). ``coherence``: argmax of score + p x the
    normalised coherence."""
    cs = ranked(r, m)
    if not cs:
        return None
    if rule == "coherence":
        cs_coh = coh_score(cs)
        best = max(range(len(cs)), key=lambda k: (cs[k][1][m] + p * cs_coh[k], -k))
        return cs[best][0]
    top = cs[0][1][m]
    near = [c for c in cs if c[1][m] >= top - p]
    sig = "log_pagerank" if rule == "pagerank" else "lex"
    return max(near, key=lambda c: (field(c, sig), -near.index(c)))[0]


def simulate(recs: list[dict], rule: str, p: float, m: int) -> tuple[int, int]:
    fix = brk = 0
    for r in recs:
        new = rule_pick(r, m, rule, p)
        was = r["pred"][m] == r["gold"]
        now = new == r["gold"]
        fix += now and not was
        brk += was and not now
    return fix, brk


TEAM = re.compile(r"\b(team|club|squad|f\.c\.)\b", re.IGNORECASE)
CATEGORIES = (
    "no_candidate",
    "pruned",
    "coref",
    "team_vs_team",
    "metonymy",
    "type_mismatch",
    "popular",
    "other",
)
# Config D's top scores sit around 0.5 to 8 (testa), unlike the 2026-12-09 model's -6 to 7, so the
# top-score gate is cut at shares of the mentions; margins are differences and keep absolute cuts.
SHARES = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4)
MARGINS = (0.25, 0.5, 1.0, 2.0, 3.0)


def is_team(desc: str | None, coarse: str | None) -> bool:
    """A sports team or club by its description; people ("football player") are excluded by type."""
    return coarse != "PER" and bool(TEAM.search(desc or ""))


def coref_fix(r: dict, doc_recs: list[dict], m: int) -> bool:
    """An earlier mention whose tokens strictly contain this one's was linked to this gold."""
    toks = set(norm(r["surface"]))
    return any(
        o["start"] < r["start"] and toks < set(norm(o["surface"])) and o["pred"][m] == r["gold"]
        for o in doc_recs
    )


def category(r: dict, m: int, doc_recs: list[dict]) -> str | None:
    """The error category under model ``m`` (None when right). First match wins, in the order of
    ``CATEGORIES``; the rules follow docs/reviews/2026-12-09-aida-testb-errors, except metonymy,
    which needs a team on one side and a place on the other, not any LOC vs ORG pair."""
    b = bucket(r, m)
    if b == "correct":
        return None
    if b == "recall_nocand":
        return "no_candidate"
    if b == "recall_pruned":
        return "pruned"
    if coref_fix(r, doc_recs, m):
        return "coref"
    pred = r["pred"][m]
    gc, pc = r["gold_coarse"], r["cand_coarse"].get(pred)
    gt, pt = is_team(r["gold_desc"], gc), is_team(r["cand_desc"].get(pred), pc)
    if gt and pt:
        return "team_vs_team"
    if gt != pt and (pc if gt else gc) == "LOC":
        return "metonymy"
    if gc and pc and "NONE" not in (gc, pc) and gc != pc:
        return "type_mismatch"
    cs = {c[0]: c for c in r["cands"]}
    g, p = cs[r["gold"]], cs[pred]
    if field(p, "prior") >= 2 * max(field(g, "prior"), 1e-9) or (
        field(p, "log_pagerank") >= field(g, "log_pagerank") + 1
    ):
        return "popular"
    return "other"


def top_score(r: dict, m: int) -> float:
    """-inf with no scored candidate; the tables leave such mentions out."""
    return max((float(c[1][m]) for c in r["cands"]), default=float("-inf"))


def margin(r: dict, m: int) -> float:
    """Top minus second score: infinite for a single candidate, -inf with none."""
    s = sorted((float(c[1][m]) for c in r["cands"]), reverse=True)
    return float("-inf") if not s else (s[0] - s[1] if len(s) > 1 else float("inf"))


def by_doc(recs: list[dict]) -> dict[str, list[dict]]:
    out = collections.defaultdict(list)
    for r in recs:
        out[r["doc"]].append(r)
    return out


def category_table(recs: list[dict]) -> str:
    """Errors per category and model, the points fixing them would buy, and for model 0 how many
    have a top-two margin below 1 (a gate of #7) and a results-row pattern (#214)."""
    n, nmod = len(recs), len(recs[0]["pred"])
    docs = by_doc(recs)
    cats = [[category(r, m, docs[r["doc"]]) for r in recs] for m in range(nmod)]
    errs = [sum(c is not None for c in cm) for cm in cats]
    rows = []
    for name in (*CATEGORIES, "total"):
        k = [sum(c is not None and (name == "total" or c == name) for c in cm) for cm in cats]
        mine = [r for r, c in zip(recs, cats[0], strict=True) if c and name in ("total", c)]
        low = sum(margin(r, 0) < 1 for r in mine if r["cands"])
        rows.append(
            [
                name,
                *k,
                f"{statistics.mean(100 * a / max(e, 1) for a, e in zip(k, errs, strict=True)):.1f}%",
                f"+{statistics.mean(100 * a / n for a in k):.2f}",
                low,
                sum(r.get("score_adj", False) for r in mine),
            ]
        )
    head = [
        "category",
        *(f"errors m{m}" for m in range(nmod)),
        "% of errors (mean)",
        "max gain pt (mean)",
        "margin < 1 (m0)",
        "results row (m0)",
    ]
    return table(rows, head)


def decile_table(recs: list[dict], m: int = 0) -> str:
    """Accuracy by decile of the top score; "rerankable" errors have the gold among the scored
    candidates, the only ones a second stage over the same list can fix."""
    scored = sorted((r for r in recs if r["cands"]), key=lambda r: top_score(r, m))
    rows = []
    for k, part in enumerate(np.array_split(np.arange(len(scored)), 10), 1):
        rs = [scored[i] for i in part]
        if not rs:
            continue
        ok = sum(r["pred"][m] == r["gold"] for r in rs)
        rows.append(
            [
                k,
                f"[{top_score(rs[0], m):.2f}, {top_score(rs[-1], m):.2f}]",
                len(rs),
                f"{ok / len(rs):.3f}",
                len(rs) - ok,
                sum(bucket(r, m) == "ranking" for r in rs),
            ]
        )
    return table(rows, ["decile", "top score", "n", "accuracy", "errors", "rerankable"])


def share_cuts(recs: list[dict], m: int, shares=SHARES) -> list[tuple[str, float]]:
    """Top-score thresholds that put each share of the scored mentions below them."""
    s = sorted(top_score(r, m) for r in recs if r["cands"])
    return [(f"{q:.0%} (t {s[int(q * len(s))]:.2f})", s[int(q * len(s))]) for q in shares]


def gate_table(recs: list[dict], m: int, conf, cuts: list[tuple[str, float]]) -> str:
    """What a gate sending mentions with ``conf`` below each cut to a second stage would see."""
    n = len(recs)
    errs = sum(r["pred"][m] != r["gold"] for r in recs)
    rows = []
    for label, t in cuts:
        below = [r for r in recs if r["cands"] and conf(r, m) < t]
        rest = [r for r in recs if not (r["cands"] and conf(r, m) < t)]
        bad = sum(r["pred"][m] != r["gold"] for r in below)
        fix = sum(bucket(r, m) == "ranking" for r in below)
        rows.append(
            [
                label,
                f"{100 * len(below) / n:.1f}%",
                f"{1 - bad / len(below):.3f}" if below else "-",
                bad,
                f"{100 * bad / max(errs, 1):.1f}%",
                fix,
                f"+{100 * fix / n:.2f}",
                f"{sum(r['pred'][m] == r['gold'] for r in rest) / max(len(rest), 1):.3f}",
            ]
        )
    head = [
        "below",
        "% mentions",
        "acc of those",
        "errors",
        "% of errors",
        "rerankable",
        "max gain pt",
        "acc of the rest",
    ]
    return table(rows, head)


def confidence_report(recs: list[dict]) -> None:
    nmod = len(recs[0]["pred"])
    print(
        "mentions with no scored candidate (wrong, outside the tables):",
        sum(not r["cands"] for r in recs),
        "\n",
    )
    print("### top-score deciles (model 0)\n")
    print(decile_table(recs, 0))
    for m in range(nmod):
        print(f"### gate on top score < t, t at a share of the mentions (model {m})\n")
        print(gate_table(recs, m, top_score, share_cuts(recs, m)))
    print("### gate on margin (top - second) < t (model 0)\n")
    print(gate_table(recs, 0, margin, [(str(t), t) for t in MARGINS]))


def table(rows: list[list], head: list[str]) -> str:
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    return s + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)


def cmp3(a: float, b: float) -> str:
    return "gold" if a > b else ("pred" if b > a else "tie")


def report_corpus(name: str, recs: list[dict], meta: dict) -> None:  # noqa: PLR0915
    st = meta["settings"]
    n = len(recs)
    nmod = len(recs[0]["pred"])
    print(f"\n## {name}: {n} in-KB mentions, {nmod} models\n")
    rows = []
    for m in range(nmod):
        c = collections.Counter(bucket(r, m) for r in recs)
        acc = 100 * c["correct"] / n
        rows.append(
            [m, c["correct"], f"{acc:.2f}", c["recall_nocand"], c["recall_pruned"], c["ranking"]]
        )
    print(table(rows, ["model", "correct", "acc", "no candidate", "pruned", "ranking"]))
    accs = [float(r[2]) for r in rows]
    print(
        f"accuracy mean {statistics.mean(accs):.2f}, sd {statistics.stdev(accs):.2f} over seeds\n"
    )
    rk = [r for r in recs if bucket(r) == "ranking"]
    print(
        "ranking misses wrong under every model:",
        sum(all(p != r["gold"] for p in r["pred"]) for r in rk),
        f"of {len(rk)}",
    )
    print(
        "mentions right under every model:",
        sum(all(p == r["gold"] for p in r["pred"]) for r in recs),
        "\n",
    )
    if "cand_coarse" in recs[0]:
        print("### error categories (heuristic, first match wins, in table order)\n")
        print(category_table(recs))
        row = [r for r in recs if r.get("score_adj")]
        ok = sum(r["pred"][0] == r["gold"] for r in row)
        print(
            f"results-row mentions (model 0): {len(row)}, linked {ok / max(len(row), 1):.3f}",
            f"(all mentions {sum(r['pred'][0] == r['gold'] for r in recs) / n:.3f})\n",
        )
    confidence_report(recs)

    def gold_rank_all(r):
        order = [c[0] for c in ranked(r)] + r["pruned_by_s1"]
        return order.index(r["gold"]) + 1 if r["gold"] in order else None

    ga = [gold_rank_all(r) for r in recs]
    rows = [[f"@{k}", sum(1 for x in ga if x and x <= k)] for k in (1, 5, 10, 50)]
    rows.append(["@all", sum(1 for x in ga if x)])
    print("recall@k (ranker order, then pruned candidates in stage-1 order)\n")
    print(table([[k, v, f"{v / n:.3f}"] for k, v in rows], ["k", "mentions", "recall"]))

    kinds = collections.defaultdict(collections.Counter)
    for r in recs:
        kinds[kind(r)][bucket(r)] += 1
    rows = [
        [k, sum(c.values()), c["correct"], c["recall_nocand"], c["recall_pruned"], c["ranking"]]
        for k, c in sorted(kinds.items(), key=lambda x: -sum(x[1].values()))
    ]
    print("by mention kind (model 0)\n")
    print(table(rows, ["kind", "n", "correct", "no cand", "pruned", "ranking"]))

    src = collections.defaultdict(collections.Counter)
    for r in recs:
        if r["gold_in_pool"]:
            src["+".join(r["gold_src"]) or "none"][bucket(r)] += 1
    rows = [
        [k, sum(c.values()), c["correct"], c["recall_pruned"], c["ranking"]]
        for k, c in sorted(src.items(), key=lambda x: -sum(x[1].values()))
    ]
    print("candidate sources of the gold (gold in the pool)\n")
    print(table(rows, ["sources", "n", "correct", "pruned", "ranking"]))
    kept = [r for r in recs if r["gold_in_kept"]]
    print(
        f"gold kept (reaches the ranker): {len(kept)}, linked {sum(bucket(r) == 'correct' for r in kept)}\n"
    )

    rank = collections.Counter([c[0] for c in ranked(r)].index(r["gold"]) + 1 for r in rk)
    print("final rank of the gold in ranking misses:", dict(sorted(rank.items())))
    gaps = [ranked(r)[0][1][0] - next(c for c in r["cands"] if c[0] == r["gold"])[1][0] for r in rk]
    print(
        "ranking misses by score gap (top - gold):",
        {f"<{g}": sum(x < g for x in gaps) for g in GAPS},
    )
    pr = [r for r in recs if bucket(r) == "recall_pruned"]
    s1 = [r["gold_s1_rank"] for r in pr]
    print("stage-1 rank of pruned golds: min", min(s1, default=None), "max", max(s1, default=None))
    print("pruned golds by source:", dict(collections.Counter("+".join(r["gold_src"]) for r in pr)))
    pk = st["prior_k"]
    print(
        f"pruned golds by prior rank (prior_k {pk}):",
        dict(
            collections.Counter(
                "none"
                if r["gold_prior_rank"] is None
                else (f"<={pk}" if r["gold_prior_rank"] <= pk else f">{pk}")
                for r in pr
            )
        ),
        "\n",
    )

    nc = [r for r in recs if bucket(r) == "recall_nocand"]
    pb = collections.Counter()
    for r in nc:
        dr = r["p_tokens_deg_rank"]
        pb["exact label match at any rank"] += r["p_exact_has_gold"]
        pb[f"exact match cut by search_limit={st['search_limit']}"] += bool(
            r["p_exact_deg_rank"] and r["p_exact_deg_rank"] > st["search_limit"]
        )
        pb[f"in anchor prior, rank > prior_k={pk}"] += bool(
            r["p_prior_rank"] and r["p_prior_rank"] > pk
        )
        pb["not in anchor prior at all"] += r["p_prior_rank"] is None
        pb["a label holds every mention token"] += dr is not None
        for k in (10, 50, 100, 1000):
            pb[f"... in-degree rank <= {k}"] += bool(dr and dr <= k)
        pb[f"in the dense pool (top {st['dense_pool']} by in-degree)"] += bool(
            dr and dr <= st["dense_pool"]
        )
        pb[f"dense gated off (top prior >= {st['dense_gate']})"] += (
            r["top_prior"] >= st["dense_gate"]
        )
        pb["surface ends in s or 's (the stem fallback's case)"] += r["surface"].endswith("s")
        pb["all-capitals surface, 2-6 letters"] += kind(r) == "acronym"
    print(f"### no-candidate probes ({len(nc)})\n")
    print(table([[k, v] for k, v in pb.items()], ["probe", "mentions"]))

    print(f"### gold vs prediction on ranking misses ({len(rk)}): which is higher\n")
    rows = []
    for c in ("prior", "log_pagerank", *COH, "lex"):
        cnt = collections.Counter()
        for r in rk:
            cs = {x[0]: x for x in r["cands"]}
            cnt[cmp3(field(cs[r["gold"]], c), field(cs[r["pred"][0]], c))] += 1
        rows.append([c, cnt["gold"], cnt["pred"], cnt["tie"]])
    print(table(rows, ["column", "gold higher", "prediction higher", "tie"]))

    bydoc = collections.defaultdict(list)
    for r in recs:
        bydoc[r["doc"]].append(r)
    ante = collections.Counter()
    for r in recs:
        if bucket(r) != "correct":
            toks = set(norm(r["surface"]))
            has = any(o is not r and toks < set(norm(o["surface"])) for o in bydoc[r["doc"]])
            ante[has] += 1
    print(
        f"misses with a longer mention containing their tokens in the same document: {ante[True]} of {sum(ante.values())}\n"
    )

    print("### rule simulation: re-rank every mention's scored candidates, count flips\n")
    rows = []
    for rule, params in (("lexical", GAPS), ("pagerank", GAPS), ("coherence", WEIGHTS)):
        for p in params:
            res = [simulate(recs, rule, p, m) for m in range(nmod)]
            deltas = [100 * (f - b) / n for f, b in res]
            rows.append(
                [
                    rule,
                    p,
                    res[0][0],
                    res[0][1],
                    f"{deltas[0]:+.2f}",
                    f"{statistics.mean(deltas):+.2f} ± {statistics.stdev(deltas):.2f}",
                ]
            )
    print(
        table(
            rows,
            [
                "rule",
                "gap / weight",
                "wrong→right (s0)",
                "right→wrong (s0)",
                "Δ pt (s0)",
                f"Δ pt mean ± sd ({nmod} seeds)",
            ],
        )
    )


def report(args) -> None:
    path = Path(args.path)
    meta = json.loads((path / "meta.json").read_text())
    data = {c: [r for r in load(path, c) if r["in_kb"]] for c in args.corpora.split(",")}
    for c, recs in data.items():
        report_corpus(c, recs, meta)
    if "testa" in data:
        print(
            "\n## selection on testa (rule fixed beforehand: best mean Δ over seeds; none if ≤ 0)\n"
        )
        nmod = len(data["testa"][0]["pred"])
        rows = []
        for rule, params in (("lexical", GAPS), ("pagerank", GAPS), ("coherence", WEIGHTS)):

            def mean_delta(c, p, rule=rule):
                recs = data[c]
                return statistics.mean(
                    100 * (f - b) / len(recs)
                    for f, b in (simulate(recs, rule, p, m) for m in range(nmod))
                )

            best = max(params, key=lambda p: mean_delta("testa", p))
            dt = mean_delta("testa", best)
            rows.append(
                [
                    rule,
                    best if dt > 0 else "none",
                    f"{dt:+.2f}",
                    *(f"{mean_delta(c, best):+.2f}" for c in data if c != "testa"),
                ]
            )
        print(
            table(
                rows, ["rule", "chosen", "testa Δ pt", *(f"{c} Δ pt" for c in data if c != "testa")]
            )
        )
    wf = path / "whatif.json"
    if wf.exists():
        w = json.loads(wf.read_text())
        base = w["{}"]
        print("\n## whatif (unchanged models): Δ accuracy in points vs D\n")
        cs = list(base)
        rows = []
        for v, res in w.items():
            rows.append(
                [
                    v,
                    *(f"{res[c]['pool']}/{res[c]['kept']}/{res[c]['correct']}" for c in cs[:1]),
                    *(
                        f"{100 * (res[c]['correct'] - base[c]['correct']) / base[c]['n']:+.2f}"
                        for c in cs
                    ),
                ]
            )
        print(table(rows, ["variant", f"{cs[0]} pool/kept/correct", *(f"{c} Δ pt" for c in cs)]))
    if "testb" in data:
        rng = random.Random(0)
        print("\n## testb sample (random.Random(0), 3 per bucket)\n")
        for b in ("recall_nocand", "recall_pruned", "ranking"):
            xs = [r for r in data["testb"] if bucket(r) == b]
            for r in rng.sample(xs, 3):
                print(
                    b,
                    "|",
                    r["surface"],
                    "|",
                    r["gold_title"],
                    "|",
                    r["pred_title"] or r["pred_desc"][:50],
                )
    if args.examples:
        ex = data[args.examples]
        print(f"\n## examples ({args.examples}, model 0)\n")
        for r in ex:
            b = bucket(r)
            if b == "correct":
                continue
            cs = {x[0]: x for x in r["cands"]}
            g, p = cs.get(r["gold"]), cs.get(r["pred"][0])
            extra = ""
            if b == "ranking" and g and p:
                gap = p[1][0] - g[1][0]
                extra = (
                    f"rank {[c[0] for c in ranked(r)].index(r['gold']) + 1} gap {gap:.2f} "
                    f"prior {field(g, 'prior'):.3f}/{field(p, 'prior'):.3f} "
                    f"logPR {field(g, 'log_pagerank'):.1f}/{field(p, 'log_pagerank'):.1f} "
                    f"lex {field(g, 'lex')}/{field(p, 'lex')}"
                )
            elif b == "recall_pruned":
                extra = f"s1 {r['gold_s1_rank']}/{r['pool_n']} src {'+'.join(r['gold_src'])} prior rank {r['gold_prior_rank']} p {r['gold_prior']:.3f}"
            else:
                extra = f"pool {r['pool_n']} deg rank {r['p_tokens_deg_rank']}/{r['p_tokens_n']} top prior {r['top_prior']:.2f}"
            print(
                b,
                "|",
                short_doc(r["doc"]),
                "|",
                r["surface"],
                "|",
                kind(r),
                "|",
                r["gold_title"],
                "|",
                (r["pred_title"] or r["pred_desc"][:50]),
                "|",
                extra,
            )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", type=Path, default=lock_path(), help="KB lock, held for the run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--models", required=True, help="comma-separated model cards; the first drives")
    c.add_argument("--corpora", default="kore50,testb")
    c.add_argument("--kb", default="data/kb/wd5m.duckdb")
    c.add_argument("--out", default=".tmp/error_split")
    c.add_argument("--eval", default=None, help="bench/combo_eval.py json to check counts against")
    c.add_argument("--eval-keys", default="", help="one key of --eval per model, in order")
    r = sub.add_parser("report")
    r.add_argument("path")
    r.add_argument("--corpora", default="kore50,testb")
    r.add_argument("--examples", default=None, help="corpus whose misses to list")
    w = sub.add_parser("whatif")
    w.add_argument("--model", required=True)
    w.add_argument("--variants", required=True, help='JSON Settings overrides separated by ";"')
    w.add_argument("--corpora", default="kore50,testb")
    w.add_argument("--kb", default="data/kb/wd5m.duckdb")
    w.add_argument("--out", default=".tmp/error_split/whatif.json")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    with hold(args.lock):
        # Relative paths (arguments, model-card settings) resolve against the checkout holding
        # data/; LINCE_DATA_ROOT points a worktree at the main checkout, as for the real-KB tests.
        os.chdir(os.environ.get("LINCE_DATA_ROOT", ROOT))
        {"collect": collect, "report": report, "whatif": whatif}[args.cmd](args)


if __name__ == "__main__":
    main()
