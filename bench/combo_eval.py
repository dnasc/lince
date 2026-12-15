"""Evaluate trained rankers (settings read from each model card) with ONE KB load.

    uv run python bench/combo_eval.py acc --models A:data/kb/ranker_combo_A_s0.cbm,... --json out.json
    uv run python bench/combo_eval.py lat --models team_yeti:data/kb/ranker_team_yeti.cbm,...

Full-pipeline evaluation of models already trained. To train and compare variants (ablations, seeds) use
``lince experiment experiments/<name>.yaml`` (docs/experiments.md); corpus loading is shared with it.

``acc``: in-KB accuracy and GERBIL D2KB micro-F1 per corpus (as bench/evaluate.py; ``--corpora``
picks them, e.g. ``msnbc=data/corpus/ood/msnbc.jsonl``); several models sharing one name prefix before
``@`` (``A@0``, ``A@1``) share the Disambiguator of the first. ``lat``: per-document p50 of
``Disambiguator.run`` on AIDA testb, warm, min over repeats.
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.evaluate import gerbil_d2kb, reference_gold  # noqa: E402
from bench.kb_lock import lock_path  # noqa: E402

from lince.features.cache import load_docs  # noqa: E402
from lince.kb.adapters import WIKIDATA  # noqa: E402
from lince.kb.store import KnowledgeBase  # noqa: E402
from lince.ranking.disambiguate import Disambiguator, Settings, model_card_path  # noqa: E402

CORPORA = {
    "testa": "aida:testa",
    "testb": "aida:testb",
    "kore50": "data/corpus/kore50.ttl",
    "reuters128": "data/corpus/reuters128.ttl",
}


def settings_of(model: str) -> Settings:
    d = json.loads(Path(model_card_path(model)).read_text())["settings"]
    d = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}
    return Settings(**{**d, "algorithm": "ranker", "model_path": model})


def load(corpus: str, kb: KnowledgeBase):
    """(docs, gold_map, in-KB golds); golds are already mapped to Wikidata by ``features.cache.load_docs``."""
    docs = load_docs(corpus.split(":", 1)[1] if corpus.startswith("aida:") else corpus)
    in_kb = set(kb.ids({m.gold for d in docs for m in d.mentions if m.gold}))
    return docs, {}, in_kb


def attach(dis: Disambiguator, model: str) -> None:
    """Swap the CatBoost model of an existing Disambiguator (same features)."""
    from catboost import CatBoost

    card = json.loads(Path(model_card_path(model)).read_text())
    assert tuple(card["features"]) == dis.feature_names(), model
    cb = CatBoost()
    cb.load_model(model)
    dis._cb = cb
    dis.s = dataclasses.replace(dis.s, model_path=model)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["acc", "lat"])
    ap.add_argument("--models", required=True, help="name:path,... (name may be cfg@seed)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--kb", default="data/kb/wd5m.duckdb")
    ap.add_argument("--corpora", default=None, help="name=spec,... (default: the four above)")
    ap.add_argument(
        "--lock", type=Path, default=lock_path(), help="held for the whole run (KB lock)"
    )
    return ap


def main() -> None:
    args = build_parser().parse_args()
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)


def corpora(spec: str | None) -> dict[str, str]:
    if not spec:
        return CORPORA
    return dict(item.split("=", 1) for item in spec.split(","))


def run(args) -> None:
    kb = KnowledgeBase(args.kb, WIKIDATA, read_only=True)
    _ = kb.graph
    kb.load_index()
    corp = {k: load(v, kb) for k, v in corpora(args.corpora).items()}
    out: dict = {}
    diss: dict[str, Disambiguator] = {}
    for item in args.models.split(","):
        name, path = item.split(":", 1)
        cfg = name.split("@")[0]
        if cfg not in diss:
            diss.clear()  # one config at a time
            diss[cfg] = Disambiguator(kb, settings_of(path))
        dis = diss[cfg]
        attach(dis, path)
        if args.mode == "acc":
            res = {}
            for key, (docs, gold_map, in_kb) in corp.items():
                dis.run(docs[0])
                n = ok = 0
                pairs = []
                for d in docs:
                    for r in dis.run(d)[0]:
                        g = gold_map.get(r.mention.gold, r.mention.gold)
                        pairs.append((reference_gold(g, True, in_kb), r.uri))
                        if g in in_kb:
                            n += 1
                            ok += r.uri == g
                res[key] = {
                    "n": n,
                    "correct": ok,
                    "acc": round(ok / n, 4) if n else None,
                    "gerbil_d2kb": gerbil_d2kb(pairs),
                }
            out[name] = res
            shown = {
                k: (v["acc"], v["gerbil_d2kb"]["micro"]["f1"])
                for k, v in res.items()
                if k != "testb"
            }
            print(name, shown, flush=True)  # testb stays in the json only
        else:
            docs = corp["testb"][0]
            for d in docs[:5]:
                dis.run(d)
            best = [1e9] * len(docs)
            for _ in range(args.reps):
                for i, d in enumerate(docs):
                    t = time.perf_counter()
                    dis.run(d)
                    best[i] = min(best[i], (time.perf_counter() - t) * 1e3)
            out[name] = {
                "p50_ms": round(statistics.median(best), 1),
                "mean_ms": round(statistics.mean(best), 1),
                "p90_ms": round(sorted(best)[int(0.9 * len(best))], 1),
                "docs": len(docs),
                "reps": args.reps,
            }
            print(name, out[name], flush=True)
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
