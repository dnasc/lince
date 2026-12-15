"""Sweep synthetic ambiguity, priors, coherence and NIL using a retuned config D."""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import json
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.error_split import bucket  # noqa: E402
from bench.kb_lock import lock_path  # noqa: E402
from bench.synth import Parameters, generate  # noqa: E402

from lince.artefacts.types import TypeIndex, encode_mentions  # noqa: E402
from lince.core.document import Document  # noqa: E402
from lince.corpus.format import read_corpus, write_jsonl  # noqa: E402
from lince.features.registry import columns_of  # noqa: E402
from lince.kb.schema import LABEL  # noqa: E402
from lince.project.builder import build_project  # noqa: E402
from lince.project.training import build_prior, collect, fit_catboost  # noqa: E402
from lince.ranking.disambiguate import Disambiguator, Settings  # noqa: E402

SEEDS = (11, 17, 23)
KORE_LIKE = {"alias_sizes": (20,), "bare_rate": 1.0, "popularity": 1.8, "rare_rate": 0.5}
CASES = {
    "base": {},
    "aliases-1": {"alias_sizes": (1,)},
    "aliases-2": {"alias_sizes": (2,)},
    "aliases-20": {"alias_sizes": (20,)},
    "bare-0": {"bare_rate": 0.0},
    "bare-100": {"bare_rate": 1.0},
    "uniform": {"popularity": 0.0, "rare_rate": 0.0},
    "skew": {"popularity": 1.8, "rare_rate": 0.0},
    "skew-rare": {"popularity": 1.8, "rare_rate": 0.5},
    "coherence-0": {"coherence": 0.0},
    "coherence-100": {"coherence": 1.0},
    "nil-0": {"nil_rate": 0.0},
    "nil-30": {"nil_rate": 0.3},
    "kore-like": KORE_LIKE,
    "kore-like-coherence-0": {**KORE_LIKE, "coherence": 0.0},
    "kore-like-coherence-100": {**KORE_LIKE, "coherence": 1.0},
}
ABLATIONS = ("graph", "gnn", "gnn_coh", "csr_coherence", "ppr", "types", "team", "dense", "kge")


def train_mentions(kb, encoder_name: str, docs: Iterable[Document]):
    import torch

    from lince.index.dense import encoder

    linked = [(d, m) for d in docs for m in d.mentions if m.gold]
    ids = kb.ids(m.gold for _, m in linked)
    assert len(ids) > 0
    x = encode_mentions(encoder(encoder_name), [(d.text, m.start, m.end) for d, m in linked])
    return torch.from_numpy(x), torch.tensor([ids[m.gold] for _, m in linked], dtype=torch.long)


def train_typer(path: Path, x, ids, encoder_name: str) -> None:
    import torch
    from torch import nn

    idx = TypeIndex.load(path)
    y = torch.from_numpy(idx.dense(ids.numpy()).astype(np.float32))
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, idx.k))
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    for _ in range(36):
        opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(model(x), y).backward()
        opt.step()
    out = path / "typer"
    out.mkdir()
    w1, w2 = model[0], model[2]
    np.savez(
        out / "weights.npz",
        w1=w1.weight.detach().numpy().T,
        b1=w1.bias.detach().numpy(),
        w2=w2.weight.detach().numpy().T,
        b2=w2.bias.detach().numpy(),
    )
    (out / "card.json").write_text(json.dumps({"encoder": encoder_name, "window": 150}))


def sign_inputs(project, kb):
    import torch

    from lince.artefacts.gnn import GROUPS, OTHER, build_group_adjacency

    dense = np.load(project.path("dense") / "vectors.npy").astype(np.float32)
    kge = np.load(project.path("kge") / "vectors.npy").astype(np.float32)
    aligned = np.zeros((len(dense), 64), dtype=np.float32)
    aligned[: len(kge)] = kge
    has = np.load(project.path("dense") / "has.npy")
    centered = dense - dense[has].mean(axis=0)
    _, _, vt = np.linalg.svd(centered[has], full_matrices=False)
    pca = centered @ vt[:64].T
    pca *= has[:, None]

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    x0 = np.hstack([unit(pca), unit(aligned[:, :32])])
    h, t = kb.con.execute("SELECT src, dst FROM edges").fetchnumpy().values()
    th, tt = (
        kb.con.execute("SELECT t.entity, e.id FROM types t JOIN entities e ON t.type = e.uri")
        .fetchnumpy()
        .values()
    )
    adj = build_group_adjacency(
        np.r_[h, th], np.r_[t, tt], np.r_[np.full(len(h), OTHER), np.zeros(len(th))], len(dense)
    )
    deg = np.stack([np.log1p(np.diff(a.indptr)) for a in adj], axis=1).astype(np.float32)
    hops = np.stack([v for a in adj for v in (a @ x0, a @ (a @ x0))], axis=1)
    rows = torch.from_numpy(np.hstack([dense, aligned, deg]))
    assert deg.shape[1] == len(GROUPS)
    return rows, torch.from_numpy(hops), has | (deg.sum(axis=1) > 0)


def train_sign(project, kb, path: Path, x, ids, encoder_name: str) -> None:
    import torch
    from torch import nn

    from lince.artefacts.gnn import GROUPS, export_context_tower, make_model

    rows, hops, has = sign_inputs(project, kb)
    ti = TypeIndex.load(project.path("types"))
    types = torch.from_numpy(ti.dense(np.arange(len(rows))).astype(np.float32))
    model = make_model(ti.k, {}, width=24, hidden=64, dim=32, ctx_in=x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    mask = torch.ones((len(rows), len(GROUPS)))
    for _ in range(8):
        for ix in torch.randperm(len(ids)).split(64):
            unique, target = torch.unique(ids[ix], return_inverse=True)
            sample = torch.randperm(len(rows))[:64]
            keep = (torch.rand(len(sample), len(GROUPS)) > 0.15).float()
            _, z = model.embed(rows[unique], hops[unique], mask[unique])
            aux, _ = model.embed(rows[sample], hops[sample], keep)
            logits = model.context(x[ix]) @ z.T * model.log_tau.exp().clamp(max=100)
            loss = nn.functional.cross_entropy(logits, target)
            loss += nn.functional.binary_cross_entropy_with_logits(
                model.type_head(aux), types[sample]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        _, z = model.embed(rows, hops, mask)
    path.mkdir()
    np.save(path / "vectors.npy", z.numpy().astype(np.float16) * has[:, None])
    np.save(path / "has.npy", has)
    export_context_tower(model, path / "tower.npz")
    (path / "card.json").write_text(json.dumps({"encoder": encoder_name, "window": 150}))


class ConstantScore:
    """A stage with no training-label variation leaves the serving tie order intact."""

    def predict(self, rows, **_):
        return np.zeros(len(rows))


def train_models(dis, kb, train, dev, seed, stage, variants):
    tr, va = (collect(dis, kb, docs, stage)[:3] for docs in (train, dev))
    names = dis.CHEAP_FEATURES if stage == "cheap" else dis.feature_names()
    models = {}
    for name, drop in variants.items():
        cols = [i for i, f in enumerate(names) if f not in drop]
        model = ConstantScore()
        if len(np.unique(tr[1])) > 1:
            model = fit_catboost(
                tr[0][:, cols],
                tr[1],
                tr[2],
                va[0][:, cols],
                va[1],
                va[2],
                [names[i] for i in cols],
                iterations=90,
                od_wait=20,
                threads=2,
                seed=seed,
            )
        models[name] = model, cols
    return models


def record(counts: Counter, mention, gold, pool, kept, pred) -> None:
    if mention.gold is None:
        counts["nil"] += 1
        counts["nil_correct"] += pred is None
    else:
        counts["linked"] += 1
        counts[
            bucket(
                {
                    "gold": gold,
                    "pred": [pred],
                    "gold_in_pool": gold in pool,
                    "gold_in_kept": gold in kept,
                }
            )
        ] += 1


def score(dis, kb, docs, models):
    counts = {name: defaultdict(Counter) for name in ("prior", *models)}
    all_ids = kb.ids(m.gold for d in docs for m in d.mentions if m.gold)
    serving = Disambiguator(kb, dataclasses.replace(dis.s, algorithm="ranker"))
    serving._cb = models["D"][0]
    serving._cb1 = dis._cb1
    for doc_index, doc in enumerate(docs):
        expected = serving.run(doc)[0] if doc_index < 3 else None
        pool, seeds, _ = dis.candidates_only(doc)
        order = {e: i for i, e in enumerate(seeds)}
        pairs, x = dis.features(doc)
        kept = [set() for _ in doc.mentions]
        for mi, e in pairs:
            kept[mi].add(e)
        prior = kb.prior([m.surface for m in doc.mentions], k=dis.s.prior_k)
        predictions = (
            {
                name: model.predict(x[:, cols], prediction_type="RawFormulaVal", thread_count=2)
                for name, (model, cols) in models.items()
            }
            if pairs
            else {}
        )
        for mi, m in enumerate(doc.mentions):
            prior_pool = [e for e, _ in prior[mi]]
            gold = all_ids[m.gold] if m.gold else None
            groups = ["all"]
            if gold is not None:
                groups.append("full" if " " in m.surface else "bare")
            if gold is not None and prior_pool and gold != prior_pool[0]:
                groups.append("prior-disagrees")
                prior_by_entity = dict(prior[mi])
                if gold in prior_by_entity and prior[mi][0][1] > prior_by_entity[gold]:
                    groups.append("prior-stronger-wrong")
            for group in groups:
                record(
                    counts["prior"][group],
                    m,
                    gold,
                    prior_pool,
                    prior_pool,
                    prior_pool[0] if prior_pool else None,
                )
            mention_rows = [i for i, (j, _) in enumerate(pairs) if j == mi]
            for name in models:
                pred = None
                if mention_rows:
                    best = max(
                        mention_rows, key=lambda i: (predictions[name][i], -order[pairs[i][1]])
                    )
                    pred = pairs[best][1]
                if name == "D" and expected is not None:
                    assert expected[mi].uri == (kb.uris([pred])[pred] if pred is not None else None)
                for group in groups:
                    record(counts[name][group], m, gold, pool[mi], kept[mi], pred)
    return counts


def no_tags(docs):
    return [
        dataclasses.replace(d, mentions=[dataclasses.replace(m, tag=None) for m in d.mentions])
        for d in docs
    ]


def run(root: Path, params: Parameters, encoder_name: str, ablate: bool):
    import torch

    from lince.artefacts.build import build_graph_aux

    generate(root, params)
    cfg_path = root / "config.yaml"
    cfg = json.loads(cfg_path.read_text())
    cfg.update(encoder={"model": encoder_name}, fastrp={"dim": 64})
    cfg_path.write_text(json.dumps(cfg))
    torch.manual_seed(params.seed)
    torch.set_num_threads(2)
    project, _ = build_project(cfg_path, only=["dense", "coarse_types", "fine_types", "fastrp"])
    train, dev, test = (no_tags(read_corpus(root / f"{s}.jsonl")) for s in ("train", "dev", "test"))
    fit = [d for i, d in enumerate(train) if i % 3]
    write_jsonl(train[::3], root / "prior.jsonl")
    build_prior(project, [root / "prior.jsonl"])
    build_graph_aux(str(project.kb_path), project.path("graph"))
    kb = project.kb()
    try:
        x, ids = train_mentions(kb, encoder_name, train[::3])
        train_typer(project.path("types"), x, ids, encoder_name)
        gnn = root / "gnn"
        train_sign(project, kb, gnn, x, ids, encoder_name)
        team = root / "team"
        team.mkdir()
        np.save(team / "flags.npy", np.zeros(kb.n_entities() + 1, dtype=np.uint8))
        settings = Settings(
            graph_mode="fast",
            prior_k=30,
            prune_k=10,
            max_out_degree=200,
            common_entities=True,
            search_limit=100,
            fuzzy_kind=LABEL,
            dense_k=10,
            dense_pool=5000,
            dense_path=str(project.path("dense")),
            kge_path=str(project.path("kge")),
            graph_extra=("pr", "ppr"),
            graph_dir=str(project.path("graph")),
            type_path=str(project.path("types")),
            team_path=str(team),
            gnn_path=str(gnn),
        )
        dis = Disambiguator(kb, settings)
        prune = train_models(dis, kb, fit, dev, params.seed, "cheap", {"prune": ()})
        dis = Disambiguator(kb, dataclasses.replace(settings, prune_model_path="in-memory"))
        dis._cb1 = prune["prune"][0]
        variants = {"D": ()}
        if ablate:
            variants.update({f"drop-{g}": columns_of(g) for g in ABLATIONS})
        models = train_models(dis, kb, fit, dev, params.seed, "full", variants)
        return {
            "params": dataclasses.asdict(params),
            "splits": {
                "prior_aux": len(train[::3]),
                "ranker_train": len(fit),
                "dev": len(dev),
                "test": len(test),
            },
            "constant_stages": [
                name
                for name, (model, _) in (prune | models).items()
                if isinstance(model, ConstantScore)
            ],
            "counts": score(dis, kb, test, models),
        }
    finally:
        kb.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--encoder", default="minishlab/potion-base-8M", help="256-dimensional encoder"
    )
    parser.add_argument("--lock", type=Path, default=lock_path())
    parser.add_argument("--json", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--docs", type=int, default=240)
    parser.add_argument("--entities", type=int, default=480)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    return parser


def main():
    args = build_parser().parse_args()
    output = {"encoder": args.encoder, "runs": {}}
    for case in args.cases:
        for seed in args.seeds:
            base = Parameters(
                entities=args.entities,
                docs_per_split=args.docs,
                seed=seed,
                topics=12,
                alias_sizes=(5,),
            )
            params = dataclasses.replace(base, **CASES[case])
            with (
                tempfile.TemporaryDirectory(dir=args.scratch) as scratch,
                args.lock.open("a") as lock,
            ):
                fcntl.flock(lock, fcntl.LOCK_EX)
                run_result = run(
                    Path(scratch) / "data",
                    params,
                    args.encoder,
                    case in {"coherence-0", "base", "coherence-100"}
                    or case.startswith("kore-like"),
                )
            output["runs"][f"{case}/{seed}"] = run_result
            args.json.write_text(json.dumps(output, indent=2) + "\n")
            print(f"{case}/{seed}", dict(run_result["counts"]["D"]["all"]), flush=True)


if __name__ == "__main__":
    main()
