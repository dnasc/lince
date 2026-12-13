"""Supervision for a project: the mention prior, the stage-1 prune model, the stage-2 ranker, evaluation.

Library form of ``bench/train_ranker.py`` and ``bench/evaluate.py`` for any annotated JSONL corpus
(``corpus/format.py``) and any KB (no AIDA, no Wikidata ids). ``lince prior|train|evaluate`` call
these functions; they update the project manifest and write model cards next to the models.

Leakage control: when the prior is built from the same corpus the ranker trains on, each training
document's features use a prior computed WITHOUT that document (``prior_folds`` cross-fitting), so
the ranker learns how much to trust the prior instead of trusting a table that memorised its answer.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import random
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lince.core.document import Document
from lince.corpus.format import corpus_fingerprint, read_corpus
from lince.corpus.format import stats as corpus_stats
from lince.kb.store import ALT, KnowledgeBase
from lince.project.config import TrainConfig
from lince.project.prior import load_prior
from lince.project.project import Project, ProjectError, core_fingerprint, now
from lince.ranking.disambiguate import Disambiguator, Settings, model_card_path


def build_prior(
    project: Project, corpora: list[str | Path], alias_weight: float | None = None
) -> dict:
    """Merge alias counts with the linked mentions of ``corpora`` into the project's ``pem`` table."""
    docs: list[Document] = []
    sources = []
    for c in corpora:
        d = read_corpus(c)
        docs += d
        sources.append(
            {"path": str(Path(c).resolve()), "sha256": corpus_fingerprint(c), **corpus_stats(d)}
        )
    aw = project.config.prior.alias_weight if alias_weight is None else alias_weight
    kb = project.kb(read_only=False, load_index=False)
    try:
        out = load_prior(kb, docs, project.path("prior") / "prior.parquet", aw)
        kb.load_index()  # writes the serving cache for the new fingerprint
        project.manifest["prior"] = {
            "sources": sources,
            "alias_weight": aw,
            "stats": out,
            "kb": core_fingerprint(kb),
            "summary": f"{out['pairs']} pairs / {out['keys']} keys from {out['corpus_mentions']} linked mentions "
            f"+ aliases (weight {aw})",
            "built": now(),
        }
        project.save()
    finally:
        kb.close()
    return project.manifest["prior"]


def _prior_sources(project: Project) -> list[dict]:
    return (project.manifest.get("prior") or {}).get("sources", [])


def drop_tags(docs: list[Document], rate: float, seed: int = 0) -> list[Document]:
    """Hide NER tags on a fraction of documents so the model also works without a tagger."""
    rng = random.Random(seed)  # noqa: S311 (sampling, not secrets)
    out = []
    for d in docs:
        if rng.random() < rate:
            d = Document(d.id, d.text, [dataclasses.replace(m, tag=None) for m in d.mentions])
        out.append(d)
    return out


def collect(dis: Disambiguator, kb: KnowledgeBase, docs: list[Document], stage: str = "full"):
    """(X, y, groups, segs): one row per (mention, candidate); label = candidate is the gold entity.

    ``segs`` lists (first row, last row, pairs) per document with candidates. Mentions whose gold is
    not among the candidates still contribute negatives."""
    xs, ys, groups, segs = [], [], [], []
    for d in docs:
        if stage == "cheap":
            per_mention, _, priors = dis.candidates_only(d)
            pairs, x = dis.cheap_features(d, per_mention, priors)
        else:
            pairs, x = dis.features(d)
        if not pairs:
            continue
        uris = kb.uris(e for _, e in pairs)
        segs.append((len(xs), len(xs) + len(pairs), pairs))
        for (mi, e), row in zip(pairs, x, strict=True):
            gold = d.mentions[mi].gold
            xs.append(row)
            ys.append(int(gold is not None and uris[e] == gold))
            groups.append(f"{d.id}:{mi}")
    n_feat = len(Disambiguator.CHEAP_FEATURES) if stage == "cheap" else len(dis.feature_names())
    x = np.asarray(xs) if xs else np.empty((0, n_feat))
    return x, np.asarray(ys), groups, segs


def mention_accuracy(model, x, y, groups) -> tuple[float, int]:
    """Argmax per mention over mentions that have the gold among their candidates."""
    if not len(y):
        return 0.0, 0
    score = model.predict(x, prediction_type="RawFormulaVal")
    best: dict[str, tuple[float, int]] = {}
    has_pos: set[str] = set()
    for g, s_, y_ in zip(groups, score, y, strict=True):
        if y_:
            has_pos.add(g)
        if g not in best or s_ > best[g][0]:
            best[g] = (s_, y_)
    return sum(best[g][1] for g in has_pos) / max(1, len(has_pos)), len(has_pos)


def fit_catboost(
    xtr,
    ytr,
    gtr,
    xva,
    yva,
    gva,
    feats,
    *,
    iterations: int,
    loss: str = "YetiRank",
    depth: int = 6,
    learning_rate: float = 0.05,
    seed: int = 0,
    threads: int = 4,
    od_wait: int = 100,
    verbose: int = 0,
):
    """CatBoost on (mention, candidate) rows; ranking losses group the rows by mention."""
    from catboost import CatBoost, Pool

    listwise = loss != "Logloss"
    params = {
        "iterations": iterations,
        "depth": depth,
        "learning_rate": learning_rate,
        "loss_function": loss,
        "eval_metric": "NDCG:top=1" if listwise else "AUC",
        "random_seed": seed,
        "od_type": "Iter",
        "od_wait": od_wait,
        "verbose": verbose,
        "thread_count": threads,
        "allow_writing_files": False,
    }
    model = CatBoost(params)
    train = Pool(xtr, ytr, feature_names=list(feats), group_id=gtr if listwise else None)
    if len(yva) and yva.sum() > 0:
        evalp = Pool(xva, yva, feature_names=list(feats), group_id=gva if listwise else None)
        model.fit(train, eval_set=evalp, use_best_model=True)
    else:
        model.fit(train)
    return model


def _write_model(model, path: Path, card: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path))
    card = {**card, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "created": now()}
    Path(model_card_path(str(path))).write_text(json.dumps(card, indent=1))
    return card


_FIT_KEYS = {"iterations", "loss", "depth", "learning_rate", "seed", "threads"}


@dataclass
class _Corpora:
    train: list[Document]
    dev: list[Document]
    train_sha: str
    crossfit: bool
    train_aug: list[Document]  # ``train`` with NER tags dropped (``TrainConfig.tag_dropout``)


def _read_corpora(
    project: Project, cfg: TrainConfig, train_path: str | Path, dev_path: str | Path | None
) -> _Corpora:
    train_docs = read_corpus(train_path)
    train_sha = corpus_fingerprint(train_path)
    if dev_path:
        dev_docs = read_corpus(dev_path)
    else:  # no dev corpus: hold out every 5th training document for early stopping
        dev_docs = train_docs[::5]
        train_docs = [d for i, d in enumerate(train_docs) if i % 5]
    if not any(m.gold for d in train_docs for m in d.mentions):
        raise ProjectError(f"{train_path} has no linked mentions (entity: null everywhere)")
    crossfit = cfg.prior_folds >= 2 and any(
        s["sha256"] == train_sha for s in _prior_sources(project)
    )
    train_aug = drop_tags(train_docs, cfg.tag_dropout, cfg.seed)
    return _Corpora(train_docs, dev_docs, train_sha, crossfit, train_aug)


def _base_settings(project: Project, cfg: TrainConfig) -> Settings:
    use = set(cfg.use)
    return Settings(
        algorithm="hits",
        prior_k=cfg.prior_k,
        max_out_degree=cfg.max_out_degree,
        dense_path=str(project.path("dense")) if "dense" in use and project.has("dense") else None,
        dense_k=cfg.dense_k,
        kge_path=str(project.path("kge")) if "kge" in use and project.has("fastrp") else None,
        graph_mode="fast",
        team_path=str(project.path("team")) if project.has("team") else None,
        prune_k=cfg.prune_k,
        prune_min=cfg.prune_min,
        prune_max=cfg.prune_max,
        fuzzy_kind=ALT,
        common_entities=True,
    )


Rows = tuple[np.ndarray, np.ndarray, list[str]]


@dataclass
class _Trainer:
    """One ``train_project`` run: the open KB, the corpora and what every model card shares."""

    project: Project
    cfg: TrainConfig
    kb: KnowledgeBase
    corpora: _Corpora
    log: Callable[[str], object]
    stats_common: dict = field(default_factory=dict)
    card_common: dict = field(default_factory=dict)
    report: dict = field(default_factory=dict)

    @property
    def models_dir(self) -> Path:
        return self.project.path("models")

    def features(self, settings: Settings, stage: str) -> tuple[Rows, Rows]:
        """(train rows, dev rows); train rows use the cross-fitted prior when it applies."""
        make = functools.partial(Disambiguator, self.kb, settings)
        train_aug = self.corpora.train_aug
        if self.corpora.crossfit:
            tr = self._crossfit_rows(make, train_aug, stage)
        else:
            x, y, g, _ = collect(make(), self.kb, train_aug, stage)
            tr = (x, y, g)
        xv, yv, gv, _ = collect(make(), self.kb, self.corpora.dev, stage)
        return tr, (xv, yv, gv)

    def _crossfit_rows(self, make, docs_train: list[Document], stage: str) -> Rows:
        project, kb, folds = self.project, self.kb, self.cfg.prior_folds
        aw = project.manifest["prior"]["alias_weight"]
        others: list[Document] = []
        for s in _prior_sources(project):
            if s["sha256"] != self.corpora.train_sha:
                others += read_corpus(s["path"])
        parts = []
        for f in range(folds):
            held = {d.id for d in self.corpora.train[f::folds]}
            rest = [d for d in self.corpora.train if d.id not in held]
            load_prior(kb, others + rest, project.path("prior") / "fold.parquet", aw)
            kb.load_index(cache=None)
            parts.append(collect(make(), kb, [d for d in docs_train if d.id in held], stage))
        kb.load_pem(project.path("prior") / "prior.parquet", prefix="")  # full prior for dev
        kb.load_index(cache=None)
        xtr = np.vstack([p[0] for p in parts if len(p[0])])
        ytr = np.concatenate([p[1] for p in parts])
        return xtr, ytr, [g for p in parts for g in p[2]]

    def fit(self, rows: tuple[Rows, Rows], feats: list[str]) -> tuple[Any, float, int]:
        (xtr, ytr, gtr), (xva, yva, gva) = rows
        fit_kw = self.cfg.model_dump(include=_FIT_KEYS)
        model = fit_catboost(xtr, ytr, gtr, xva, yva, gva, feats, **fit_kw)
        acc, n_va = mention_accuracy(model, xva, yva, gva)
        return model, acc, n_va

    def write(self, model, name: str, card: dict) -> dict:
        return _write_model(model, self.models_dir / name, {**card, **self.card_common})

    def prune(self, base: Settings) -> str | None:
        """Stage 1: the prune model over the cheap features (no graph step), when it is useful."""
        cfg, manifest = self.cfg, self.project.manifest
        rows = self.features(base, "cheap")
        _, ytr, gtr = rows[0]
        sizes = np.bincount(np.unique(gtr, return_inverse=True)[1]) if len(gtr) else np.zeros(1)
        biggest = int(sizes.max(initial=0))
        want = (
            cfg.prune_max is not None
            or cfg.prune is True
            or (cfg.prune == "auto" and biggest > cfg.prune_k)
        )
        if not (want and ytr.sum() > 0):
            manifest.get("models", {}).pop("prune", None)
            self.log(
                "prune model: skipped (no mention has more than prune_k candidates)"
                if cfg.prune == "auto"
                else "prune model: disabled"
            )
            return None
        feats = list(Disambiguator.CHEAP_FEATURES)
        model, acc, n_va = self.fit(rows, feats)
        card = self.write(
            model,
            "prune.cbm",
            {
                "features": feats,
                "stage": "cheap",
                "prune_model_sha256": None,
                "settings": dataclasses.asdict(base),
                "train": {**self.stats_common, "pairs": len(ytr)},
                "dev_accuracy_given_gold_in_candidates": round(acc, 4),
                "dev_mentions": n_va,
                "best_iteration": model.get_best_iteration(),
            },
        )
        manifest.setdefault("models", {})["prune"] = {
            "path": "models/prune.cbm",
            "sha256": card["sha256"],
            "card": "models/prune.cbm.json",
            "dev_accuracy": round(acc, 4),
        }
        self.report["prune"] = {"dev_accuracy": round(acc, 4), "pairs": len(ytr)}
        self.log(f"prune model: dev accuracy {acc:.3f} over {n_va} mentions")
        return str(self.models_dir / "prune.cbm")

    def ranker(self, settings: Settings) -> None:
        """Stage 2: the ranker over every feature, on the pruned candidates."""
        rows = self.features(settings, "full")
        ytr = rows[0][1]
        if not len(ytr) or ytr.sum() == 0:
            raise ProjectError(
                "no training row has the gold entity among its candidates: check the entity "
                "URIs in the corpus against the KB and the prior (lince prior)"
            )
        feats = list(Disambiguator(self.kb, settings).feature_names())
        model, acc, n_va = self.fit(rows, feats)
        imp = sorted(
            zip(feats, model.get_feature_importance(type="PredictionValuesChange"), strict=True),
            key=lambda t: -t[1],
        )
        prune = settings.prune_model_path
        card = self.write(
            model,
            "ranker.cbm",
            {
                "features": feats,
                "stage": "full",
                "prune_model_sha256": hashlib.sha256(Path(prune).read_bytes()).hexdigest()
                if prune
                else None,
                "settings": dataclasses.asdict(settings),
                "train": {**self.stats_common, "pairs": len(ytr)},
                "dev_accuracy_given_gold_in_candidates": round(acc, 4),
                "dev_mentions": n_va,
                "best_iteration": model.get_best_iteration(),
                "feature_importance": [(k, round(float(v), 1)) for k, v in imp],
            },
        )
        self.project.manifest.setdefault("models", {})["ranker"] = {
            "path": "models/ranker.cbm",
            "sha256": card["sha256"],
            "card": "models/ranker.cbm.json",
            "dev_accuracy": round(acc, 4),
            "features": len(feats),
            "trained": now(),
        }
        self.project.save()
        self.report["ranker"] = {
            "dev_accuracy_given_gold_in_candidates": round(acc, 4),
            "dev_mentions": n_va,
            "pairs": len(ytr),
            "best_iteration": model.get_best_iteration(),
            "top_features": [(k, round(float(v), 1)) for k, v in imp[:8]],
        }
        self.log(
            f"ranker: dev accuracy {acc:.3f} over {n_va} mentions; top features "
            f"{', '.join(k for k, _ in imp[:5])}"
        )


def _stats_common(project: Project, cfg: TrainConfig, c: _Corpora, train_path, dev_path) -> dict:
    return {
        "corpus": {
            "path": str(Path(train_path).resolve()),
            "sha256": c.train_sha,
            **corpus_stats(c.train),
        },
        "dev": {
            "path": str(Path(dev_path).resolve()) if dev_path else "every 5th training document",
            **corpus_stats(c.dev),
        },
        "iterations": cfg.iterations,
        "tag_dropout": cfg.tag_dropout,
        "seed": cfg.seed,
        "prior_crossfit_folds": cfg.prior_folds if c.crossfit else None,
        "prior_sources": [s["sha256"] for s in _prior_sources(project)],
    }


def _card_common(project: Project, cfg: TrainConfig, kb: KnowledgeBase, base: Settings) -> dict:
    dense, kge, team = base.dense_path, base.kge_path, base.team_path
    return {
        "kb": {"path": str(project.kb_path), "fingerprint": kb.fingerprint()},
        "dense_model": json.loads((Path(dense) / "card.json").read_text())["model"]
        if dense
        else None,
        "kge": json.loads((Path(kge) / "card.json").read_text()) if kge else None,
        "team": {
            "managed": True,
            "rule": json.loads((Path(team) / "card.json").read_text())["rule"],
        }
        if team
        else None,
        "gnn": None,
        "types": None,
        "loss": cfg.loss,
        "first_model_sha256": None,
        "oof_folds": None,
        "project": {"name": project.config.name, "config_hash": project.manifest["config_hash"]},
    }


def train_project(
    project: Project,
    train_path: str | Path,
    dev_path: str | Path | None = None,
    log=print,
    **overrides,
) -> dict:
    """Train the stage-1 prune model (when useful) and the stage-2 ranker; update the manifest.

    ``overrides`` replace entries of the config's ``train`` section (iterations, loss, prior_k, ...).
    """
    over = {k: v for k, v in overrides.items() if v is not None}
    cfg = TrainConfig.model_validate({**project.config.train.model_dump(), **over})
    if not project.has_prior():
        raise ProjectError(
            "train needs a prior: run `lince prior DIR corpus.jsonl` (or `build`) first"
        )
    c = _read_corpora(project, cfg, train_path, dev_path)
    base = _base_settings(project, cfg)
    crossfit = f"{cfg.prior_folds} folds" if c.crossfit else "off (prior built from other data)"
    log(
        f"train: {len(c.train)} docs, dev {len(c.dev)} docs, dense={bool(base.dense_path)} "
        f"kge={bool(base.kge_path)}, prior cross-fitting={crossfit}"
    )
    kb = project.kb(read_only=False, load_index=True)
    t = _Trainer(project, cfg, kb, c, log)
    try:
        t.report = {
            "train_docs": len(c.train),
            "dev_docs": len(c.dev),
            "prior_crossfit": c.crossfit,
        }
        t.stats_common = _stats_common(project, cfg, c, train_path, dev_path)
        t.card_common = _card_common(project, cfg, kb, base)
        prune_path = t.prune(base)
        t.ranker(dataclasses.replace(base, prune_model_path=prune_path))
    finally:
        kb.close()
    return t.report


@dataclass
class _Tally:
    """Counts of an evaluation: in-KB mentions, correct, gold among candidates, NIL handling."""

    n: int = 0
    correct: int = 0
    recall: int = 0
    nil: int = 0
    nil_linked: int = 0
    lat: list[float] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)

    def add(self, doc: Document, results, in_kb: set) -> None:
        for r in results:
            g = r.mention.gold
            if g is None:
                self.nil += 1
                self.nil_linked += r.uri is not None
                continue
            if g not in in_kb:
                continue
            self.n += 1
            self.correct += r.uri == g
            self.recall += any(u == g for u, _ in r.candidates)
            if r.uri != g and len(self.errors) < 10:
                self.errors.append(
                    {
                        "doc": doc.id,
                        "surface": r.mention.surface,
                        "gold": g.rsplit("/", 1)[-1],
                        "predicted": (r.uri or "-").rsplit("/", 1)[-1],
                        "candidates": len(r.candidates),
                    }
                )


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def evaluate_project(
    project: Project, corpus: str | Path, profile: str = "fast", scorer=None, **settings_overrides
) -> dict:
    """In-KB accuracy of a profile on an annotated corpus (GERBIL D2KB view)."""
    docs = read_corpus(corpus)
    kb = project.kb(read_only=True)
    t = _Tally()
    try:
        dis = project.disambiguator(kb, profile, scorer=scorer, **settings_overrides)
        in_kb = set(kb.ids({m.gold for d in docs for m in d.mentions if m.gold}))
        if docs:
            dis.run(docs[0])  # warm-up outside the timings
        for d in docs:
            t0 = time.perf_counter()
            results, _ = dis.run(d)
            t.lat.append((time.perf_counter() - t0) * 1e3)
            t.add(d, results, in_kb)
    finally:
        kb.close()
    n_all = sum(1 for d in docs for m in d.mentions if m.gold)
    p50, p90 = np.percentile(t.lat, [50, 90]).tolist() if t.lat else [float("nan")] * 2
    return {
        "corpus": str(corpus),
        "profile": profile,
        **corpus_stats(docs),
        "mentions_in_kb": t.n,
        "accuracy": _ratio(t.correct, t.n),
        "accuracy_all_mentions": _ratio(t.correct, n_all),
        "candidate_recall": _ratio(t.recall, t.n),
        "nil_mentions": t.nil,
        "nil_linked_anyway": t.nil_linked,
        "latency_ms": {
            "p50": round(p50, 2),
            "p90": round(p90, 2),
            "mean": round(statistics.mean(t.lat), 2) if t.lat else None,
        },
        "sample_errors": t.errors,
        "settings": {
            k: v
            for k, v in dataclasses.asdict(dis.s).items()
            if k in ("algorithm", "prior_k", "max_out_degree", "graph_mode")
        },
    }
