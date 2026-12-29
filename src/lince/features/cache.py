"""Content-addressed cache of ranker feature tables, sliced by column.

One entry per (corpus split, tag dropout, stage, everything that changes the CANDIDATES or the values
of existing columns). Optional feature groups (team, types, gnn, doc_context, graph_extra, stage1, cbd) only ADD
columns, so an entry holds the superset of the groups requested so far and a variant that keeps or
drops columns reads it by column selection (``Table.select``) instead of re-extracting:

    store = FeatureStore(kb)
    tab = store.table(settings, "train", tag_dropout=0.3)      # extracts once, then cache hits
    x = tab.select(feature_columns(variant_settings))            # an ablation is a slice

The key is a hash of CONTENTS, not mtimes: ``FEATURE_VERSION`` and its golden digest (the extraction
code, pinned by a golden-output test), ``kb.ingest.INGEST_VERSION``, the split's corpus file, the settings that shape candidates (minus the sliceable
groups), the KB fingerprint, and the cards of the artefacts the table was built with (dense encoder, FastRP, pruning model, ...).
Sliceable groups carry their own artefact fingerprint inside the entry, so a different GNN (other card)
is a miss for that group, never a silent reuse.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lince.features.registry import LEAVES, feature_columns
from lince.graph.signals import GROUPS as GRAPH_EXTRA_GROUPS
from lince.kb.ingest import INGEST_VERSION

# Settings that only add columns (groups); everything else shapes the rows or existing values
SLICE_FIELDS = (
    "team_path",
    "type_path",
    "gnn_path",
    "doc_context",
    "graph_extra",
    "stage1_score",
    "cbd_path",
)
# not part of feature extraction at all
IGNORED_FIELDS = ("drop_features", "model_path", "model2_path", "second_pass")
# Digest of the extraction output on the golden fixture (tests/test_feature_golden.py), per feature
# version. Append-only: changed output adds version N+1 with its digest. The key carries the digest,
# so overwriting the current entry instead of adding one still moves every key. Not a source hash:
# refactors would move it, and a miss re-extracts Wikidata5M for hours (decisions.md, 2026-12-09).
FEATURE_DIGESTS = {1: "d602247909b83b1d", 2: "190493751e4a9a42", 3: "014097ac79df83c1"}
FEATURE_VERSION = max(FEATURE_DIGESTS)
# Groups the golden digest leaves out, pinned on their own (tests/test_feature_golden.py) and stored as
# the group's fingerprint in each entry, so a changed value re-extracts only the entries holding it.
GROUP_DIGESTS = {"stage1": "87055e8a6536dfc7", "cbd": "378d3de583f32505"}
DEFAULT_ROOT = ".lince-cache/featcache"
AIDA_SPLITS = ("train", "testa", "testb", "validation", "test")


def sha1_hex(data: bytes | str) -> str:
    return hashlib.sha1(
        data if isinstance(data, bytes) else data.encode(), usedforsecurity=False
    ).hexdigest()


def file_hash(path: str | Path) -> str:
    """Content hash of a file, or of a directory (relative names + contents of every file in it)."""
    if Path(path).is_dir():
        from lince.corpus.format import corpus_fingerprint

        return corpus_fingerprint(path)[:16]
    return sha1_hex(Path(path).read_bytes())[:16]


def artefact_fp(path: str | None) -> str | None:
    """Fingerprint of an artefact directory or file: the contents of its card(s), else its path."""
    if not path:
        return None
    p = Path(path)
    if p.is_file():
        return file_hash(p)
    cards = sorted(p.glob("card.json")) + sorted(p.glob("*/card.json"))
    return sha1_hex("".join(c.read_text() for c in cards))[:16] if cards else f"path:{path}"


def corpus_path(spec: str, root: str = "data/corpus") -> Path:
    if spec in AIDA_SPLITS:
        from lince.corpus.aida import SPLIT_FILES

        return Path(root) / "aida" / f"{SPLIT_FILES[spec]}.parquet"
    if Path(spec).exists():
        return Path(spec)
    return Path(root) / f"{spec}.ttl"


GOLD_MAP = "gold_wikidata.tsv"
# The copy behind the published KORE50/Reuters-128 numbers (decisions.md, 2026-12-23): untracked,
# and a rebuild can map redirects differently.
GOLD_MAP_SHA256 = "1bfc7a70540f55e081b7df05452574ded51c95cabec1d0f4368d28d38a065515"
DBPEDIA_RESOURCE = "http://dbpedia.org/resource/"
WIKIDATA_ENTITY = "http://www.wikidata.org/entity/"


def read_gold_map(path: str | Path) -> dict[str, str]:
    """DBpedia gold URI -> Wikidata entity URI. Without the file a Wikidata evaluation would score
    every NIF gold as out of KB, so its absence is an error that says how to rebuild it."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: a Wikidata-keyed KB needs it to map the DBpedia golds of KORE50 and "
            "Reuters-128. Rebuild it with `uv run python scripts/map_gold_wikidata.py "
            "data/corpus/kore50.ttl data/corpus/reuters128.ttl`; the copy behind the published "
            f"numbers has sha256 {GOLD_MAP_SHA256} (a rebuild through the enwiki API may differ)."
        )
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        g, _, q = line.partition("\t")
        if q:
            out[g] = WIKIDATA_ENTITY + q
    return out


def wikidata_keyed(kb, sample: int = 1000) -> bool:
    """Most of the first ``sample`` entities have Wikidata URIs. Not only id 0: a DBpedia-style
    ingest numbers ontology classes first."""
    uris = kb.uris(range(sample)).values()
    wd = sum(u.startswith(WIKIDATA_ENTITY) for u in uris)
    return wd > sum(u.startswith(DBPEDIA_RESOURCE) for u in uris)


def load_docs(spec: str, root: str = "data/corpus", wikidata: bool = True):
    """Documents of a split: an AIDA split name, a NIF corpus name (``kore50``, ``reuters128``), or a
    path to a ``.ttl`` file or an annotated corpus (``.jsonl``, ``.jsonl.gz``, ``.parquet``, directory).
    With ``wikidata``, DBpedia golds of a NIF corpus are mapped through ``gold_wikidata.tsv``, which
    must then exist; without it they are kept for a DBpedia KB."""
    if spec in AIDA_SPLITS:
        from lince.corpus.aida import read_aida

        return read_aida(spec, str(Path(root) / "aida"))
    path = corpus_path(spec, root)
    if path.is_dir() or path.suffix in (".jsonl", ".parquet") or path.name.endswith(".jsonl.gz"):
        from lince.corpus.format import read_corpus

        return read_corpus(path)
    from lince.corpus.nif import read_nif

    docs = read_nif(path)
    if not wikidata or not any(
        (m.gold or "").startswith(DBPEDIA_RESOURCE) for d in docs for m in d.mentions
    ):
        return docs
    gold_map = read_gold_map(Path(root) / GOLD_MAP)
    for d in docs:
        d.mentions = [
            dataclasses.replace(m, gold=gold_map.get(m.gold or "", m.gold)) for m in d.mentions
        ]
    return docs


def drop_tags(docs, rate: float, seed: int = 0):
    """Hide NER tags on a fraction of documents (same RNG sequence as bench/train_ranker.py)."""
    import random

    rng = random.Random(seed)  # noqa: S311 (sampling, not secrets)
    for d in docs:
        if rng.random() < rate:
            d.mentions = [dataclasses.replace(m, tag=None) for m in d.mentions]
    return docs


@dataclass
class Table:
    """Feature rows of a split: one row per (mention, candidate)."""

    X: np.ndarray
    y: np.ndarray
    groups: list[str]  # "docid:mention index" per row (rows are contiguous per mention)
    keys: list  # (doc id, mention index, gold) per row
    segs: list  # (first row, last row, pairs) per document with candidates
    columns: tuple[str, ...]
    n_inkb: int  # mentions whose gold entity is in the KB (accuracy denominator)
    n_mentions: int
    meta: dict

    def select(self, names) -> np.ndarray:
        idx = [self.columns.index(n) for n in names]
        return self.X[:, idx]


def slice_settings(s) -> dict:
    return {k: getattr(s, k) for k in SLICE_FIELDS}


def merge_slice(a, b):
    """``a`` with the sliceable groups of ``b`` added (``b`` wins on conflicting artefact paths)."""
    ge = tuple(g for g in GRAPH_EXTRA_GROUPS if g in set(a.graph_extra) | set(b.graph_extra))
    return dataclasses.replace(
        a,
        team_path=b.team_path or a.team_path,
        type_path=b.type_path or a.type_path,
        gnn_path=b.gnn_path or a.gnn_path,
        cbd_path=b.cbd_path or a.cbd_path,
        doc_context=a.doc_context or b.doc_context,
        stage1_score=a.stage1_score or b.stage1_score,
        graph_extra=ge,
    )


def group_fps(s) -> dict[str, str | None]:
    """Fingerprint of the artefact behind each active sliceable leaf group."""
    out = {}
    for name, g in LEAVES.items():
        if g.setting in SLICE_FIELDS and g.active(s):
            if not g.artefact:
                out[name] = GROUP_DIGESTS.get(name, "on")
            elif name in GROUP_DIGESTS:  # artefact and code both decide the values
                out[name] = f"{artefact_fp(getattr(s, g.artefact))}:{GROUP_DIGESTS[name]}"
            else:
                out[name] = artefact_fp(getattr(s, g.artefact))
    return out


LATE_FIELDS = {
    "acronym": False,
    "stem_fallback": False,
    "affix_clean": True,
    "label_preprocess": True,
    "coref_links": "subset",
    "coref_model_path": None,
    "coref_threshold": 0.5,
}


def extraction_settings(s) -> dict:
    """Settings that shape candidate rows and shared columns."""
    d = dataclasses.asdict(s)
    for k in (*SLICE_FIELDS, *IGNORED_FIELDS):
        d.pop(k, None)
    if d["prune_max"] is None:
        del d["prune_min"], d["prune_max"]
    for k, off in LATE_FIELDS.items():  # off: the keys of entries cached before they existed
        if d[k] == off:
            del d[k]
    return d


def key_parts(
    s, spec: str, tag_dropout: float, stage: str, kb_fp: dict, root: str = "data/corpus"
) -> dict:
    """Everything the entry depends on except the sliceable groups (see module doc)."""
    d = extraction_settings(s)
    prune = d.pop("prune_model_path", None)
    arte = {k: artefact_fp(d.pop(k, None)) for k in ("dense_path", "kge_path")}
    if "coref_model_path" in d:
        arte["coref_model_path"] = artefact_fp(d.pop("coref_model_path"))
    return {
        "feature_version": FEATURE_VERSION,
        "feature_digest": FEATURE_DIGESTS[FEATURE_VERSION],
        "kb_ingest": INGEST_VERSION,
        "split": spec,
        "corpus": file_hash(corpus_path(spec, root)),
        "gold_map": file_hash(Path(root) / GOLD_MAP)
        if spec not in AIDA_SPLITS and Path(root, GOLD_MAP).exists()
        else None,
        "tag_dropout": tag_dropout,
        "stage": stage,
        "settings": d,
        "prune": artefact_fp(prune),
        "artefacts": arte,
        "kb": kb_fp,
    }


class FeatureStore:
    """Cache front-end bound to one open ``KnowledgeBase``."""

    def __init__(
        self, kb, root: str | Path = DEFAULT_ROOT, corpus_root: str = "data/corpus", log=print
    ):
        self.kb, self.root, self.corpus_root, self.log = kb, Path(root), corpus_root, log
        self._fp: dict | None = None
        self._wikidata: bool | None = None
        self._dis: dict = {}
        self.stats = {"hit": 0, "extract": 0, "sliced": 0}

    @property
    def kb_fp(self) -> dict:
        if self._fp is None:
            self._fp = self.kb.fingerprint()
        return self._fp

    def _maps_golds(self, spec: str) -> bool:
        """Whether ``load_docs`` maps this split's golds: only a NIF corpus on a Wikidata KB."""
        if spec in AIDA_SPLITS or corpus_path(spec, self.corpus_root).suffix != ".ttl":
            return True
        if self._wikidata is None:
            self._wikidata = wikidata_keyed(self.kb)
        return self._wikidata

    def key(self, s, spec: str, tag_dropout: float = 0.0, stage: str = "full") -> tuple[str, dict]:
        parts = key_parts(s, spec, tag_dropout, stage, self.kb_fp, self.corpus_root)
        if parts["gold_map"] and not self._maps_golds(spec):
            parts["gold_map"] = None  # a DBpedia KB keeps its golds (load_docs)
        return sha1_hex(json.dumps(parts, sort_keys=True, default=str))[:16], parts

    def path(self, s, spec: str, tag_dropout: float = 0.0, stage: str = "full") -> Path:
        return self.root / f"{Path(spec).stem}_{self.key(s, spec, tag_dropout, stage)[0]}.pkl"

    def table(
        self, s, spec: str, tag_dropout: float = 0.0, stage: str = "full", cache: bool = True
    ) -> Table:
        """The table of ``spec`` holding at least the groups active in ``s``; extracts when the cached
        entry lacks one of them (the new entry is the union, so it serves both)."""
        key, parts = self.key(s, spec, tag_dropout, stage)
        file = self.root / f"{Path(spec).stem}_{key}.pkl"
        need = group_fps(s) if stage != "cheap" else {}
        entry = None
        if cache and file.exists():
            entry = self._read(file)
        if entry is not None:
            have = entry.meta["group_fps"]
            if all(have.get(g) == fp for g, fp in need.items()):
                self.stats["hit" if set(have) == set(need) else "sliced"] += 1
                self.log(
                    f"{spec}: features from {file.name} ({len(entry.columns)} columns, "
                    f"{len(have)} groups cached)"
                )
                return entry
            self.log(
                f"{spec}: cached entry lacks groups {sorted(set(need) - set(have))}; re-extracting the union"
            )
            s = merge_slice(_with_slice(s, entry.meta["slice"]), s)
        tab = self._extract(s, spec, tag_dropout, stage, parts)
        self.stats["extract"] += 1
        if cache:
            self.root.mkdir(parents=True, exist_ok=True)
            tmp = file.with_suffix(".tmp")
            # plain fields, not the class: moving ``Table`` to another module keeps every entry readable
            tmp.write_bytes(
                pickle.dumps({f.name: getattr(tab, f.name) for f in dataclasses.fields(tab)})
            )
            tmp.replace(file)
        return tab

    def _read(self, file: Path) -> Table | None:
        """The entry in ``file``, or None (a miss) when it is truncated or has other fields."""
        try:
            entry = Table(**pickle.loads(file.read_bytes()))  # noqa: S301 (the cache this module wrote)
            _ = entry.meta["group_fps"], entry.meta["slice"]
        except (pickle.UnpicklingError, EOFError, TypeError, KeyError, AttributeError) as exc:
            self.log(f"warning: unreadable cache entry {file.name} ({exc!r}); re-extracting")
            return None
        return entry

    def _disambiguator(self, s):
        from lince.ranking.disambiguate import Disambiguator

        k = json.dumps(dataclasses.asdict(s), sort_keys=True, default=str)
        if k not in self._dis:
            self._dis.clear()
            self._dis[k] = Disambiguator(self.kb, s)
        return self._dis[k]

    def _extract(self, s, spec: str, tag_dropout: float, stage: str, parts: dict) -> Table:
        from lince.ranking.disambiguate import Disambiguator

        if self.kb.index is None:
            self.kb.load_index()
        _ = self.kb.graph
        dis = self._disambiguator(
            dataclasses.replace(s, drop_features=(), algorithm="hits", model_path=None)
        )
        docs = drop_tags(load_docs(spec, self.corpus_root, self._maps_golds(spec)), tag_dropout)
        xs, ys, groups, keys, segs = [], [], [], [], []
        t = time.time()
        for d in docs:
            if stage == "cheap":
                per_mention, _, priors = dis.candidates_only(d)
                pairs, x = dis.cheap_features(d, per_mention, priors)
            else:
                pairs, x = dis.features(d)
            if not pairs:
                continue
            uris = self.kb.uris(e for _, e in pairs)
            segs.append((len(xs), len(xs) + len(pairs), pairs))
            for (mi, e), row in zip(pairs, x, strict=True):
                gold = d.mentions[mi].gold
                xs.append(row)
                ys.append(int(gold is not None and uris[e] == gold))
                groups.append(f"{d.id}:{mi}")
                keys.append((d.id, mi, gold))
        known = set(self.kb.ids({m.gold for d in docs for m in d.mentions if m.gold}))
        n_inkb = sum(1 for d in docs for m in d.mentions if m.gold in known)
        cols = tuple(Disambiguator.CHEAP_FEATURES) if stage == "cheap" else feature_columns(dis.s)
        self.log(
            f"{spec}: {len(docs)} docs, {len(xs):,} pairs, {sum(ys):,} positives, {n_inkb} in-KB mentions, "
            f"{time.time() - t:.0f}s"
        )
        meta = {
            "key": parts,
            "slice": slice_settings(dis.s),
            "group_fps": group_fps(dis.s) if stage != "cheap" else {},
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        x_arr = np.asarray(xs) if xs else np.empty((0, len(cols)))
        return Table(
            x_arr,
            np.asarray(ys),
            groups,
            keys,
            segs,
            cols,
            n_inkb,
            sum(len(d.mentions) for d in docs),
            meta,
        )


def _with_slice(s, sl: dict):
    return dataclasses.replace(
        s, **{k: (tuple(v) if isinstance(v, list) else v) for k, v in sl.items()}
    )
