"""Glue between ``KnowledgeBase``/``MemIndex`` and the Rust ``lince_core.Engine``."""

from __future__ import annotations

import errno
import json
import os
import threading
import weakref
from contextlib import ExitStack, contextmanager
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory, mkstemp
from typing import Any

import numpy as np
import pyarrow as pa

from lince.artefacts import patches
from lince.artefacts.patches import solid_dense
from lince.engines import folded
from lince.features import registry
from lince.kb.store import KnowledgeBase
from lince.ranking.modelcard import check_team_rule, load_catboost


def _arrow_utf8(arr: pa.Array) -> tuple[np.ndarray, np.ndarray]:
    """Offsets and data buffer of an Arrow (large_)string array as zero-copy numpy views."""
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    if arr.type == pa.string():
        odt = np.int32
    elif arr.type == pa.large_string():
        odt = np.int64
    else:
        raise TypeError(f"expected a string array, got {arr.type}")
    _, off, data = arr.buffers()
    offsets = np.frombuffer(off, dtype=odt)[arr.offset : arr.offset + len(arr) + 1]
    return offsets, (
        np.frombuffer(data, dtype=np.uint8) if data is not None else np.empty(0, np.uint8)
    )


_PRIVATE_EXPORTS: dict[tuple[str, int, int], str] = {}
_PRIVATE_LOCK = threading.Lock()
_private_dir: TemporaryDirectory | None = None


def _private_export(src: Path) -> str:
    """Export to a directory that lives as long as the process, once per model file version:
    on a read-only mount every engine rebuild (each refresh, in each worker) would export again."""
    global _private_dir
    st = src.stat()
    key = (str(src.resolve()), st.st_mtime_ns, st.st_size)
    with _PRIVATE_LOCK:
        if key not in _PRIVATE_EXPORTS:
            if _private_dir is None:
                _private_dir = TemporaryDirectory(prefix="lince-model-")
            out = Path(_private_dir.name) / f"{len(_PRIVATE_EXPORTS)}-{src.stem}.model.json"
            load_catboost(str(src)).save_model(str(out), format="json")
            _PRIVATE_EXPORTS[key] = str(out)
        return _PRIVATE_EXPORTS[key]


@contextmanager
def model_json(model_path: str):
    """Keep the CatBoost JSON available until the engine has loaded it."""
    src = Path(model_path)
    out = src.with_suffix(".model.json")
    if out.exists() and out.stat().st_mtime_ns >= src.stat().st_mtime_ns:
        yield str(out)
        return
    try:
        fd, name = mkstemp(dir=out.parent, prefix=f".{out.name}.")
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise
        yield _private_export(src)
        return
    os.close(fd)
    tmp = Path(name)
    try:
        load_catboost(str(src)).save_model(str(tmp), format="json")
        tmp.chmod(src.stat().st_mode & 0o666)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    yield str(out)


_INDEX_DTYPES = {
    "key_hash": np.uint64,
    "key_lid": np.int32,
    "l_entity": np.int32,
    "l_kind": np.int8,
    "l_len": np.int32,
    "tok_hash": np.uint64,
    "tok_ptr": np.int64,
    "tok_lid": np.int32,
    "redirect_to": np.int32,
    "is_disamb": np.bool_,
    "type_flag": np.int8,
    "pem_hash": np.uint64,
    "pem_entity": np.int32,
    "pem_p": np.float64,
}
# GnnIndex users fall back to this encoder when the card names none (features/columns.py)
GNN_DEFAULT_ENCODER = "minishlab/potion-base-8M"


class _TeamPathDefault(Enum):
    CARD = "card"


def make_engine(
    kb: KnowledgeBase,
    dense_path: str | None = None,
    model_dir: str | None = None,
    kge_path: str | None = None,
    model_path: str | None = None,
    prune_model_path: str | None = None,
    team_path: str | None | _TeamPathDefault = _TeamPathDefault.CARD,
    doc_context: bool | None = None,
    gnn_path: str | None = None,
    type_path: str | None = None,
    graph_extra: tuple[str, ...] | None = None,
    graph_dir: str | None = None,
    mention_model_dir: str | None = None,
    mention_encoder: str | None = None,
    **settings,
):
    """Build an ``lince_core.Engine`` over the current snapshot of ``kb.index`` and ``kb.graph``.

    A delta (index overlay, CSR additions and tombstones) is folded into flat arrays first
    (``MemIndex.merged``, ``GraphVersion.csr_arrays``): the engine reads the same buffers with or
    without one. Rows a ``refresh`` delta published (``patches.apply_patch``) reach the engine
    the same way: dense, FastRP, GNN, fine-type and PageRank overlays are folded, coarse types and
    in-degree are read from ``kb``. ``VersionedEngine`` rebuilds it when the KB version or overlay changes.

    Keyword settings go to the engine (prior_k, common_entities, heuristic_expansion,
    threshold_trigram, search_limit, fuzzy_kind, coref*, and with the dense stage dense_k, dense_pool,
    dense_pop, dense_gate, context_chars). The dense stage is on when ``dense_path`` (a
    ``DenseIndex`` directory) and ``model_dir`` (the local model2vec directory, e.g.
    ``data/raw/models/potion-base-8M``) are given.
    With ``model_path`` (the stage-2 ranker .cbm; JSON export made on demand) the engine also runs
    ``annotate`` (ranker, graph_mode="fast"): it then needs ``prune_k`` / ``max_out_degree`` settings,
    optionally ``prune_model_path`` (stage 1) and ``kge_path`` (FastRP directory), and
    ``team_path`` (directory with ``flags.npy``) defaults to the ranker card's setting when omitted.
    Pass ``None`` to request no team flags. ``doc_context``, ``gnn_path``, ``type_path``, ``graph_extra``
    and ``graph_dir`` also default to the ranker card's settings. The card's ``features`` list sets
    both models' feature order. The GNN tower and the typer encode with ``mention_model_dir``
    (default ``model_dir``), the model named ``mention_encoder`` (default: the dense card's model);
    their cards must name the same encoder.
    """
    import lince_core

    ranker_card = (
        json.loads(Path(model_path + ".json").read_text()) if model_path is not None else {}
    )
    card_set = ranker_card.get("settings", {})
    if card_set.get("prune_max") is not None:
        raise ValueError("adaptive pruning (prune_max) runs in Python only")
    resolved_team_path = (
        card_set.get("team_path") if isinstance(team_path, _TeamPathDefault) else team_path
    )
    check_team_rule(ranker_card, resolved_team_path)

    idx = kb.index
    if idx is None:
        raise ValueError("load the index first (kb.load_index())")
    g = kb.graph
    idx = folded.merged_index(kb, idx)
    arrays = {
        name: np.ascontiguousarray(getattr(idx, name), dtype=dt)
        for name, dt in _INDEX_DTYPES.items()
    }
    for name in ("l_text", "uri"):
        arrays[f"{name}_offsets"], arrays[f"{name}_data"] = _arrow_utf8(getattr(idx, name))
    arrays["in_degree"] = np.ascontiguousarray(kb.in_degree(), dtype=np.int64)
    if dense_path is not None:
        if model_dir is None:
            raise ValueError("model_dir (local model2vec directory) is required with dense_path")
        dense = solid_dense(dense_path)
        arrays["dense_vectors"] = np.ascontiguousarray(dense.vectors, dtype=np.float16)
        arrays["dense_has"] = np.ascontiguousarray(dense.has, dtype=np.bool_)
        settings["model_dir"] = str(model_dir)
    if model_path is not None:
        # the card's feature list fixes the column order; the engine refuses names it cannot compute
        settings["ranker_features"] = list(ranker_card["features"])
        settings["feature_groups"] = {n: list(g.columns) for n, g in registry.LEAVES.items()}
        if prune_model_path is not None:
            prune_card = json.loads(Path(prune_model_path + ".json").read_text())
            settings["prune_features"] = list(prune_card["features"])
        dc = card_set.get("doc_context", False) if doc_context is None else doc_context
        settings["doc_context"] = bool(dc)
        given = {"gnn_path": gnn_path, "type_path": type_path}
        given |= {"graph_extra": graph_extra, "graph_dir": graph_dir}
        mention = (mention_model_dir or model_dir, mention_encoder, model_dir, dense_path)
        _add_extras(kb, arrays, settings, card_set, given, mention, team_path=resolved_team_path)
        arrays["indptr"], arrays["indices"] = folded.csr_arrays(kb, g)
        arrays["coarse_types"] = np.ascontiguousarray(kb.coarse_types(), dtype=np.int8)
        if kge_path is not None:
            arrays["kge_vectors"] = np.ascontiguousarray(
                solid_dense(kge_path).vectors, dtype=np.float16
            )
    with ExitStack() as exports:
        _export_models(exports, settings, model_path, prune_model_path)
        return lince_core.Engine(arrays, **settings)


def _export_models(exports: ExitStack, settings: dict, model_path, prune_model_path) -> None:
    """The JSON exports the engine loads; it reads the prune model only with a ranker."""
    pair = settings.pop("coref_model_path", None)
    for key, path in (("pair_json", pair), ("ranker_json", model_path)):
        if path is not None:
            settings[key] = exports.enter_context(model_json(path))
    if model_path is not None and prune_model_path is not None:
        settings["prune_json"] = exports.enter_context(model_json(prune_model_path))


def _add_extras(
    kb: KnowledgeBase,
    arrays: dict,
    settings: dict,
    card_set: dict,
    given: dict,
    mention: tuple[str | None, str | None, str | None, str | None],
    *,
    team_path: str | None,
) -> None:
    """Arrays and settings of the optional groups; a setting not ``given`` comes from the ranker card.

    ``mention`` is (mention_model_dir, mention_encoder, model_dir, dense_path)."""
    extra: dict[str, Any] = {k: v if v is not None else card_set.get(k) for k, v in given.items()}
    extra["graph_extra"] = tuple(extra["graph_extra"] or ())
    if team_path is not None:
        arrays["team_flags"] = patches.team_flags(team_path)
        if arrays["team_flags"].dtype != np.uint8 or arrays["team_flags"].ndim != 1:
            raise ValueError("team flags must be a 1-d uint8 array")
    for group, path in (("gnn", extra["gnn_path"]), ("types", extra["type_path"])):
        if path and not Path(path).is_dir():
            raise ValueError(f"the ranker card's {group} artefact {path} is missing")
    mention_dir, name, model_dir, dense_path = mention
    if name is None and dense_path and mention_dir == model_dir:
        name = solid_dense(dense_path).card.get("model")
    for key, art in (("gnn_window", "gnn_path"), ("type_window", "type_path")):
        if extra[art]:
            card = _encoder_card(key, extra[art])
            _check_encoder(extra[art], key, card, name)
            settings[key] = card.get("window", 150)
    arrays.update(_extra_arrays(kb, **extra))
    if mention_dir is not None:
        settings["mention_model_dir"] = str(mention_dir)
    for key in ("ppr_iters", "ppr_alpha"):
        if key in card_set and key not in settings:
            settings[key] = card_set[key]


def _encoder_card(kind: str, path: str) -> dict:
    """Card of the model that encodes mentions: the GNN directory's, or its ``typer`` subdirectory's."""
    root = Path(path) / "typer" if kind == "type_window" else Path(path)
    return json.loads((root / "card.json").read_text())


def _check_encoder(path: str, kind: str, card: dict, name: str | None) -> None:
    """The artefact's mention encoder (as Python resolves it) must be the engine's mention model."""
    if kind == "type_window":
        if "encoder" not in card:
            raise ValueError(f"{path}/typer/card.json names no encoder")
        enc = card["encoder"]
    else:
        enc = card.get("encoder", GNN_DEFAULT_ENCODER)
    if name is None:
        raise ValueError(f"{path} needs the mention model's name (mention_encoder) to check {enc}")
    if enc != name:
        raise ValueError(f"{path} encodes mentions with {enc}, the engine's model is {name}")


_TYPES_FOLD: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _check_type_ids(ids: np.ndarray, k: int, where: str) -> None:
    if len(ids) and (int(ids.min()) < 0 or int(ids.max()) >= k):
        raise ValueError(f"{where}: type ids outside the typer's {k} types")


def _types_csr(index, k: int) -> tuple[np.ndarray, np.ndarray]:
    """``TypeIndex`` CSR with the rows a refresh patched spliced in, ids checked against ``k``.

    Folded once per ``overrides`` dict (``TypeIndex.patch`` replaces it): only the patched rows are
    visited; the base is copied in blocks between them."""
    over = index.overrides
    got = _TYPES_FOLD.get(index)
    if got is not None and got[0] is over and got[1] == k:
        return got[2]
    if k > np.iinfo(np.int16).max:
        raise ValueError(f"the engine reads type ids as int16; the typer has {k} types")
    indptr, indices = np.asarray(index.indptr, dtype=np.int64), np.asarray(index.indices)
    _check_type_ids(indices, k, "type index")
    if over:
        ids = np.array(sorted(over), dtype=np.int64)
        rows = [np.asarray(over[int(i)], dtype=np.int64) for i in ids]
        for i, r in zip(ids, rows, strict=True):
            _check_type_ids(r, k, f"patched type row {int(i)}")
        n_old = len(indptr) - 1
        n = max(n_old, int(ids[-1]) + 1)
        lens = np.zeros(n, dtype=np.int64)
        lens[:n_old] = np.diff(indptr)
        lens[ids] = [len(r) for r in rows]
        new_ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(lens, out=new_ptr[1:])
        pieces, prev = [], 0
        for i, r in zip(ids, rows, strict=True):
            lo, hi = min(prev, n_old), min(int(i), n_old)
            pieces += [indices[indptr[lo] : indptr[hi]], r.astype(indices.dtype)]
            prev = int(i) + 1
        pieces.append(indices[indptr[min(prev, n_old)] : indptr[n_old]])
        indptr, indices = new_ptr, np.concatenate(pieces)
    out = (indptr, np.ascontiguousarray(indices, dtype=np.int16))
    _TYPES_FOLD[index] = (over, k, out)
    return out


def _extra_arrays(
    kb: KnowledgeBase,
    gnn_path: str | None,
    type_path: str | None,
    graph_extra: tuple[str, ...],
    graph_dir: str | None,
) -> dict[str, np.ndarray]:
    """Engine arrays of the ``pagerank``, ``ppr``, ``gnn`` and ``types`` groups, overlays folded."""
    out: dict[str, np.ndarray] = {}
    unknown = set(graph_extra) - {"pr", "ppr"}
    if unknown:
        raise ValueError(f"graph_extra {sorted(unknown)} is not computed by the engine")
    if graph_extra:
        if not graph_dir or not Path(graph_dir).is_dir():
            raise ValueError(f"graph_extra needs graph_dir (got {graph_dir!r})")
        from lince.artefacts.patches import solid_pagerank
        from lince.graph.signals import GraphAux

        aux = GraphAux.load(graph_dir, kb.fingerprint())
        out["rev_indptr"] = np.ascontiguousarray(aux.rev_indptr, dtype=np.int64)
        if "pr" in graph_extra:
            pr = solid_pagerank(aux.pagerank, graph_dir)
            out["pagerank"] = np.ascontiguousarray(pr, dtype=np.float32)
        if "ppr" in graph_extra:
            out["rev_indices"] = np.ascontiguousarray(aux.rev_indices, dtype=np.int32)
    if gnn_path:
        from lince.artefacts.patches import solid_gnn

        gi = solid_gnn(gnn_path)
        out["gnn_vectors"] = np.ascontiguousarray(gi.vectors, dtype=np.float16)
        out["gnn_has"] = np.ascontiguousarray(gi.has, dtype=np.bool_)
        for k in ("w1", "b1", "w2", "b2"):
            out[f"gnn_{k}"] = np.ascontiguousarray(gi.tower[k], dtype=np.float32)
    if type_path:
        from lince.artefacts.types import MentionTyper, TypeIndex

        typer = MentionTyper.load(Path(type_path) / "typer")
        for k in ("w1", "b1", "w2", "b2"):
            out[f"typer_{k}"] = np.ascontiguousarray(getattr(typer, k), dtype=np.float32)
        k = typer.w2.shape[1]
        out["type_indptr"], out["type_indices"] = _types_csr(TypeIndex.shared(type_path), k)
    return out


def annotate_args(doc) -> tuple[str, list[tuple[int, int, str | None]]]:
    """Arguments of ``Engine.annotate`` for a ``Document``."""
    return doc.text, [(m.start, m.end, m.tag) for m in doc.mentions]


class VersionedEngine:
    """One engine snapshot per KB version, swapped by reference when ``kb`` publishes a new one.

    ``get()`` costs a few attribute reads and comparisons while nothing changed; a changed graph or
    index object, or refreshed artefact rows (``patches.generation()``), trigger one rebuild (the
    old engine stays valid for requests that already hold it). The writer publishes the graph
    before its refresh computes the rows, so an engine built in between is replaced on the next
    call. Builds are single-flight: concurrent callers that see a stale state wait for one build.
    ``build(kb)`` gets ``kb`` pinned to the graph and index the snapshot reports
    (``KnowledgeBase.pinned``), so a delta published during a build cannot mix in.
    ``lazy=True`` defers the first build to the first ``get()``.
    """

    def __init__(self, kb: KnowledgeBase, build=None, lazy: bool = False):
        self.kb = kb
        self._build = build or make_engine
        self._lock = threading.Lock()
        self._state = None if lazy else self._make()

    def _make(self):
        pinned, gen = self.kb.pinned(), patches.generation()
        return (pinned.graph, pinned.index, gen, self._build(pinned))

    def _stale(self, state) -> bool:
        g, idx, gen, _ = state
        now = self.kb._state
        return g is not now[0] or idx is not now[1] or gen != patches.generation()

    def get(self):
        return self.snapshot()[1]

    def snapshot(self) -> tuple[int, Any]:
        """``(kb version, engine)`` of one consistent state."""
        self.kb.refresh()
        state = self._state
        if state is None or self._stale(state):
            with self._lock:
                state = self._state
                if state is None or self._stale(state):
                    state = self._state = self._make()
        return state[0].version, state[3]
