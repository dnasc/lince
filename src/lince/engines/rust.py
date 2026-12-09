"""Glue between ``KnowledgeBase``/``MemIndex`` and the Rust ``lince_core.Engine``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from lince.artefacts import patches
from lince.artefacts.patches import solid_dense
from lince.kb.store import KnowledgeBase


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


def model_json(model_path: str) -> str:
    """CatBoost JSON export next to the .cbm (``<name>.model.json``), written on first use."""
    from pathlib import Path

    src = Path(model_path)
    out = src.with_suffix(".model.json")
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        from catboost import CatBoost

        cb = CatBoost()
        cb.load_model(str(src))
        tmp = out.with_suffix(".tmp")
        cb.save_model(str(tmp), format="json")
        tmp.replace(out)
    return str(out)


def make_engine(
    kb: KnowledgeBase,
    dense_path: str | None = None,
    model_dir: str | None = None,
    kge_path: str | None = None,
    model_path: str | None = None,
    prune_model_path: str | None = None,
    team_path: str | None = None,
    doc_context: bool | None = None,
    **settings,
):
    """Build an ``lince_core.Engine`` over the current snapshot of ``kb.index`` and ``kb.graph``.

    A delta (index overlay, CSR additions and tombstones) is folded into flat arrays first
    (``MemIndex.merged``, ``GraphVersion.csr_arrays``): the engine reads the same buffers with or
    without one. Rows a ``refresh`` delta published (``patches.apply_patch``) reach the engine
    the same way: dense and FastRP overlays are folded by ``solid_dense``, coarse types and
    in-degree are read from ``kb``. GNN, fine types and PageRank are not engine inputs (the caller
    refuses ``gnn_path``, ``type_path`` and ``graph_extra``). ``VersionedEngine`` rebuilds it when
    the KB version or the overlay changes.

    Keyword settings go to the engine (prior_k, common_entities, heuristic_expansion,
    threshold_trigram, search_limit, fuzzy_kind, and with the dense stage dense_k, dense_pool,
    dense_pop, dense_gate, context_chars). The dense stage is on when ``dense_path`` (a
    ``DenseIndex`` directory) and ``model_dir`` (the local model2vec directory, e.g.
    ``data/raw/models/potion-base-8M``) are given.
    With ``model_path`` (the stage-2 ranker .cbm; JSON export made on demand) the engine also runs
    ``annotate`` (ranker, graph_mode="fast"): it then needs ``prune_k`` / ``max_out_degree`` settings,
    optionally ``prune_model_path`` (stage 1) and ``kge_path`` (FastRP directory), and
    ``team_path`` (directory with ``flags.npy``) and ``doc_context`` default to the ranker card's settings; the
    feature order of both models is the card's ``features`` list.
    """
    import lince_core

    idx = kb.index
    if idx is None:
        raise ValueError("load the index first (kb.load_index())")
    g = kb.graph
    idx = idx.merged()
    dtypes = {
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
    arrays = {
        name: np.ascontiguousarray(getattr(idx, name), dtype=dt) for name, dt in dtypes.items()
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
        cards = {}
        for key, path in (("ranker", model_path), ("prune", prune_model_path)):
            if path is not None:
                cards[key] = json.loads(Path(path + ".json").read_text())
        # the card's feature list fixes the column order; the engine refuses names it cannot compute
        settings["ranker_features"] = list(cards["ranker"]["features"])
        if "prune" in cards:
            settings["prune_features"] = list(cards["prune"]["features"])
        card_set = cards["ranker"].get("settings", {})
        if team_path is None:
            team_path = card_set.get("team_path")
        if doc_context is None:
            doc_context = bool(card_set.get("doc_context", False))
        if team_path is not None:
            arrays["team_flags"] = np.load(Path(team_path) / "flags.npy", mmap_mode="r")
            if arrays["team_flags"].dtype != np.uint8 or arrays["team_flags"].ndim != 1:
                raise ValueError("team flags must be a 1-d uint8 array")
        settings["doc_context"] = bool(doc_context)
        arrays["indptr"], arrays["indices"] = g.csr_arrays()
        arrays["coarse_types"] = np.ascontiguousarray(kb.coarse_types(), dtype=np.int8)
        if kge_path is not None:
            arrays["kge_vectors"] = np.ascontiguousarray(
                solid_dense(kge_path).vectors, dtype=np.float16
            )
        settings["ranker_json"] = model_json(model_path)
        if prune_model_path is not None:
            settings["prune_json"] = model_json(prune_model_path)
    return lince_core.Engine(arrays, **settings)


def annotate_args(doc) -> tuple[str, list[tuple[int, int, str | None]]]:
    """Arguments of ``Engine.annotate`` for a ``Document``."""
    return doc.text, [(m.start, m.end, m.tag) for m in doc.mentions]


class VersionedEngine:
    """One engine snapshot per KB version, swapped by reference when ``kb`` publishes a new one.

    ``get()`` costs a few attribute reads and comparisons while nothing changed; a changed graph or
    index object, or refreshed artefact rows (``patches.generation()``), trigger one rebuild (the
    old engine stays valid for requests that already hold it). The writer publishes the graph
    before its refresh computes the rows, so an engine built in between is replaced on the next
    call. Concurrent callers may both rebuild; the last swap wins and both results are correct for
    the version they saw.
    """

    def __init__(self, kb: KnowledgeBase, build=None):
        self.kb = kb
        self._build = build or (lambda: make_engine(kb))
        self._state = self._make()

    def _make(self):
        g, idx, gen = self.kb.graph, self.kb.index, patches.generation()
        return (g, idx, gen, self._build())

    def get(self):
        kb = self.kb
        kb.refresh()
        g, idx, gen, eng = self._state
        if g is not kb.graph or idx is not kb.index or gen != patches.generation():
            self._state = (g, idx, gen, eng) = self._make()
        return eng
