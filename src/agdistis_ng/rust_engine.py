"""Glue between ``KnowledgeBase``/``MemIndex`` and the Rust ``agdistis_core.Engine``."""

from __future__ import annotations

import numpy as np
import pyarrow as pa

from .kb import KnowledgeBase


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
    offsets = np.frombuffer(off, dtype=odt)[arr.offset:arr.offset + len(arr) + 1]
    return offsets, (np.frombuffer(data, dtype=np.uint8) if data is not None else np.empty(0, np.uint8))


def make_engine(kb: KnowledgeBase, dense_path: str | None = None, model_dir: str | None = None, **settings):
    """Build an ``agdistis_core.Engine`` over the base snapshot of ``kb.index``.

    Keyword settings go to the engine (prior_k, common_entities, heuristic_expansion,
    threshold_trigram, search_limit, fuzzy_kind, and with the dense stage dense_k, dense_pool,
    dense_pop, dense_gate, context_chars). The dense stage is on when ``dense_path`` (a
    ``DenseIndex`` directory) and ``model_dir`` (the local model2vec directory, e.g.
    ``data/raw/models/potion-base-8M``) are given. Raises ``ValueError`` when the index has an
    overlay (deltas): callers must then fall back to the Python path.
    """
    import agdistis_core

    idx = kb.index
    if idx is None:
        raise ValueError("load the index first (kb.load_index())")
    ov = idx.overlay
    if ov.labels or ov.removed or ov.facts or ov.uris:
        raise ValueError("MemIndex overlay is not empty: the Rust engine handles the base snapshot only")
    dtypes = {
        "key_hash": np.uint64, "key_lid": np.int32, "l_entity": np.int32, "l_kind": np.int8, "l_len": np.int32,
        "tok_hash": np.uint64, "tok_ptr": np.int64, "tok_lid": np.int32, "redirect_to": np.int32,
        "is_disamb": np.bool_, "type_flag": np.int8, "pem_hash": np.uint64, "pem_entity": np.int32,
        "pem_p": np.float64,
    }
    arrays = {name: np.ascontiguousarray(getattr(idx, name), dtype=dt) for name, dt in dtypes.items()}
    for name in ("l_text", "uri"):
        arrays[f"{name}_offsets"], arrays[f"{name}_data"] = _arrow_utf8(getattr(idx, name))
    arrays["in_degree"] = np.ascontiguousarray(kb.in_degree(), dtype=np.int64)
    if dense_path is not None:
        if model_dir is None:
            raise ValueError("model_dir (local model2vec directory) is required with dense_path")
        from .dense import DenseIndex

        dense = DenseIndex.load(dense_path)
        arrays["dense_vectors"] = np.ascontiguousarray(dense.vectors, dtype=np.float16)
        arrays["dense_has"] = np.ascontiguousarray(dense.has, dtype=np.bool_)
        settings["model_dir"] = str(model_dir)
    return agdistis_core.Engine(arrays, **settings)
