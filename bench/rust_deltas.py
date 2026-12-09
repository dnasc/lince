"""Rust engine before/after a KB delta: docs/s and the cost of picking up a new version.

Toy KG (examples/toy_kg) with the repo's delta file, then a synthetic KB of --entities entities to
time the rebuild parts (index merge, CSR patch, in-degree, Engine construction) at a size where
they are visible, then the fold of refreshed artefact rows (``PatchedRows``) into the arrays the engine
reads, at Wikidata5M size. Run: uv run python bench/rust_deltas.py [--entities 200000] [--rows-dim 64]
"""

import argparse
import random
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def t(fn, *a, n=1):
    best = 1e9
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn(*a)
        best = min(best, time.perf_counter() - t0)
    return out, best


def toy(tmp: Path):
    from tests.test_annotate import TEST, TOY, quiet, toy_project

    from lince.corpus.format import read_corpus
    from lince.engines.annotate import make_rust_engine
    from lince.engines.rust import VersionedEngine, annotate_args

    proj = toy_project(tmp / "toy", no_dense=True)
    kb = proj.kb(read_only=False)
    settings = proj.settings("fast")
    docs = read_corpus(TEST) * 20
    args = [annotate_args(d) for d in docs]
    ve = VersionedEngine(kb, lambda: make_rust_engine(proj, kb, settings, None))

    def rate():
        eng = ve.get()
        eng.annotate_batch(args[:50], 1)
        _, dt = t(eng.annotate_batch, args, 1, n=3)
        return len(args) / dt

    print(f"toy before delta: {rate():.0f} docs/s (1 thread, {len(args)} docs)")
    _, dt = t(ve.get, n=200)
    print(f"toy get() with nothing changed: {dt * 1e6:.1f} us")
    kb.apply_delta([str(TOY / "kg" / "delta.nt")], [], "bench")
    proj.refresh(kb, log=quiet)
    _, dt = t(ve.get)
    print(f"toy pickup of the new version (full engine rebuild): {dt * 1e3:.1f} ms")
    print(f"toy after delta: {rate():.0f} docs/s")
    from tests.test_incremental_refresh import DELTA

    (tmp / "refresh.nt").write_text(DELTA, encoding="utf-8")
    kb.apply_delta([tmp / "refresh.nt"], refresher=proj.refresher())
    _, dt = t(ve.get)
    print(f"toy pickup of a refresh delta (rows folded, engine rebuilt): {dt * 1e3:.1f} ms")
    kb.close()


def refreshed_rows(n: int, dim: int, sizes=(1000, 20000)):
    """Fold of a refresh patch into one contiguous array: per-row gather (before) vs block copy."""
    import tracemalloc

    import numpy as np

    from lince.artefacts.patches import PatchedRows

    base = np.ones((n, dim), dtype=np.float16)
    print(f"refreshed rows over {n} x {dim} float16 ({base.nbytes / 2**20:.0f} MiB):")
    for size in sizes:
        ids = np.concatenate([np.arange(0, n, n // size)[: size // 2], np.arange(n, n + size // 2)])
        pr = PatchedRows(base, ids, np.zeros((len(ids), dim), np.float16), n + size // 2 + 1)
        gather = lambda p=pr: p[np.arange(p.n)]  # noqa: E731
        for name, fn in (("per-row gather", gather), ("block copy", pr.materialize)):
            _, dt = t(fn)
            tracemalloc.start()
            fn()
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            print(f"  {size} rows, {name}: {dt * 1e3:.0f} ms, peak extra {peak / 2**20:.0f} MiB")


def synthetic(tmp: Path, n: int):
    from tests.test_kb import ALT as ALT_P
    from tests.test_kb import LABEL as LABEL_P
    from tests.test_kb import O, R, nt

    from lince.engines.rust import make_engine
    from lince.kb.store import KnowledgeBase

    rng = random.Random(0)
    words = [f"w{i}" for i in range(5000)]
    tr = []
    for i in range(n):
        e = R + f"E{i}"
        tr.append((e, LABEL_P, "@" + " ".join(rng.choices(words, k=rng.randint(1, 3)))))
        tr.append((e, ALT_P, "@" + rng.choice(words)))
        for _ in range(4):
            tr.append((e, O + "rel", R + f"E{rng.randrange(n)}"))
    (tmp / "b.nt").write_text(nt(tr), encoding="utf-8")
    kb = KnowledgeBase(tmp / "kb.duckdb")
    kb.ingest([tmp / "b.nt"])
    kb.load_index(cache=None)
    _, dt = t(make_engine, kb)
    print(
        f"synthetic {n} entities, {len(kb.index.l_entity)} labels: base make_engine {dt * 1e3:.0f} ms"
    )
    for size in (10, 1000, 20000):
        add = [
            (R + f"N{size}_{i}", LABEL_P, "@" + " ".join(rng.choices(words, k=2)))
            for i in range(size)
        ]
        add += [(R + f"N{size}_{i}", O + "rel", R + f"E{rng.randrange(n)}") for i in range(size)]
        rem = rng.sample([x for x in tr if x[1] == O + "rel"], size)
        (tmp / "a.nt").write_text(nt(add), encoding="utf-8")
        (tmp / "r.nt").write_text(nt(rem), encoding="utf-8")
        kb.apply_delta([tmp / "a.nt"], [tmp / "r.nt"], "bench")
        _, dm = t(kb.index.merged)
        _, dg = t(kb.graph.csr_arrays)
        kb._deg_version = None
        _, dd = t(kb.in_degree)
        _, de = t(make_engine, kb)
        print(
            f"  delta of {size} entities (v{kb.version}): merge index {dm * 1e3:.0f} ms, "
            f"patch CSR {dg * 1e3:.0f} ms, in-degree {dd * 1e3:.0f} ms, whole make_engine {de * 1e3:.0f} ms"
        )
    kb.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--entities", type=int, default=200_000)
    ap.add_argument("--skip-toy", action="store_true")
    ap.add_argument("--rows-entities", type=int, default=4_818_000)  # Wikidata5M entities
    ap.add_argument("--rows-dim", type=int, default=64)  # FastRP; 256 is the potion dense index
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as d:
        if not a.skip_toy:
            toy(Path(d))
        synthetic(Path(d), a.entities)
    refreshed_rows(a.rows_entities, a.rows_dim)
