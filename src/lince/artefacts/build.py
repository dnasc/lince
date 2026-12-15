"""Importable builders for the derived artefacts of a knowledge base.

Each function takes an open ``KnowledgeBase`` (or its CSR cache) and writes one artefact plus a
``card.json`` with the parameters and KB fingerprint. They work with arbitrary entity namespaces.
The optional team flags use an English description rule. Standalone build scripts and
``project/builder.py`` call the same builders.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from lince.core.text import sql_str
from lince.kb.store import KnowledgeBase
from lince.kb.versions import atomic_write


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sha256_file(path: str | Path, limit: int = 1 << 30) -> str:
    """sha256 of the first ``limit`` bytes (1 GiB by default)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
            limit -= len(chunk)
            if limit <= 0:
                break
    return h.hexdigest()


# ----- descriptions ---------------------------------------------------------------------------
def _merged_descriptions_sql(kb: KnowledgeBase, descriptions: str | Path | None, key: str) -> str:
    """CTEs defining ``merged(id, text)``: the base parquet, overridden by the KB's ``descriptions`` table.

    Descriptions that arrived in deltas live in that table; a NULL text there removes the
    entity's description."""
    prefix = "" if key == "uri" else kb.config.node_type
    has_overlay = (
        kb.con.cursor()
        .execute("SELECT count(*) FROM duckdb_tables() WHERE table_name = 'descriptions'")
        .fetchall()[0][0]
    )
    none = "SELECT NULL::INTEGER AS id, NULL::VARCHAR AS text WHERE FALSE"
    base = (
        f"""SELECT e.id, d.text FROM read_parquet({sql_str(Path(descriptions).as_posix())}) d
            JOIN entities e ON e.uri = {sql_str(prefix)} || d.{key}"""  # noqa: S608 (constants and sql_str literals)
        if descriptions is not None
        else none
    )
    overlay = (
        """SELECT entity AS id, text FROM (
             SELECT entity, text, row_number() OVER (
               PARTITION BY entity ORDER BY version DESC, text IS NULL) r FROM descriptions
           ) WHERE r = 1"""
        if has_overlay
        else none
    )
    return f"""ov AS ({overlay}), base AS ({base}),
        merged AS (SELECT coalesce(ov.id, base.id) AS id,
                          CASE WHEN ov.id IS NOT NULL THEN ov.text ELSE base.text END AS text
                   FROM base FULL JOIN ov ON ov.id = base.id)"""  # noqa: S608 (constants and sql_str literals)


def description_rows(
    kb: KnowledgeBase, descriptions: str | Path | None, key: str = "uri", ids=None
):
    """Arrow table (id, text): "<main label>: <description>" per described entity, by id.

    ``descriptions`` is the base parquet (``text`` and ``key`` columns); descriptions that arrived
    in deltas override it. ``ids`` limits the rows to those entities."""
    cur = kb.con.cursor()
    want = "TRUE"
    if ids is not None:
        cur.execute(
            "CREATE OR REPLACE TEMP TABLE _want AS SELECT unnest(?::INTEGER[]) AS id",
            [[int(i) for i in ids]],
        )
        want = "m.id IN (SELECT id FROM _want)"
    return cur.sql(f"""
        WITH main AS (SELECT entity, arg_min(label, length(label)) AS label
                      FROM labels WHERE kind = 0 GROUP BY entity),
        {_merged_descriptions_sql(kb, descriptions, key)}
        SELECT m.id, coalesce(l.label || ': ', '') || m.text AS text
        FROM merged m LEFT JOIN main l ON l.entity = m.id
        WHERE m.text IS NOT NULL AND length(trim(m.text)) > 0 AND {want}
        ORDER BY m.id""").to_arrow_table()  # noqa: S608 (constants and sql_str literals)


def fold_descriptions(kb: KnowledgeBase, descriptions: str | Path) -> int:
    """Write base parquet + delta descriptions back to ``descriptions`` (uri, text); empties the overlay."""
    import pyarrow.parquet as pq

    base = descriptions if Path(descriptions).exists() else None
    cur = kb.con.cursor()
    tbl = cur.sql(f"""
        WITH {_merged_descriptions_sql(kb, base, "uri")}
        SELECT e.uri AS uri, m.text AS text FROM merged m JOIN entities e ON e.id = m.id
        WHERE m.text IS NOT NULL AND length(trim(m.text)) > 0 ORDER BY e.id""").to_arrow_table()  # noqa: S608 (constants and sql_str literals)
    tmp = Path(str(descriptions) + ".tmp")
    pq.write_table(tbl, str(tmp))
    tmp.replace(descriptions)
    cur.execute("DELETE FROM descriptions")
    return tbl.num_rows


def has_descriptions(kb: KnowledgeBase, descriptions: str | Path | None) -> bool:
    return bool(
        kb.con.cursor()
        .execute(
            f"""WITH {_merged_descriptions_sql(kb, descriptions, "uri")}
            SELECT 1 FROM merged WHERE length(trim(text)) > 0 LIMIT 1"""  # noqa: S608 (constant SQL and escaped paths)
        )
        .fetchone()
    )


_TEAM_SPORT = (
    "football|soccer|cricket|rugby|baseball|basketball|hockey|handball|volleyball|polo|futsal|"
    "lacrosse|netball|hurling|gaelic|curling"
)
TEAM_PATTERN = (
    rf"(({_TEAM_SPORT})[a-z ,\-]{{0,40}}(team|club|franchise|squad))|"
    r"((national|professional|amateur)[a-z ,\-]{0,30}(team|franchise))|(sports? (team|club))"
)


def team_ids(
    kb: KnowledgeBase,
    descriptions: str | Path | None,
    key: str = "uri",
    ids: Sequence[int] | None = None,
) -> np.ndarray:
    """IDs whose merged description matches the sports-team rule."""
    matches = (
        kb.con.cursor()
        .execute(
            f"""WITH {_merged_descriptions_sql(kb, descriptions, key)}
        SELECT DISTINCT id FROM merged
        WHERE regexp_matches(lower(left(text, 200)), ?)
          AND (?::INTEGER[] IS NULL OR id IN (SELECT unnest(?::INTEGER[])))""",  # noqa: S608 (constant SQL and escaped paths)
            [TEAM_PATTERN, ids, ids],
        )
        .fetchnumpy()["id"]
    )
    return np.asarray(matches, dtype=np.int64)


def write_team_flags(out: Path, flags: np.ndarray, card: dict) -> dict:
    path = out / "flags.npy"
    temp = out / "flags.npy.tmp"
    with temp.open("wb") as f:
        np.save(f, flags)
    temp.replace(path)
    stored = {**card, "teams": int(flags.sum()), "rows": len(flags)}
    atomic_write(out / "card.json", json.dumps(stored, indent=1))
    return stored


def build_team_flags(
    kb: KnowledgeBase, descriptions: str | Path | None, out: Path, key: str = "uri"
) -> dict:
    from lince.artefacts.patches import invalidate_team

    start = time.perf_counter()
    flags = np.zeros(kb.n_entities() + 1, dtype=np.uint8)
    flags[team_ids(kb, descriptions, key)] = 1
    out.mkdir(parents=True, exist_ok=True)
    card = {
        "rule": TEAM_PATTERN,
        "text": "lower(first 200 chars of description)",
        "kb": {"path": kb.path, "fingerprint": kb.fingerprint()},
        "seconds": round(time.perf_counter() - start, 1),
        "created": _now(),
    }
    stored = write_team_flags(out, flags, card)
    invalidate_team(out)
    return stored


# ----- dense description vectors --------------------------------------------------------------
def build_dense(
    kb: KnowledgeBase,
    descriptions: str | Path,
    out: str | Path,
    model: str = "minishlab/potion-base-8M",
    key: str = "qid",
    batch: int = 4096,
    device: str | None = None,
    max_seq: int = 128,
    fp16: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict:
    """Encode "<main label>: <description>" for every described entity into ``<out>/vectors.npy``.

    ``descriptions`` is a parquet file with ``text`` and either ``qid`` (appended to
    ``kb.config.node_type``, Wikidata5M style) or ``uri`` (full entity URIs): ``key`` names the column.
    Writes vectors.npy (float16, row = entity id), has.npy and card.json.
    """
    from lince.index.dense import Encoder

    log = log or (lambda _m: None)
    t0 = time.time()
    n, fp = kb.n_entities(), kb.fingerprint()
    rows = description_rows(kb, descriptions, key)
    ids = rows["id"].to_numpy()
    texts = rows["text"].to_pylist()
    log(f"{len(ids):,} descriptions for {n:,} entities, query {time.time() - t0:.0f}s")

    enc = Encoder(model, device=device, max_seq=max_seq, fp16=fp16)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    vec = np.lib.format.open_memmap(
        out / "vectors.npy.tmp", mode="w+", dtype=np.float16, shape=(n + 1, enc.dim)
    )
    t1 = time.time()
    for lo in range(0, len(ids), batch):
        hi = min(lo + batch, len(ids))
        vec[ids[lo:hi]] = enc.encode(texts[lo:hi], batch_size=min(batch, 512)).astype(np.float16)
        if (lo // batch) % 50 == 0:
            rate = hi / max(1e-9, time.time() - t1)
            log(f"  {hi:,}/{len(ids):,}  {rate:,.0f}/s  eta {(len(ids) - hi) / rate / 60:.1f} min")
    vec.flush()
    del vec
    (out / "vectors.npy.tmp").rename(out / "vectors.npy")
    has = np.zeros(n + 1, dtype=bool)
    has[ids] = True
    np.save(out / "has.npy", has)
    card = {
        "model": model,
        "dim": enc.dim,
        "max_seq": max_seq,
        "fp16_offline": fp16,
        "rows": n + 1,
        "with_description": len(ids),
        "text": "<shortest main label>: <description, first ~400 chars>",
        "descriptions": {"path": str(descriptions), "sha256_first_GiB": sha256_file(descriptions)},
        "kb": {"path": kb.path, "fingerprint": fp},
        "encode_seconds": round(time.time() - t1, 1),
        "created": _now(),
    }
    (out / "card.json").write_text(json.dumps(card, indent=1))
    return card


# ----- FastRP graph embeddings ----------------------------------------------------------------
def row_normalise(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def build_fastrp(
    kb: KnowledgeBase,
    out: str | Path,
    dim: int = 128,
    weights: Sequence[float] = (1, 1, 0.5),
    beta: float = -0.5,
    seed: int = 0,
    log: Callable[[str], None] | None = None,
) -> dict:
    """FastRP (Chen et al., 2019) from the KB's CSR graph. See ``scripts/build_fastrp.py``."""
    log = log or (lambda _m: None)
    t0 = time.time()
    a = kb.graph.to_csr().astype(np.float32)
    fp = kb.fingerprint()
    n = a.shape[0]
    a = ((a + a.T) > 0).astype(np.float32).tocsr()  # undirected, unweighted
    deg = np.asarray(a.sum(axis=1)).ravel()
    p = sp.diags(1.0 / np.maximum(deg, 1)).astype(np.float32) @ a  # random-walk transition
    rng = np.random.default_rng(seed)
    r = rng.choice(
        np.array([-1.0, 0.0, 1.0], dtype=np.float32), size=(n, dim), p=[1 / 6, 2 / 3, 1 / 6]
    )
    r *= np.power(np.maximum(deg, 1), beta, dtype=np.float32)[:, None]
    weights = [float(w) for w in weights]
    emb = np.zeros((n, dim), dtype=np.float32)
    cur = r
    del r
    for k, w in enumerate(weights, 1):
        cur = p @ cur
        cur /= np.maximum(np.linalg.norm(cur, axis=1, keepdims=True), 1e-12)
        emb += w * cur
        log(f"step {k}: {time.time() - t0:.0f}s")
    del cur
    has = deg > 0
    emb = row_normalise(emb)
    emb[~has] = 0
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "vectors.npy", emb.astype(np.float16))
    np.save(out / "has.npy", has)
    card = {
        "method": "FastRP",
        "dim": dim,
        "weights": weights,
        "beta": beta,
        "seed": seed,
        "graph": "undirected, unweighted, from KnowledgeBase.graph (CSR)",
        "rows": n,
        "with_edges": int(has.sum()),
        "kb": {"path": kb.path, "fingerprint": fp},
        "seconds": round(time.time() - t0, 1),
        "created": _now(),
    }
    (out / "card.json").write_text(json.dumps(card, indent=1))
    return card


# ----- graph aux (global PageRank + reverse CSR) ----------------------------------------------
def build_graph_aux(kb_path: str | Path, out: str | Path, damping: float = 0.85) -> dict:
    """Global PageRank and the transposed CSR from ``<kb_path>.csr`` (written by every ingest)."""
    from lince.graph.signals import graph_fingerprint, pagerank_global

    t0 = time.time()
    csr = Path(str(kb_path) + ".csr")
    fp = json.loads((csr / "fingerprint.json").read_text())
    indptr = np.load(csr / "indptr.npy")
    indices = np.load(csr / "indices.npy")
    n = len(indptr) - 1
    a = sp.csr_matrix((np.ones(len(indices), np.float32), indices, indptr), shape=(n, n))
    t1 = time.time()
    pr, iters = pagerank_global(a, damping)
    t2 = time.time()
    rev = a.T.tocsr()
    rev.sort_indices()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pagerank.npy", pr)
    np.save(out / "rev_indptr.npy", rev.indptr.astype(np.int64))
    np.save(out / "rev_indices.npy", rev.indices.astype(np.int32))
    card = {
        "pagerank": {
            "damping": damping,
            "iterations": iters,
            "dangling": "uniform",
            "seconds": round(t2 - t1, 1),
            "max": float(pr.max()) if n else 0.0,
            "n": n,
        },
        "reverse_csr": {"edges": int(rev.nnz), "seconds": round(time.time() - t2, 1)},
        "kb_fingerprint": graph_fingerprint(fp),
        "seconds_total": round(time.time() - t0, 1),
        "bytes": {p.name: p.stat().st_size for p in sorted(out.glob("*.npy"))},
        "created": _now(),
    }
    (out / "card.json").write_text(json.dumps(card, indent=1))
    return card


# ----- coarse types (PER / LOC / ORG / MISC) from a configured class mapping ---------------------
COARSE_ORDER = ("PER", "ORG", "LOC", "MISC")


def build_coarse_types(
    kb: KnowledgeBase,
    classes: Mapping[str, Sequence[str]],
    depth: int = 6,
    default: str | None = None,
) -> dict:
    """Fill the KB table ``coarse`` from class URIs.

    ``classes`` maps a coarse tag (PER/LOC/ORG/MISC) to class URIs. An entity gets the tag of any
    class it has (``types`` table, i.e. rdf:type plus the configured subclass-of predicate, which
    the project build also stores as type facts), up to ``depth`` superclass hops. When several tags
    apply, the one listed first in ``classes`` wins. Entities without a matching class get
    ``default`` (None: left unknown). Returns tag counts.
    """
    c = kb.con
    tags = [t for t in classes if t in KnowledgeBase.COARSE[1:]]
    bad = [t for t in classes if t not in KnowledgeBase.COARSE[1:]]
    if bad:
        raise ValueError(f"coarse tags must be PER/LOC/ORG/MISC, got {bad}")
    bit = {t: 1 << i for i, t in enumerate(tags)}
    c.execute("CREATE OR REPLACE TEMP TABLE _seed(uri VARCHAR, bit INTEGER)")
    for t in tags:
        for u in classes[t]:
            c.execute("INSERT INTO _seed VALUES (?, ?)", [u, bit[t]])
    c.execute(
        "CREATE OR REPLACE TEMP TABLE _tp AS "
        "SELECT t.entity, e.id AS tid FROM types t JOIN entities e ON e.uri = t.type"
    )
    c.execute(
        "CREATE OR REPLACE TEMP TABLE _m AS "
        "SELECT e.id, bit_or(s.bit) AS mask FROM _seed s JOIN entities e ON e.uri = s.uri GROUP BY 1"
    )
    for _ in range(depth):
        c.execute("""CREATE OR REPLACE TEMP TABLE _m AS
          SELECT id, bit_or(mask) AS mask FROM (
            SELECT id, mask FROM _m UNION ALL SELECT _tp.entity, _m.mask FROM _tp JOIN _m ON _m.id = _tp.tid)
          GROUP BY 1""")
    cases = " ".join(f"WHEN mask & {bit[t]} > 0 THEN {sql_str(t)}" for t in tags)
    # the classes themselves ("Clube") are not mentions: keep instances only
    c.execute(f"""CREATE OR REPLACE TABLE coarse AS
        SELECT id AS entity, CASE {cases} END AS coarse FROM _m
        WHERE id NOT IN (SELECT tid FROM _tp)""")  # noqa: S608 (constants and sql_str literals)
    if default:
        c.execute(f"""INSERT INTO coarse SELECT id, {sql_str(default)} FROM entities
                      WHERE id NOT IN (SELECT entity FROM coarse)""")  # noqa: S608 (constants and sql_str literals)
    c.execute("DROP TABLE IF EXISTS _seed")
    kb._coarse = None
    return dict(c.execute("SELECT coarse, count(*) FROM coarse GROUP BY ALL").fetchall())


def fine_type_rows(
    kb: KnowledgeBase, vocab: Sequence[str], hops: int = 4, ids: Sequence[int] | None = None
) -> tuple[dict[int, list[int]], bool]:
    """Vocabulary indices of each instance's classes and their ancestors, with the vocabulary fixed.

    Same rule as ``build_type_index`` (instances only, closure over ``hops``), so a row equals the
    one a rebuild gives whenever the rebuilt vocabulary holds the same classes. ``ids`` limits the
    rows; when one of them is itself a class its instances may change too, so all rows come back.
    Returns the non-empty rows and whether they cover every entity (False: only ``ids``).
    """
    from lince.artefacts.types import ancestor_closure

    cur = kb.con.cursor()
    classes = {r[0] for r in cur.execute("SELECT DISTINCT type FROM types").fetchall()}
    parents: dict[str, list[str]] = {}
    for uri, typ in cur.execute(
        "SELECT e.uri, t.type FROM types t JOIN entities e ON e.id = t.entity "
        "WHERE e.uri IN (SELECT DISTINCT type FROM types)"
    ).fetchall():
        parents.setdefault(uri, []).append(typ)
    closure = ancestor_closure(parents, classes, hops)
    where, complete = "", True
    if ids is not None:
        got = cur.execute(
            "SELECT uri FROM entities WHERE id IN (SELECT unnest(?::INTEGER[]))",
            [[int(i) for i in ids]],
        ).fetchall()
        if not any(u in classes for (u,) in got):
            where = f"AND t.entity IN ({', '.join(str(int(i)) for i in ids) or 'NULL'})"
            complete = False
    ix = {c: i for i, c in enumerate(vocab)}
    out: dict[int, set[int]] = {}
    for e, typ in cur.execute(
        "SELECT t.entity, t.type FROM types t JOIN entities e ON e.id = t.entity "  # noqa: S608 (integer ids and constants)
        f"WHERE e.uri NOT IN (SELECT DISTINCT type FROM types) {where}"
    ).fetchall():
        out.setdefault(e, set()).update(ix[c] for c in closure.get(typ, {typ}) if c in ix)
    return {e: sorted(s) for e, s in out.items() if s}, complete


# ----- fine-grained type index (multi-hot over a class vocabulary) ------------------------------
def _instance_types(
    kb: KnowledgeBase,
) -> tuple[list[tuple[int, str]], dict[str, list[str]], set[str]]:
    all_rows = (
        kb.con.cursor()
        .execute("SELECT t.entity, e.uri, t.type FROM types t JOIN entities e ON e.id = t.entity")
        .fetchall()
    )
    parents: dict[str, list[str]] = {}
    for _, uri, typ in all_rows:
        parents.setdefault(uri, []).append(typ)
    class_uris = {typ for _, _, typ in all_rows}
    rows = [(e, typ) for e, uri, typ in all_rows if uri not in class_uris]  # instances only
    return rows, parents, class_uris


def build_type_index(
    kb: KnowledgeBase,
    out: str | Path,
    size: int = 1500,
    min_count: int = 2,
    max_frac: float = 0.6,
    hops: int = 4,
) -> dict:
    """Entity -> classes CSR (``vocab.json``, ``indptr.npy``, ``indices.npy``) from the ``types`` table.

    Superclasses come from the same table (a class is an entity whose own types are its parents).
    The index feeds ``Settings.graph_extra=("tc",)`` (``tcoh_path``) and ``artefacts.types.TypeIndex``.
    """
    from lince.artefacts.types import ancestor_closure, build_vocab

    t0 = time.time()
    n, fp = kb.n_entities(), kb.fingerprint()
    rows, parents, class_uris = _instance_types(kb)
    closure = ancestor_closure(parents, class_uris, hops)
    vocab, indptr, indices = build_vocab(
        rows, closure, n, size, min_count, max_frac, generic=frozenset()
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps(vocab))
    np.save(out / "indptr.npy", indptr)
    np.save(out / "indices.npy", indices)
    typed = int((np.diff(indptr) > 0).sum())
    card = {
        "vocab": len(vocab),
        "entities": n + 1,
        "entities_with_types": typed,
        "mean_types": round(float(indices.size / max(1, typed)), 2),
        "source": "KB types table (type predicate + subclass predicate)",
        "hops": hops,
        "min_count": min_count,
        "max_frac": max_frac,
        "classes": len(class_uris),
        "kb": {"path": kb.path, "fingerprint": fp},
        "seconds": round(time.time() - t0, 1),
        "created": _now(),
    }
    (out / "card.json").write_text(json.dumps(card, indent=1))
    return card
