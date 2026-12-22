"""In-memory serving index for label lookups, entity facts and URIs.

DuckDB stays the source of truth; this is a read-optimised snapshot of it, like
the CSR is for the graph. Lookups are ``searchsorted`` on sorted hash arrays and
intersections of CSR posting lists: no SQL round trip per document.

Deltas go into a small overlay (added label rows, removed label rows, touched
entity facts, new URIs); ``KnowledgeBase.compact()`` rebuilds the snapshot.
"""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType

import duckdb
import numpy as np
import pyarrow as pa

from lince.core.text import domain_whitelist, sql_key, sql_tokens

TYPE_NONE, TYPE_WHITE, TYPE_OTHER = 0, 1, 2
_TOKENS_SQL = r"regexp_split_to_array(strip_accents(lower(label)), '[^\p{L}]+')"
# DuckDB's hash() at query time, so keys hash exactly as at build time. A DuckDB connection
# must not be used from several threads at once: one cursor per thread.
_hasher_root = duckdb.connect()
_hasher_tl = threading.local()


def _hasher() -> duckdb.DuckDBPyConnection:
    cur = getattr(_hasher_tl, "cur", None)
    if cur is None:
        cur = _hasher_tl.cur = _hasher_root.cursor()
    return cur


# optional Rust kernels (rust/lince_core); LINCE_NO_RUST=1 forces the Python path
try:
    import os as _os

    _RUST = None if _os.environ.get("LINCE_NO_RUST") == "1" else __import__("lince_core")
except ImportError:
    _RUST = None

_hash_cache: dict[
    str, int
] = {}  # tokens/keys repeat a lot across requests; one query per miss batch
_HASH_CACHE_MAX = 1_000_000


def duck_hash(strings: Sequence[str]) -> np.ndarray:
    if not strings:
        return np.empty(0, dtype=np.uint64)
    miss = [x for x in dict.fromkeys(strings) if x not in _hash_cache]
    if miss:
        res = (
            _hasher().execute("SELECT hash(x) FROM unnest(?::VARCHAR[]) t(x)", [miss]).fetchnumpy()
        )
        if len(_hash_cache) + len(miss) > _HASH_CACHE_MAX:
            _hash_cache.clear()
        _hash_cache.update(zip(miss, next(iter(res.values())).tolist(), strict=True))
        if any(x not in _hash_cache for x in strings):  # cache was cleared by a huge batch
            res = (
                _hasher()
                .execute("SELECT hash(x) FROM unnest(?::VARCHAR[]) t(x)", [list(strings)])
                .fetchnumpy()
            )
            return next(iter(res.values())).astype(np.uint64)
    try:
        return np.fromiter((_hash_cache[x] for x in strings), dtype=np.uint64, count=len(strings))
    except KeyError:  # another thread cleared the cache in between
        res = (
            _hasher()
            .execute("SELECT hash(x) FROM unnest(?::VARCHAR[]) t(x)", [list(strings)])
            .fetchnumpy()
        )
        return next(iter(res.values())).astype(np.uint64)


@dataclass(frozen=True)
class Overlay:
    labels: tuple[
        tuple[int, int, str, str], ...
    ] = ()  # (entity, kind, label, key) added since snapshot
    removed: frozenset[tuple[int, int, str]] = frozenset()
    facts: Mapping[int, tuple[int, bool, int]] = field(default_factory=lambda: MappingProxyType({}))
    uris: Mapping[int, str] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class MemIndex:
    key_hash: np.ndarray  # uint64, sorted
    key_lid: np.ndarray  # label id per sorted key
    l_entity: np.ndarray  # per label id
    l_kind: np.ndarray
    l_len: np.ndarray
    l_text: pa.Array
    tok_hash: np.ndarray  # uint64, sorted unique
    tok_ptr: np.ndarray  # CSR offsets into tok_lid
    tok_lid: np.ndarray  # label ids, sorted within each token
    redirect_to: np.ndarray  # int32, -1 = none (exactly-one-redirect rule applied)
    is_disamb: np.ndarray  # bool
    type_flag: np.ndarray  # int8
    uri: pa.Array
    pem_hash: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.uint64))  # sorted
    pem_entity: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    pem_p: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    overlay: Overlay = Overlay()

    # ----- build --------------------------------------------------------------------------------
    @classmethod
    def build(cls, con: duckdb.DuckDBPyConnection, n_entities: int) -> MemIndex:
        con = con.cursor()  # own cursor: the caller may hold a partially fetched result
        lab = con.sql(
            "SELECT rowid AS rid, hash(key) AS kh, entity, kind, length(label) AS len, label "
            "FROM labels ORDER BY rowid"
        ).to_arrow_table()
        rid = lab["rid"].to_numpy()
        kh = lab["kh"].to_numpy().astype(np.uint64)
        order = np.argsort(kh, kind="stable")
        post = con.execute(f"""
            SELECT hash(tok) AS th, rid FROM (
              SELECT rowid AS rid, unnest({_TOKENS_SQL}) AS tok FROM labels) WHERE tok <> ''
        """).fetchnumpy()  # noqa: S608 (constants and sql_str literals)
        th = post["th"].astype(np.uint64)
        plid = np.searchsorted(rid, post["rid"]).astype(np.int32)  # rowid -> label id
        o = np.lexsort((plid, th))
        th, plid = th[o], plid[o]
        uniq, starts = np.unique(th, return_index=True)
        ptr = np.append(starts, len(th)).astype(np.int64)
        # drop duplicate (token, label) pairs (a token repeated inside one label)
        keep = np.ones(len(plid), dtype=bool)
        keep[1:] = ~((th[1:] == th[:-1]) & (plid[1:] == plid[:-1]))
        if not keep.all():
            th, plid = th[keep], plid[keep]
            uniq, starts = np.unique(th, return_index=True)
            ptr = np.append(starts, len(th)).astype(np.int64)

        facts = cls._facts_arrays(con, n_entities)
        pem = {}
        has_pem = con.execute(
            "SELECT count(*) FROM duckdb_tables() WHERE table_name = 'pem'"
        ).fetchall()[0][0]
        if has_pem:
            pm = con.execute("SELECT hash(key) AS h, entity, p FROM pem").fetchnumpy()
            ph = pm["h"].astype(np.uint64)
            # sort by key hash, then p descending, then entity (same order as the SQL path)
            o = np.lexsort((pm["entity"], -pm["p"], ph))
            pem = {
                "pem_hash": ph[o],
                "pem_entity": pm["entity"][o].astype(np.int32),
                "pem_p": pm["p"][o].astype(np.float64),
            }
        uris = con.sql("SELECT id, uri FROM entities ORDER BY id").to_arrow_table()
        ids = uris["id"].to_numpy()
        if len(ids) and (ids[0] != 0 or ids[-1] != len(ids) - 1):
            raise ValueError("entity ids must be contiguous")
        return cls(
            key_hash=kh[order],
            key_lid=order.astype(np.int32),
            l_entity=lab["entity"].to_numpy().astype(np.int32),
            l_kind=lab["kind"].to_numpy().astype(np.int8),
            l_len=lab["len"].to_numpy().astype(np.int32),
            l_text=lab["label"].combine_chunks(),
            tok_hash=uniq,
            tok_ptr=ptr,
            tok_lid=plid,
            uri=uris["uri"].combine_chunks(),
            **facts,
            **pem,
        )

    @staticmethod
    def _facts_arrays(con, n: int) -> dict:
        redirect_to = np.full(n, -1, dtype=np.int32)
        r = con.execute(
            "SELECT src, min(dst) FROM redirects GROUP BY src HAVING count(*) = 1"
        ).fetchnumpy()
        redirect_to[r["src"]] = next(iter(list(r.values())[1:]))
        is_disamb = np.zeros(n, dtype=bool)
        d = con.execute("SELECT DISTINCT entity FROM disamb").fetchnumpy()["entity"]
        is_disamb[d] = True
        type_flag = np.zeros(n, dtype=np.int8)
        white = sorted(domain_whitelist())
        t = con.execute(
            """SELECT entity, max(CASE WHEN type IN (SELECT unnest(?::VARCHAR[])) THEN 1 ELSE 2 END)
                           FROM types GROUP BY entity""",
            [white],
        ).fetchnumpy()
        vals = list(t.values())
        type_flag[vals[0]] = vals[1]
        # max() picks 2 when any non-white type exists, but one whitelisted type makes it white
        w = con.execute(
            "SELECT DISTINCT entity FROM types WHERE type IN (SELECT unnest(?::VARCHAR[]))", [white]
        ).fetchnumpy()["entity"]
        type_flag[w] = TYPE_WHITE
        return {"redirect_to": redirect_to, "is_disamb": is_disamb, "type_flag": type_flag}

    # ----- deltas -------------------------------------------------------------------------------
    def with_delta(
        self,
        added: Iterable[tuple[int, int, str, str]],
        removed: Iterable[tuple[int, int, str]],
        facts: Mapping[int, tuple[int, bool, int]],
        uris: Mapping[int, str],
    ) -> MemIndex:
        """``removed`` applies before ``added`` (the order ``KnowledgeBase.apply_delta`` uses)."""
        ov = self.overlay
        removed = set(removed)
        added = list(added)
        added_keys = {x[:3] for x in added}
        labels = [x for x in ov.labels if x[:3] not in removed] + added
        rem = (set(ov.removed) | removed) - added_keys
        return replace(
            self,
            overlay=Overlay(
                labels=tuple(dict.fromkeys(labels)),
                removed=frozenset(rem),
                facts=MappingProxyType({**ov.facts, **facts}),
                uris=MappingProxyType({**ov.uris, **uris}),
            ),
        )

    def merged(self) -> MemIndex:  # noqa: PLR0915
        """The snapshot with the overlay folded in (same answers, no overlay), for flat-array readers.

        Base label ids stay stable: removed rows only leave the key and posting arrays, new rows
        take the next ids. Cost is a few copies of the key/posting arrays and the label text.
        """
        ov = self.overlay
        if not (ov.labels or ov.removed or ov.facts or ov.uris):
            return self
        n_lab = len(self.l_entity)
        key_hash, key_lid = self.key_hash, self.key_lid
        tok_hash, tok_ptr, tok_lid = self.tok_hash, self.tok_ptr, self.tok_lid
        dead = self._dead_lids()
        if len(dead):
            keep = ~np.isin(key_lid, dead)
            key_hash, key_lid = key_hash[keep], key_lid[keep]
            keep = ~np.isin(tok_lid, dead)
            owner = np.repeat(np.arange(len(tok_hash)), np.diff(tok_ptr))[keep]
            tok_lid = tok_lid[keep]
            tok_ptr = np.zeros(len(tok_hash) + 1, dtype=np.int64)
            np.cumsum(np.bincount(owner, minlength=len(tok_hash)), out=tok_ptr[1:])
        l_entity, l_kind, l_len, l_text = self.l_entity, self.l_kind, self.l_len, self.l_text
        if ov.labels:
            rows = ov.labels
            lids = np.arange(n_lab, n_lab + len(rows), dtype=np.int32)
            l_entity = np.concatenate([l_entity, np.array([r[0] for r in rows], dtype=np.int32)])
            l_kind = np.concatenate([l_kind, np.array([r[1] for r in rows], dtype=np.int8)])
            l_len = np.concatenate([l_len, np.array([len(r[2]) for r in rows], dtype=np.int32)])
            l_text = pa.concat_arrays(
                [self.l_text, pa.array([r[2] for r in rows], type=self.l_text.type)]
            )
            kh = duck_hash([r[3] for r in rows])
            o = np.argsort(kh, kind="stable")
            at = np.searchsorted(key_hash, kh[o], "right")
            key_hash = np.insert(key_hash, at, kh[o])
            key_lid = np.insert(key_lid, at, lids[o])
            pairs = {(t, n_lab + j) for j, r in enumerate(rows) for t in set(sql_tokens(r[2]))}
            toks = sorted({t for t, _ in pairs})
            th = dict(zip(toks, duck_hash(toks).tolist(), strict=True))
            add_h = np.array([th[t] for t, _ in pairs], dtype=np.uint64)
            add_l = np.array([lid for _, lid in pairs], dtype=np.int32)
            o = np.lexsort((add_l, add_h))
            add_h, add_l = add_h[o], add_l[o]
            # new tokens first (empty lists), then every new label id goes to the end of its list
            new_tok = np.unique(add_h[~np.isin(add_h, tok_hash)])
            if len(new_tok):
                at = np.searchsorted(tok_hash, new_tok)
                tok_ptr = np.insert(tok_ptr, at, tok_ptr[at])
                tok_hash = np.insert(tok_hash, at, new_tok)
            slot = np.searchsorted(tok_hash, add_h)
            tok_lid = np.insert(tok_lid, tok_ptr[slot + 1], add_l)
            counts = np.bincount(slot, minlength=len(tok_hash))
            tok_ptr = tok_ptr + np.concatenate([[0], np.cumsum(counts)])
        n = len(self.redirect_to)
        n_all = max([n, *(i + 1 for i in ov.facts), *(i + 1 for i in ov.uris)])
        redirect_to = np.concatenate([self.redirect_to, np.full(n_all - n, -1, dtype=np.int32)])
        is_disamb = np.concatenate([self.is_disamb, np.zeros(n_all - n, dtype=bool)])
        type_flag = np.concatenate([self.type_flag, np.zeros(n_all - n, dtype=np.int8)])
        for i, (target, disamb, flag) in ov.facts.items():
            redirect_to[i] = target if target != i else -1
            is_disamb[i], type_flag[i] = disamb, flag
        uri = self.uri
        if len(self.uri) < n_all:
            extra = [ov.uris.get(i, "") for i in range(len(self.uri), n_all)]
            uri = pa.concat_arrays([self.uri, pa.array(extra, type=self.uri.type)])
        return replace(
            self,
            key_hash=key_hash,
            key_lid=key_lid,
            l_entity=l_entity,
            l_kind=l_kind,
            l_len=l_len,
            l_text=l_text,
            tok_hash=tok_hash,
            tok_ptr=tok_ptr,
            tok_lid=tok_lid,
            redirect_to=redirect_to,
            is_disamb=is_disamb,
            type_flag=type_flag,
            uri=uri,
            overlay=Overlay(),
        )

    def _dead_lids(self) -> np.ndarray:
        """Base label ids of the removed rows (entity, kind, text)."""
        out = []
        removed = self.overlay.removed
        keys = duck_hash([sql_key(t) for _, _, t in removed])
        for (e, k, t), h in zip(removed, keys.tolist(), strict=True):
            lo = np.searchsorted(self.key_hash, np.uint64(h), "left")
            hi = np.searchsorted(self.key_hash, np.uint64(h), "right")
            lids = self.key_lid[lo:hi]
            lids = lids[(self.l_entity[lids] == e) & (self.l_kind[lids] == k)]
            if len(lids):
                texts = self.l_text.take(pa.array(lids)).to_pylist()
                out += [int(x) for x, tx in zip(lids, texts, strict=True) if tx == t]
        return np.array(sorted(set(out)), dtype=np.int32)

    # ----- lookups ------------------------------------------------------------------------------
    def _alive(self, lids: np.ndarray) -> list[tuple[int, str, int]]:
        """(entity, label, length) for label ids, minus removed rows."""
        if not len(lids):
            return []
        texts = self.l_text.take(pa.array(lids)).to_pylist()
        ents = self.l_entity[lids].tolist()
        kinds = self.l_kind[lids].tolist()
        rem = self.overlay.removed
        rows = zip(ents, texts, kinds, strict=True)
        return [(e, t, k) for e, t, k in rows if not rem or (e, k, t) not in rem]

    def search_exact(self, queries: Sequence[str], kind: int) -> list[list[tuple[int, str]]]:
        keys = [sql_key(q) for q in queries]
        hashes = duck_hash(keys)
        out = []
        for k, h in zip(keys, hashes.tolist(), strict=True):
            if not k:
                out.append([])
                continue
            lo = np.searchsorted(self.key_hash, np.uint64(h), "left")
            hi = np.searchsorted(self.key_hash, np.uint64(h), "right")
            lids = self.key_lid[lo:hi]
            lids = lids[self.l_kind[lids] == kind]
            rows = [(e, t) for e, t, _ in self._alive(np.sort(lids))]  # 64-bit hash: no recheck
            rows += [(e, t) for e, kk, t, key in self.overlay.labels if kk == kind and key == k]
            out.append(sorted(set(rows), key=lambda r: (r[0], r[1])))
        return out

    def _postings(self, h: int) -> np.ndarray:
        i = np.searchsorted(self.tok_hash, np.uint64(h))
        if i == len(self.tok_hash) or self.tok_hash[i] != h:
            return np.empty(0, dtype=np.int32)
        return self.tok_lid[self.tok_ptr[i] : self.tok_ptr[i + 1]]

    def search_tokens(
        self,
        queries: Sequence[str],
        kind: int,
        limit: int = 2000,
        length_window: float | None = None,
    ) -> list[list[tuple[int, str]]]:
        qtoks = [sorted(set(sql_tokens(q))) for q in queries]
        all_toks = sorted({t for ts in qtoks for t in ts})
        hmap = dict(zip(all_toks, duck_hash(all_toks).tolist(), strict=True))
        out = []
        for q, ts in zip(queries, qtoks, strict=True):
            if not ts:
                out.append([])
                continue
            lists = sorted((self._postings(hmap[t]) for t in ts), key=len)
            lids = lists[0]
            for other in lists[1:]:
                if not len(lids):
                    break
                lids = lids[np.isin(lids, other, assume_unique=True)]  # AND, rarest first
            lids = lids[self.l_kind[lids] == kind]
            lo, hi = 0, 1 << 30
            if length_window is not None:
                lo = int(len(q) * (1 - length_window))
                hi = int(len(q) * (1 + length_window)) + 1
            lens = self.l_len[lids]
            lids = lids[(lens >= lo) & (lens <= hi)]
            # same order as the SQL path: shortest label, then entity
            o = np.lexsort((self.l_entity[lids], self.l_len[lids]))
            rows = [(e, t, len(t)) for e, t, _ in self._alive(lids[o][: limit * 2])]
            for e, kk, t, _ in self.overlay.labels:
                if kk == kind and lo <= len(t) <= hi and set(ts) <= set(sql_tokens(t)):
                    rows.append((e, t, len(t)))
            rows = sorted(set(rows), key=lambda r: (r[2], r[0]))[:limit]
            out.append([(e, t) for e, t, _ in rows])
        return out

    def entities_with_tokens(self, query: str, kind: int | None = None) -> np.ndarray:
        """Unique entity ids having a label that contains every token of ``query`` (ids only)."""
        ts = sorted(set(sql_tokens(query)))
        if not ts:
            return np.empty(0, dtype=np.int64)
        if _RUST is not None and not self.overlay.removed and not self.overlay.labels:
            slots = []
            for h in duck_hash(ts).tolist():
                i = int(np.searchsorted(self.tok_hash, np.uint64(h)))
                slots.append(i if i < len(self.tok_hash) and self.tok_hash[i] == h else -1)
            return _RUST.postings_and(
                self.tok_ptr,
                self.tok_lid,
                slots,
                self.l_kind,
                -1 if kind is None else kind,
                self.l_entity,
            )
        lists = sorted((self._postings(h) for h in duck_hash(ts).tolist()), key=len)
        lids = lists[0]
        for other in lists[1:]:
            if not len(lids):
                break
            lids = lids[np.isin(lids, other, assume_unique=True)]
        if kind is not None:
            lids = lids[self.l_kind[lids] == kind]
        if self.overlay.removed:  # rare: exact path through the label-row filter
            ents = np.fromiter((e for e, _, _ in self._alive(lids)), dtype=np.int64)
        else:
            ents = self.l_entity[lids].astype(np.int64)
        extra = [
            e
            for e, kk, t, _ in self.overlay.labels
            if (kind is None or kk == kind) and set(ts) <= set(sql_tokens(t))
        ]
        return np.unique(np.concatenate([ents, np.asarray(extra, dtype=np.int64)]))

    def prior(self, queries: Sequence[str], k: int = 100) -> list[list[tuple[int, float]]]:
        keys = [sql_key(q) for q in queries]
        hashes = duck_hash(keys)
        out = []
        for key, h in zip(keys, hashes.tolist(), strict=True):
            if not key or not len(self.pem_hash):
                out.append([])
                continue
            lo = np.searchsorted(self.pem_hash, np.uint64(h), "left")
            hi = min(np.searchsorted(self.pem_hash, np.uint64(h), "right"), lo + k)
            ents, ps = self.pem_entity[lo:hi].tolist(), self.pem_p[lo:hi].tolist()
            out.append(list(zip(ents, ps, strict=True)))
        return out

    def entity_facts(self, ids: Iterable[int]) -> dict[int, tuple[int, bool, int]]:
        ov = self.overlay.facts
        n = len(self.redirect_to)
        out = {}
        for i in sorted({int(x) for x in ids}):
            if i in ov:
                out[i] = ov[i]
            elif i < n:
                r = int(self.redirect_to[i])
                out[i] = (r if r >= 0 else i, bool(self.is_disamb[i]), int(self.type_flag[i]))
            else:
                out[i] = (i, False, TYPE_NONE)
        return out

    def uris(self, ids: Iterable[int]) -> dict[int, str]:
        ids = sorted({int(i) for i in ids})
        n = len(self.uri)
        base = [i for i in ids if i < n]
        out = (
            dict(zip(base, self.uri.take(pa.array(base, type=pa.int64())).to_pylist(), strict=True))
            if base
            else {}
        )
        out.update({i: self.overlay.uris[i] for i in ids if i in self.overlay.uris})
        return out

    # ----- persistence (snapshot only; the overlay is rebuilt from deltas) ----------------------
    _NP = (
        "key_hash",
        "key_lid",
        "l_entity",
        "l_kind",
        "l_len",
        "tok_hash",
        "tok_ptr",
        "tok_lid",
        "redirect_to",
        "is_disamb",
        "type_flag",
        "pem_hash",
        "pem_entity",
        "pem_p",
    )
    _PA = ("l_text", "uri")

    def save(self, path: str | Path, fingerprint: dict, fields: Sequence[str] = _NP + _PA) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for name in (n for n in self._NP if n in fields):
            np.save(path / f"{name}.npy", getattr(self, name))
        for name in (n for n in self._PA if n in fields):
            arr = getattr(self, name)
            with (
                pa.OSFile(str(path / f"{name}.arrow"), "wb") as f,
                pa.ipc.new_file(f, pa.schema([("v", arr.type)])) as w,
            ):
                w.write_batch(pa.record_batch([arr], names=["v"]))
        (path / "fingerprint.json").write_text(json.dumps(fingerprint))

    @classmethod
    def load(cls, path: str | Path, fingerprint: dict, mmap: bool = False) -> MemIndex | None:
        """Load a saved snapshot if its fingerprint matches; None otherwise.

        ``mmap=False`` (default) reads it into RAM: random access into memory-mapped
        posting arrays page-faults on cold pages, which showed up as ~1 s tail latency.
        ``mmap=True`` starts faster and shares pages between processes.
        """
        path = Path(path)
        fp = path / "fingerprint.json"
        if not fp.exists() or json.loads(fp.read_text()) != fingerprint:
            return None
        return cls(**cls.load_fields(path, cls._NP + cls._PA, mmap))

    @classmethod
    def load_fields(cls, path: Path, names: Sequence[str], mmap: bool) -> dict:
        mode = "r" if mmap else None
        kw: dict = {n: np.load(path / f"{n}.npy", mmap_mode=mode) for n in cls._NP if n in names}
        for name in (n for n in cls._PA if n in names):
            src = (
                pa.memory_map(str(path / f"{name}.arrow"))
                if mmap
                else pa.OSFile(str(path / f"{name}.arrow"))
            )
            table = pa.ipc.open_file(src).read_all()
            col = table.column("v")
            # combine_chunks() copies even a single chunk; chunk(0) stays zero-copy on the map
            kw[name] = col.chunk(0) if col.num_chunks == 1 else col.combine_chunks()
        return kw

    def prewarm(self) -> float:
        """Touch every page of the (mapped) arrays; returns seconds. See ``prewarm``."""
        return prewarm([getattr(self, n) for n in self._NP] + [self.l_text, self.uri])

    def nbytes(self) -> int:
        arrays = [
            self.key_hash,
            self.key_lid,
            self.l_entity,
            self.l_kind,
            self.l_len,
            self.tok_hash,
            self.tok_ptr,
            self.tok_lid,
            self.redirect_to,
            self.is_disamb,
            self.type_flag,
        ]
        return sum(a.nbytes for a in arrays) + self.l_text.nbytes + self.uri.nbytes


def _buffers(a):
    """Yield (address, nbytes) memory ranges backing a numpy or Arrow array."""
    if isinstance(a, np.ndarray):
        if a.nbytes:
            yield a.__array_interface__["data"][0], a.nbytes
    else:
        for b in a.buffers():
            if b is not None and b.size:
                yield b.address, b.size


def prewarm(arrays, chunk: int = 64 << 20) -> float:
    """Fault in mapped arrays so the first requests hit the page cache; returns seconds.

    Issues ``madvise(WILLNEED)`` on each range (page-aligned) and then reads one byte per page
    in sequential strides, which also works where madvise is missing. Harmless on RAM arrays.
    """
    import ctypes
    import time

    t0 = time.perf_counter()
    page = 16384 if sys.platform == "darwin" else 4096
    libc = None
    try:
        libc = ctypes.CDLL(None)
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    except (OSError, AttributeError):
        pass
    willneed = getattr(__import__("mmap"), "MADV_WILLNEED", 3)
    for a in arrays:
        for addr, size in _buffers(a):
            start = addr & ~(page - 1)
            end = addr + size
            if libc is not None:
                libc.madvise(start, end - start, willneed)
            buf = (ctypes.c_ubyte * (end - start)).from_address(start)
            view = np.frombuffer(buf, dtype=np.uint8)
            for off in range(0, len(view), chunk):
                int(view[off : off + chunk : page].sum(dtype=np.uint64))
    return time.perf_counter() - t0
