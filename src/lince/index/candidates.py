"""Candidate generation: exact and fuzzy label search, prior, partial names,
dense retrieval and in-document coreference."""

from __future__ import annotations

import functools
import re
import threading
from dataclasses import dataclass

import numpy as np

from lince.core.document import Document, Mention
from lince.core.settings import Settings
from lince.core.stem import stem_label
from lince.core.text import (
    clean_corporation_affix,
    heuristic_expansion,
    ngram_similarity,
    preprocess,
)
from lince.index.coref import load_pair_model, model_links, token_links
from lince.index.dense import DenseIndex
from lince.kb.store import LABEL, TYPE_OTHER, KnowledgeBase

PerMention = list[list[int]]
Priors = dict[tuple[int, int], float]
Found = dict[int, list[tuple[int, str, str]]]  # mention -> (entity, KB label, query it answers)


def mention_tokens(surface: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", surface.lower()))


def coref_antecedents(mentions: list[Mention]) -> dict[int, int]:
    """short mention index -> index of its antecedent: the mention with the most tokens of which
    its tokens are a proper subset (ties: the nearest one, earlier first). Uses surfaces only."""
    toks = [mention_tokens(m.surface) for m in mentions]
    out: dict[int, int] = {}
    for i, ti in enumerate(toks):
        if not ti:
            continue
        best = None
        for j, tj in enumerate(toks):
            if j != i and len(tj) > len(ti) and ti < tj:
                key = (len(tj), -abs(j - i), -(j > i))
                if best is None or key > best[0]:
                    best = (key, j)
        if best is not None:
            out[i] = best[1]
    return out


@dataclass
class Candidates:
    """One candidate-generation pass. Per-document scratch goes to ``tl`` (the owner's thread-local:
    ``meta``, ``qvec``, ``dvec``, ``coref``, ``coref_added``); ``memo`` and ``pools`` are the owner's
    caches across requests."""

    kb: KnowledgeBase
    s: Settings
    tl: threading.local
    memo: dict
    pools: dict

    def generate(self, doc: Document) -> tuple[PerMention, list[int], Priors]:
        """Per mention, accepted candidate ids; all ids in insertion order; p(e|m) per (mention, id)."""
        s = self.s
        order = self._processing_order(doc)
        labels = self._labels(doc, order)
        per_mention: dict[int, list[int]] = {i: [] for i in range(len(doc.mentions))}
        self.tl.meta = {}  # per (mention, entity): source flags, string sim
        self._add_labels(labels, per_mention)
        if s.partial_names_k:
            self._add_partial_names(labels, per_mention)
        priors: Priors = {}
        if s.prior_k or s.algorithm in ("prior", "hybrid", "ranker"):
            priors = self._add_prior(doc, labels, per_mention)
        self._add_dense_context(doc, labels, per_mention, priors)
        self.tl.coref = {}
        self.tl.coref_added = set()
        if s.coref:
            self._add_coref(doc, per_mention, priors)

        all_ids = self._all_ids(order, per_mention)
        return [per_mention[i] for i in range(len(doc.mentions))], all_ids, priors

    def _processing_order(self, doc: Document) -> list[int]:
        """Longest surface first, ties in document order: expansion needs the full name first."""
        return sorted(range(len(doc.mentions)), key=lambda i: -len(doc.mentions[i].surface))

    def _all_ids(self, order: list[int], per_mention: dict[int, list[int]]) -> list[int]:
        return list(dict.fromkeys(e for i in order for e in per_mention[i]))

    def _labels(self, doc: Document, order: list[int]) -> dict[int, str]:
        """Mention index -> its search label, in processing order."""
        s = self.s
        seen: list[str] = []
        out: dict[int, str] = {}
        for i in order:
            m = doc.mentions[i]
            label = doc.text[m.start : m.end]
            if s.heuristic_expansion:
                label = heuristic_expansion(seen, label)
            if s.affix_clean:
                label = clean_corporation_affix(label)
            out[i] = preprocess(label) if s.label_preprocess else label.strip()
        return out

    def _add_labels(self, labels: dict[int, str], per_mention: dict[int, list[int]]) -> None:
        """Acronym, exact and fuzzy passes; a mention with a match leaves the later passes."""
        s = self.s
        pending = dict(labels)
        if s.acronym:
            acr = {i: lab for i, lab in pending.items() if is_acronym(lab)}
            if acr:
                self._accept(self._search_acronyms(acr), True, pending, per_mention)
        self._accept(self._search_with_fallbacks(pending, LABEL, True), True, pending, per_mention)
        if pending:
            found = self._search_with_fallbacks(pending, s.fuzzy_kind, False)
            self._accept(found, False, pending, per_mention)

    def _accept(
        self,
        found: Found,
        exact: bool,
        pending: dict[int, str],
        per_mention: dict[int, list[int]],
    ) -> None:
        s = self.s
        flag = "exact" if exact else "fuzzy"
        facts = self.kb.entity_facts(e for rows in found.values() for e, _, _ in rows)
        # the filters read the redirect target, not the entity the label belongs to
        target_facts = self.kb.entity_facts(t for t, _, _ in facts.values())
        meta = self.tl.meta
        norm: dict[str, str] = {}
        for i, rows in found.items():
            hit = False
            for e, kb_label, query in rows:
                if s.label_preprocess:
                    if kb_label not in norm:
                        norm[kb_label] = preprocess(kb_label)
                    kb_label = norm[kb_label]
                sim = ngram_similarity(kb_label, query)
                if (sim != 1.0) if exact else (sim < s.threshold_trigram):
                    continue
                target = facts[e][0]
                _, is_disamb, tflag = target_facts[target]
                if is_disamb or (not s.common_entities and tflag == TYPE_OTHER):
                    continue
                if target not in per_mention[i]:
                    per_mention[i].append(target)
                m = meta.setdefault((i, target), {})
                m[flag] = 1
                m["sim"] = max(m.get("sim", -1.0), sim)
                hit = True
            if hit:
                pending.pop(i, None)

    def _search_acronyms(self, labels: dict[int, str]) -> Found:
        """Exact search in the fuzzy kind, keeping all-caps KB labels only; no retries."""
        idx = list(labels)
        res = self._cached(
            f"acronym:{self.s.fuzzy_kind}:{self.s.search_limit}",
            [labels[i] for i in idx],
            self._search_acronyms_uncached,
        )
        return {i: [(e, lab, labels[i]) for e, lab in r] for i, r in zip(idx, res, strict=True)}

    def _search_acronyms_uncached(self, labels: list[str]) -> list[list[tuple[int, str]]]:
        res = self.kb.search_exact(labels, self.s.fuzzy_kind)
        return self._cap([[(e, lab) for e, lab in r if _is_caps(lab)] for r in res])

    def _add_dense_context(
        self,
        doc: Document,
        labels: dict[int, str],
        per_mention: dict[int, list[int]],
        priors: Priors,
    ) -> None:
        s = self.s
        self.tl.qvec = None
        self.tl.dvec = None
        if not s.dense_path:
            return
        dense = DenseIndex.load(s.dense_path)
        self.tl.qvec = dense.encode_mentions(doc, s.context_chars)
        if s.doc_context:
            self.tl.dvec = dense.encode_text(doc.text)
        if s.dense_k:
            # the prior already settles confident mentions ("Paris"): retrieve only for the rest
            top = {
                i: max((p for (mi, _), p in priors.items() if mi == i), default=0.0) for i in labels
            }
            todo = {i: lab for i, lab in labels.items() if top[i] < s.dense_gate}
            if todo:
                self._add_dense(dense, todo, per_mention)

    def _add_coref(
        self, doc: Document, per_mention: dict[int, list[int]], priors: dict[tuple[int, int], float]
    ) -> None:
        deg = self.kb.in_degree()
        links = self._links(doc)
        ante = {i: j for i, (j, _) in links.items()}
        self.tl.coref_p = {i: p for i, (_, p) in links.items()}
        snap = {j: list(per_mention[j]) for j in set(ante.values())}  # before any borrowing
        for i, j in ante.items():
            ranked = sorted(snap[j], key=lambda e: (-priors.get((j, e), 0.0), -int(deg[e])))
            info = {e: r for r, e in enumerate(ranked)}
            self.tl.coref[i] = (j, set(snap[j]), info)
            for e in ranked[: self.s.coref_k]:
                if e not in per_mention[i]:
                    per_mention[i].append(e)
                    self.tl.coref_added.add((i, e))
                self.tl.meta.setdefault((i, e), {})["coref"] = 1

    def _links(self, doc: Document) -> dict[int, tuple[int, float]]:
        s = self.s
        if s.coref_links == "tokens":
            return token_links(doc.mentions)
        if s.coref_links == "model" and s.coref_model_path:
            surfaces = [m.surface for m in doc.mentions]
            top = [
                r[0][0] if r else -1
                for r in self._cached("prior:1", surfaces, functools.partial(self.kb.prior, k=1))
            ]
            model = self.pools.get(("coref_model", s.coref_model_path))
            if model is None:
                model = self.pools[("coref_model", s.coref_model_path)] = load_pair_model(
                    s.coref_model_path
                )
            return model_links(doc.mentions, top, model, s.coref_threshold)
        return {i: (j, 1.0) for i, j in coref_antecedents(doc.mentions).items()}

    def _add_prior(
        self, doc: Document, labels: dict[int, str], per_mention: dict[int, list[int]]
    ) -> dict[tuple[int, int], float]:
        """Look up p(e|m) for the expanded label and the raw surface; add the top ``prior_k``."""
        idx = list(labels)
        fetch = max(self.s.prior_k, 100)
        prior = functools.partial(self.kb.prior, k=fetch)
        exp = self._cached(f"prior:{fetch}", [labels[i] for i in idx], prior)
        raw = self._cached(f"prior:{fetch}", [doc.mentions[i].surface for i in idx], prior)
        facts = self.kb.entity_facts(e for lst in exp + raw for e, _ in lst)
        priors: dict[tuple[int, int], float] = {}
        for i, a, b in zip(idx, exp, raw, strict=True):
            merged: dict[int, float] = {}
            for e, p in a + b:
                target, is_disamb, tflag = facts[e]
                if is_disamb or (not self.s.common_entities and tflag == TYPE_OTHER):
                    continue
                merged[target] = max(merged.get(target, 0.0), p)
            for e, p in merged.items():
                priors[(i, e)] = p
            if self.s.prior_k:
                for e, _ in sorted(merged.items(), key=lambda x: -x[1])[: self.s.prior_k]:
                    if e not in per_mention[i]:
                        per_mention[i].append(e)
                    self.tl.meta.setdefault((i, e), {})["prior"] = 1
        return priors

    def _add_dense(
        self, dense: DenseIndex, labels: dict[int, str], per_mention: dict[int, list[int]]
    ) -> None:
        """Name-constrained dense retrieval: entities whose labels contain every mention token,
        ranked by description similarity to the mention's context."""
        deg = self.kb.in_degree()
        picked: dict[int, list[int]] = {}
        for i, label in labels.items():
            ents = self._dense_pool(label, deg)
            if not len(ents):
                continue
            sims = dense.similarity(self.tl.qvec[i], ents) + self.s.dense_pop * np.log1p(deg[ents])
            k = min(self.s.dense_k * 3, len(sims))  # headroom for filtered ones
            # argpartition orders ties differently on x86 (SIMD select) and arm64 (#301): keep every
            # value tied with the k-th, in pool order, so ties go to the lowest id as in Rust
            kth = np.partition(sims, len(sims) - k)[len(sims) - k]
            top = np.flatnonzero(sims >= kth)
            top = top[np.argsort(-sims[top], kind="stable")][:k]
            picked[i] = ents[top].tolist()
        facts = self.kb.entity_facts(e for v in picked.values() for e in v)
        for i, ents in picked.items():
            n = 0
            for e in ents:
                target, is_disamb, tflag = facts[e]
                if is_disamb or (not self.s.common_entities and tflag == TYPE_OTHER):
                    continue
                if target not in per_mention[i]:
                    per_mention[i].append(target)
                self.tl.meta.setdefault((i, target), {})["dense"] = 1
                n += 1
                if n >= self.s.dense_k:
                    break

    def _dense_pool(self, label: str, deg: np.ndarray) -> np.ndarray:
        """Entities whose labels contain the label's tokens, capped to the most linked
        ``dense_pool``. Cached per (KB version, label): mentions repeat a lot across requests."""
        key = (self.kb.graph.version, id(self.kb.index), label)
        cache = self.pools
        hit = cache.get(key)
        if hit is not None:
            return hit
        ents = self.kb.entities_with_tokens(label)
        if len(ents) > self.s.dense_pool:  # keep the most linked ones
            ents = np.sort(
                ents[np.argsort(-deg[ents], kind="stable")[: self.s.dense_pool]]
            )  # ties: lowest id
        if len(cache) >= 50_000:
            cache.clear()
        cache[key] = ents
        return ents

    def _add_partial_names(self, labels: dict[int, str], per_mention: dict[int, list[int]]) -> None:
        idx = list(labels)
        deg = self.kb.in_degree()
        res = self.kb.search_tokens([labels[i] for i in idx], self.s.fuzzy_kind, limit=50_000)
        if self.s.fuzzy_kind != LABEL:
            res2 = self.kb.search_tokens([labels[i] for i in idx], LABEL, limit=50_000)
            res = [a + b for a, b in zip(res, res2, strict=True)]
        picked: dict[int, list[int]] = {}
        for i, r in zip(idx, res, strict=True):
            ents = sorted({e for e, _ in r}, key=lambda e: -deg[e])
            picked[i] = ents[: self.s.partial_names_k * 3]  # headroom for filtered ones
        facts = self.kb.entity_facts(e for v in picked.values() for e in v)
        for i, ents in picked.items():
            n = 0
            for e in ents:
                target, is_disamb, tflag = facts[e]
                if is_disamb or (not self.s.common_entities and tflag == TYPE_OTHER):
                    continue
                if target not in per_mention[i]:
                    per_mention[i].append(target)
                self.tl.meta.setdefault((i, target), {})["partial"] = 1
                n += 1
                if n >= self.s.partial_names_k:
                    break

    def _cached(self, name: str, keys: list, compute) -> list:
        """Per-label memo keyed by the KB snapshot; mentions repeat a lot across requests."""
        cache = self.memo
        snap = (self.kb.graph.version, id(self.kb.index))
        out: list = [None] * len(keys)
        miss = []
        for j, k in enumerate(keys):
            hit = cache.get((snap, name, k))
            if hit is None:
                miss.append(j)
            else:
                out[j] = hit
        if miss:
            res = compute([keys[j] for j in miss])
            if len(cache) > 200_000:
                cache.clear()
            for j, r in zip(miss, res, strict=True):
                cache[(snap, name, keys[j])] = r
                out[j] = r
        return out

    def _search(self, labels: list[str], kind: int, exact: bool) -> list[list[tuple[int, str]]]:
        s = self.s
        name = f"search:{kind}:{exact}:{s.threshold_trigram}:{s.search_limit}"
        return self._cached(
            name, labels, functools.partial(self._search_uncached, kind=kind, exact=exact)
        )

    def _search_uncached(
        self, labels: list[str], kind: int, exact: bool
    ) -> list[list[tuple[int, str]]]:
        if exact:
            res = self.kb.search_exact(labels, kind)
        else:
            window = 2 * (1 - self.s.threshold_trigram)  # outside it the similarity cannot pass
            res = self.kb.search_tokens(labels, kind, length_window=window)
        return self._cap(res)

    def _cap(self, res: list[list[tuple[int, str]]]) -> list[list[tuple[int, str]]]:
        """Keep the ``search_limit`` most linked rows of a mention (stable on ties)."""
        limit = self.s.search_limit
        if all(len(r) <= limit for r in res):
            return res
        deg = self.kb.in_degree()
        return [r if len(r) <= limit else sorted(r, key=lambda x: -deg[x[0]])[:limit] for r in res]

    def _search_with_fallbacks(self, labels: dict[int, str], kind: int, exact: bool) -> Found:
        """Search each label; a label with no rows at all retries without a final "'s" or "s",
        then, with ``stem_fallback``, as its stem. Rows are judged against the shortened label,
        never against the stem."""
        query = dict(labels)
        rows: dict[int, list[tuple[int, str]]] = dict(
            zip(query, self._search(list(query.values()), kind, exact), strict=True)
        )
        short = {}
        for i, r in rows.items():
            if not r and (cut := _without_plural(query[i])) is not None:
                short[i] = cut
        if short:
            for i, r in zip(short, self._search(list(short.values()), kind, exact), strict=True):
                query[i] = short[i]
                rows[i] = r
        if self.s.stem_fallback:
            stems = {i: st for i, r in rows.items() if not r and (st := stem_label(query[i]))}
            if stems:
                for i, r in zip(
                    stems, self._search(list(stems.values()), kind, exact), strict=True
                ):
                    rows[i] = r
        return {i: [(e, lab, query[i]) for e, lab in r] for i, r in rows.items()}


def _without_plural(label: str) -> str | None:
    if label.endswith("'s"):
        return label[:-2]
    if label.endswith("s"):
        return label[:-1]
    return None


def _is_caps(label: str) -> bool:
    return label == label.upper() and any(c.isalpha() for c in label)


def is_acronym(label: str) -> bool:
    return len(label) <= 4 and _is_caps(label)
