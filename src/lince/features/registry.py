"""Feature-group registry: which ranker columns exist, which switch produces them, what they need.

The ranker's input columns used to be spread over class-level tuples and an ``if`` chain in
``Disambiguator.feature_names``. This module is the single description of them:

* a **leaf group** names a set of columns (``coherence``, ``gnn_sim``, ``mw`` ...), the ``Settings``
  field that switches it on, the artefact it reads, the groups it depends on, and the stage it can be
  computed in (``cheap`` = before the graph step, ``full`` = first-pass ranker, ``second`` = second pass);
* a **composite group** (``graph``, ``gnn``, ``base``) is a named union of leaf groups, used by ablations
  (``-graph``) and ``Settings.drop_features``.

Column ORDER is part of the contract (CatBoost model cards and the Rust engine index columns by
position): ``feature_columns`` reproduces exactly the order of the former ``Disambiguator.feature_names``.
``export()`` writes the registry as JSON so other engines can share the group names.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from lince.artefacts.gnn import GNN_FEATURES
from lince.artefacts.types import TYPE_FEATURES
from lince.graph.signals import GROUPS as GRAPH_EXTRA_GROUPS

# ----- column tuples (moved here from Disambiguator; the class keeps them as attributes) ---------------
BASE_COLUMNS = (
    "prior",
    "log_prior",
    "prior_rank",
    "prior_rel",
    "src_exact",
    "src_fuzzy",
    "src_prior",
    "src_partial",
    "string_sim",
    "coherence",
    "hits_auth",
    "local_pagerank",
    "log_indegree",
    "n_candidates",
    "mention_chars",
    "mention_tokens",
    "n_mentions",
    "indegree_rank",
    "coherence_gap",
    "entity_coarse",
    "mention_tag",
    "type_match",
    "dense_sim",
    "dense_rank",
    "dense_gap",
    "has_description",
    "src_dense",
    "kge_coh",
    "kge_coh_w",
    "kge_gap",
)
COREF_COLUMNS = (
    "coref_has",
    "coref_cand",
    "coref_prior",
    "coref_rank",
    "coref_added",
    "coref_tokens",
)
COREF_MODEL_COLUMNS = ("coref_p",)
TEAM_COLUMNS = ("cand_is_team", "mention_team_share", "doc_sportiness", "doc_digits")
DOC_COLUMNS = ("doc_sim", "doc_sim_gap")
STAGE1_COLUMNS = ("stage1_score", "stage1_gap")
CBD_COLUMNS = ("cbd_bm25", "cbd_rank", "cbd_gap")
SECOND_COLUMNS = (
    "s1",
    "s1_gap",
    "p1",
    "coh2",
    "coh2_gap",
    "kge2",
    "kge2_gap",
    "type_agree",
    "team_agree",
)

# which leaf group each BASE column belongs to (insertion order of the groups below is irrelevant)
_BASE_GROUP = {
    "prior": ("prior", "log_prior", "prior_rank", "prior_rel", "src_prior"),
    "string": ("src_exact", "src_fuzzy", "src_partial", "string_sim"),
    "popularity": ("log_indegree", "indegree_rank"),
    "mention": (
        "n_candidates",
        "mention_chars",
        "mention_tokens",
        "n_mentions",
        "mention_tag",
        "entity_coarse",
        "type_match",
    ),
    "dense": ("dense_sim", "dense_rank", "dense_gap", "has_description", "src_dense"),
    "csr_coherence": ("coherence", "coherence_gap"),
    "hits": ("hits_auth", "local_pagerank"),
    "kge": ("kge_coh", "kge_coh_w", "kge_gap"),
}


@dataclass(frozen=True)
class Group:
    """One named set of ranker columns."""

    name: str
    columns: tuple[str, ...]
    stage: str = "full"  # "cheap": usable by the stage-1 pruning model; "full": first-pass; "second": second pass
    setting: str | None = None  # Settings field that switches the group on (None = always on)
    value: object = (
        True  # truthy value of ``setting`` that activates it ("in": membership in a tuple)
    )
    member_of: str | None = None  # for graph_extra groups: the key inside Settings.graph_extra
    artefact: str | None = None  # Settings field holding the artefact directory the group reads
    default_artefact: str | None = (
        None  # conventional location, used by "+group" when none is configured
    )
    needs: tuple[str, ...] = ()  # leaf groups that must also be active
    doc: str = ""

    def active(self, s) -> bool:
        if self.member_of:
            return self.member_of in getattr(s, self.setting)
        return True if self.setting is None else bool(getattr(s, self.setting))


def _leaf() -> dict[str, Group]:
    docs = {
        "prior": "mention prior p(e|m) and its rank",
        "string": "how the candidate was found, string similarity",
        "popularity": "in-degree of the candidate",
        "mention": "mention shape, tag, coarse type match",
        "dense": "dense context similarity of the description (dense_path)",
        "csr_coherence": "coherence of the candidate with the other mentions' candidates (CSR)",
        "hits": "always zero; kept so trained cards keep their column positions",
        "kge": "FastRP embedding coherence (kge_path)",
    }
    g: dict[str, Group] = {}
    for name, cols in _BASE_GROUP.items():
        stage = "full" if name in ("csr_coherence", "hits", "kge") else "cheap"
        extra = (
            {"artefact": "dense_path", "default_artefact": "data/kb/dense/potion-base-8M"}
            if name == "dense"
            else (
                {"artefact": "kge_path", "default_artefact": "data/kb/kge/fastrp64"}
                if name == "kge"
                else {}
            )
        )
        g[name] = Group(name, cols, stage, doc=docs[name], **extra)
    g["coref"] = Group(
        "coref", COREF_COLUMNS, setting="coref", doc="in-document coreference candidates"
    )
    g["team"] = Group(
        "team",
        TEAM_COLUMNS,
        setting="team_path",
        artefact="team_path",
        default_artefact="data/kb/team",
        doc="sports-team flag and document sportiness",
    )
    g["types"] = Group(
        "types",
        tuple(TYPE_FEATURES),
        setting="type_path",
        artefact="type_path",
        default_artefact="data/kb/types",
        doc="fine-grained entity typing",
    )
    g["doc_context"] = Group(
        "doc_context",
        DOC_COLUMNS,
        setting="doc_context",
        needs=("dense",),
        doc="description similarity to the whole document",
    )
    g["gnn_sim"] = Group(
        "gnn_sim",
        tuple(GNN_FEATURES[:3]),
        setting="gnn_path",
        artefact="gnn_path",
        default_artefact="data/kb/gnn/sign1",
        doc="context-tower similarity to the GNN embedding",
    )
    g["gnn_coh"] = Group(
        "gnn_coh",
        tuple(GNN_FEATURES[3:]),
        setting="gnn_path",
        artefact="gnn_path",
        default_artefact="data/kb/gnn/sign1",
        doc="GNN embedding coherence with other mentions",
    )
    names = {"pr": "pagerank", "mw": "mw", "ppr": "ppr", "tc": "tc"}
    docs2 = {
        "pr": "global PageRank of the candidate",
        "mw": "Milne-Witten relatedness",
        "ppr": "personalised PageRank",
        "tc": "type coherence through class nodes",
    }
    for key, cols in GRAPH_EXTRA_GROUPS.items():
        art = "tcoh_path" if key == "tc" else "graph_dir"
        g[names[key]] = Group(
            names[key],
            tuple(cols),
            setting="graph_extra",
            member_of=key,
            artefact=art,
            default_artefact="data/kb/types" if key == "tc" else "data/kb/graph",
            doc=docs2[key],
        )
    g["second_pass"] = Group(
        "second_pass", SECOND_COLUMNS, stage="second", doc="second-pass features (stage 'second')"
    )
    return g


LEAVES: dict[str, Group] = _leaf() | {
    "coref_model": Group(
        "coref_model",
        COREF_MODEL_COLUMNS,
        setting="coref_model_path",
        needs=("coref",),
        doc="pairwise coreference link probability (coref_model_path)",
    ),
    "stage1": Group(
        "stage1",
        STAGE1_COLUMNS,
        setting="stage1_score",
        doc="stage-1 (prune model) score and gap to the mention's best (needs prune_model_path)",
    ),
    "cbd": Group(
        "cbd",
        CBD_COLUMNS,
        setting="cbd_path",
        artefact="cbd_path",
        default_artefact="data/kb/cbd",
        doc="BM25 of the other mentions against description + out-neighbour labels (cbd_path)",
    ),
}
COMPOSITES: dict[str, tuple[str, ...]] = {
    "base": ("prior", "string", "popularity", "mention"),
    "graph": ("csr_coherence", "hits", "kge", "gnn_coh", "pagerank", "mw", "ppr", "tc"),
    "gnn": ("gnn_sim", "gnn_coh"),
    "local": (
        "prior",
        "string",
        "popularity",
        "mention",
        "dense",
        "coref",
        "coref_model",
        "team",
        "types",
        "doc_context",
        "gnn_sim",
        "cbd",
    ),
}
# order in which optional groups append columns after BASE_COLUMNS (== the former feature_names chain)
_OPTIONAL_ORDER = (
    "coref",
    "team",
    "types",
    "doc_context",
    "gnn_sim",
    "gnn_coh",
    "pagerank",
    "mw",
    "ppr",
    "tc",
    "stage1",
    "cbd",
    "coref_model",
)
_GRAPH_EXTRA_ORDER = {g.member_of: g.name for g in LEAVES.values() if g.member_of}


def _check() -> None:
    cols = [c for g in LEAVES.values() for c in g.columns]
    if len(cols) != len(set(cols)):
        raise RuntimeError("a column belongs to two groups")
    if set(BASE_COLUMNS) | set(COREF_COLUMNS) | set(COREF_MODEL_COLUMNS) | set(TEAM_COLUMNS) | set(
        DOC_COLUMNS
    ) | set(SECOND_COLUMNS) | set(STAGE1_COLUMNS) | set(CBD_COLUMNS) | set(TYPE_FEATURES) | set(
        GNN_FEATURES
    ) | {c for v in GRAPH_EXTRA_GROUPS.values() for c in v} != set(cols):
        raise RuntimeError("feature groups and column lists disagree")
    for members in COMPOSITES.values():
        if not all(m in LEAVES for m in members):
            raise RuntimeError("a composite group names an unknown leaf")


_check()
_COLUMN_GROUP = {c: g.name for g in LEAVES.values() for c in g.columns}
CHEAP_COLUMNS = tuple(c for c in BASE_COLUMNS if LEAVES[_COLUMN_GROUP[c]].stage == "cheap")
ALL_COLUMNS = frozenset(c for g in LEAVES.values() for c in g.columns)


# ----- queries ---------------------------------------------------------------------------------------
def expand(name: str) -> tuple[str, ...]:
    """Leaf group names behind a leaf or composite name."""
    name = name.lstrip("-+")
    if name in COMPOSITES:
        return COMPOSITES[name]
    if name in LEAVES:
        return (name,)
    raise ValueError(f"unknown feature group {name!r}; groups: {sorted({*LEAVES, *COMPOSITES})}")


def group_of(column: str) -> str:
    return _COLUMN_GROUP[column]


def columns_of(name: str) -> tuple[str, ...]:
    """Columns of a group (leaf or composite) in canonical (serving) order."""
    want = {c for leaf in expand(name) for c in LEAVES[leaf].columns}
    return tuple(c for c in feature_columns_all() if c in want)


def feature_columns_all() -> tuple[str, ...]:
    """Every column the registry knows, in the order a Settings with everything on would produce
    (second-pass columns last)."""
    return _columns(lambda g: True, "second")


def _columns(on, stage: str) -> tuple[str, ...]:
    out: list[str] = list(BASE_COLUMNS)
    for name in _OPTIONAL_ORDER:
        if on(LEAVES[name]):
            out += LEAVES[name].columns
    if stage == "second":
        out += SECOND_COLUMNS
    return tuple(out)


def resolve_drop(items: Iterable[str]) -> frozenset[str]:
    """Columns removed by a ``drop_features`` list.

    Each item is a column name, a group name (``graph``), or ``-group``. A bare name that is both a
    column and a group (``ppr``, ``coherence`` is not: the group is ``csr_coherence``) is the column;
    the ``-`` prefix always selects the group.
    """
    out: set[str] = set()
    for it in items:
        if not it:
            continue
        if not it.startswith("-") and it in ALL_COLUMNS:
            out.add(it)
        elif it.startswith("-") or it in LEAVES or it in COMPOSITES:
            out.update(c for leaf in expand(it) for c in LEAVES[leaf].columns)
        else:
            raise ValueError(
                f"drop_features: {it!r} is neither a feature column nor a feature group"
            )
    return frozenset(out)


def feature_columns(s, stage: str = "full") -> tuple[str, ...]:
    """Ranker input columns for ``Settings`` ``s`` (``stage`` "full" or "second"); drops applied."""
    names = _columns(lambda g: g.active(s), stage)
    drop = resolve_drop(s.drop_features) if s.drop_features else frozenset()
    return tuple(c for c in names if c not in drop)


def active_groups(s) -> tuple[str, ...]:
    """Leaf groups present in the columns of ``s`` (after drops), in column order."""
    cols = set(feature_columns(s))
    return tuple(
        n for n, g in LEAVES.items() if g.stage != "second" and g.columns and cols & set(g.columns)
    )


# ----- ablation helpers: "-graph", "+gnn" on a Settings ---------------------------------------------
def switch_off(s, name: str):
    """``s`` with group ``name`` removed from the ranker input (``drop_features`` gets the columns)."""
    leaves = expand(name)
    drop = tuple(dict.fromkeys(s.drop_features + tuple(f"-{leaf}" for leaf in leaves)))
    return dataclasses.replace(s, drop_features=drop)


def switch_on(s, name: str, artefacts: dict[str, str] | None = None):
    """``s`` with group ``name`` produced and kept: sets the activating Settings field (artefact paths
    from ``artefacts`` or the group's conventional location) and removes it from ``drop_features``."""
    artefacts = artefacts or {}
    changes: dict = {}
    for leaf in expand(name):
        g = LEAVES[leaf]
        for dep in g.needs:
            s = switch_on(s, dep, artefacts)
        if g.setting is None or g.active(dataclasses.replace(s, **changes)):
            continue
        if g.member_of:
            cur = changes.get(g.setting, getattr(s, g.setting))
            changes[g.setting] = tuple(
                sorted({*cur, g.member_of}, key=list(GRAPH_EXTRA_GROUPS).index)
            )
        elif g.setting in ("doc_context", "coref", "stage1_score"):
            changes[g.setting] = True
        else:
            path = artefacts.get(g.setting) or artefacts.get(leaf) or g.default_artefact
            if not path:
                raise ValueError(f"+{name}: set {g.setting} (no default location)")
            changes[g.setting] = path
    s = dataclasses.replace(s, **changes)
    # an earlier "-name" must not cancel this "+name"
    leaves = set(expand(name))
    keep = tuple(
        d
        for d in s.drop_features
        if not (d.startswith("-") and set(expand(d)) <= leaves)
        and not (d in ALL_COLUMNS and group_of(d) in leaves)
    )
    return dataclasses.replace(s, drop_features=keep)


# ----- export ------------------------------------------------------------------------------------------
def export(s=None) -> dict:
    """The registry as plain data (JSON-serialisable): groups, composites, canonical column order."""
    out = {
        "schema": 1,
        "columns": list(feature_columns_all()),
        "cheap_columns": list(CHEAP_COLUMNS),
        "groups": {
            n: {
                "columns": list(g.columns),
                "stage": g.stage,
                "setting": g.setting,
                "graph_extra_key": g.member_of,
                "artefact": g.artefact,
                "needs": list(g.needs),
                "doc": g.doc,
            }
            for n, g in LEAVES.items()
        },
        "composites": {n: list(m) for n, m in COMPOSITES.items()},
        "order": ["BASE"] + list(_OPTIONAL_ORDER) + ["second_pass"],
    }
    if s is not None:
        out["active"] = list(active_groups(s))
        out["features"] = list(feature_columns(s))
    return out


def write_json(path: str | Path, s=None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(export(s), indent=1))
    return path
