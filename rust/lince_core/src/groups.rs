//! Ranker column lists and the registry groups the engine computes as a unit.

use crate::context_cols::{GNN_COH, GNN_SIM, TYPES};
use crate::graph_extra::{PAGERANK, PPR};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;

/// Column order of `Disambiguator.CHEAP_FEATURES` / `FEATURES` (checked against the model cards in Python).
pub const CHEAP: [&str; 23] = [
    "prior",
    "log_prior",
    "prior_rank",
    "prior_rel",
    "src_exact",
    "src_fuzzy",
    "src_prior",
    "src_partial",
    "string_sim",
    "log_indegree",
    "n_candidates",
    "mention_chars",
    "mention_tokens",
    "n_mentions",
    "indegree_rank",
    "entity_coarse",
    "mention_tag",
    "type_match",
    "dense_sim",
    "dense_rank",
    "dense_gap",
    "has_description",
    "src_dense",
];
pub const FULL: [&str; 30] = [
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
];

pub const TEAM: [&str; 4] = [
    "cand_is_team",
    "mention_team_share",
    "doc_sportiness",
    "doc_digits",
];
pub const DOC: [&str; 2] = ["doc_sim", "doc_sim_gap"];
pub const STAGE1: [&str; 2] = ["stage1_score", "stage1_gap"];
pub const COREF: [&str; 6] = [
    "coref_has",
    "coref_cand",
    "coref_prior",
    "coref_rank",
    "coref_added",
    "coref_tokens",
];
pub const COREF_MODEL: [&str; 1] = ["coref_p"];
pub const CSR_COHERENCE: [&str; 2] = ["coherence", "coherence_gap"];
pub const HITS: [&str; 2] = ["hits_auth", "local_pagerank"];
pub const KGE: [&str; 3] = ["kge_coh", "kge_coh_w", "kge_gap"];

/// Leaf groups of `features/registry.py` the engine computes as a unit, skipping one whose columns
/// the ranker card does not list.
pub const GROUPS: [(&str, &[&str]); 13] = [
    ("coref", &COREF),
    ("coref_model", &COREF_MODEL),
    ("csr_coherence", &CSR_COHERENCE),
    ("hits", &HITS),
    ("kge", &KGE),
    ("team", &TEAM),
    ("doc_context", &DOC),
    ("stage1", &STAGE1),
    ("pagerank", &PAGERANK),
    ("ppr", &PPR),
    ("gnn_sim", &GNN_SIM),
    ("gnn_coh", &GNN_COH),
    ("types", &TYPES),
];

/// Refuse a feature registry whose groups differ from the engine's, or none with a card's feature
/// list: skipping a group by the engine's own column lists would otherwise drop a column the
/// registry moved into it.
pub fn check_groups(reg: Option<&HashMap<String, Vec<String>>>, card: bool) -> PyResult<()> {
    let Some(reg) = reg else {
        return match card {
            true => Err(PyValueError::new_err(
                "ranker_features needs feature_groups (the registry's groups)",
            )),
            false => Ok(()),
        };
    };
    for (name, cols) in GROUPS {
        let got = reg
            .get(name)
            .map(|v| v.iter().map(String::as_str).collect::<Vec<_>>());
        if got.as_deref() != Some(cols) {
            return Err(PyValueError::new_err(format!(
                "feature registry group '{name}' is {got:?}, the engine computes {cols:?}"
            )));
        }
    }
    Ok(())
}

/// Groups with at least one column in the ranker card; the others are not computed.
pub struct Need {
    pub coherence: bool,
    pub hits: bool,
    pub kge: bool,
    pub team: bool,
    pub doc: bool,
}

impl Need {
    pub fn of(ranker_names: &[&str]) -> Need {
        let lists = |cols: &[&str]| ranker_names.iter().any(|n| cols.contains(n));
        Need {
            coherence: lists(&CSR_COHERENCE),
            hits: lists(&HITS),
            kge: lists(&KGE),
            team: lists(&TEAM),
            doc: lists(&DOC),
        }
    }
}
