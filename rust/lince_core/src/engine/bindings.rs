use super::coref::{CorefCfg, Links, PAIR_FEATURES};
use super::dense::load_prefix;
use super::{char_spans, tag_codes, utf8, view, view2, Arrays, Cfg, Dense, Engine, Offs, Pipe};
use crate::coh::Emb;
use crate::extras::{ExtraCfg, Extras};
use crate::gbdt::Gbdt;
use crate::groups::{check_groups, Need, CHEAP, COREF, COREF_MODEL, DOC, FULL, STAGE1, TEAM};
use crate::perf::Caches;
use half::f16;
use model2vec_rs::model::StaticModel;
use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pymethods)]
#[pymethods]
impl Engine {
    /// `arrays`: name -> 1-d numpy array. Arrow arrays are passed as `<name>_offsets` / `<name>_data`
    /// (int32 or int64 offsets, uint8 data) for `l_text` and `uri`.
    #[new]
    #[pyo3(signature = (arrays, prior_k=30, common_entities=true, heuristic_expansion=true,
                        threshold_trigram=0.87, search_limit=100, fuzzy_kind=0, model_dir=None, dense_k=0,
                        dense_pool=50_000, dense_pop=0.05, dense_gate=0.9, context_chars=150, ranker_json=None,
                        prune_json=None, prune_k=10, max_out_degree=None, ranker_features=None,
                        prune_features=None, doc_context=false, ppr_iters=8, ppr_alpha=0.85,
                        gnn_window=150, type_window=150, mention_model_dir=None, feature_groups=None,
                        coref=false, coref_k=5, coref_links="subset", coref_threshold=0.5, pair_json=None))]
    fn new(
        arrays: &Bound<'_, PyDict>,
        prior_k: usize,
        common_entities: bool,
        heuristic_expansion: bool,
        threshold_trigram: f64,
        search_limit: usize,
        fuzzy_kind: i8,
        model_dir: Option<String>,
        dense_k: usize,
        dense_pool: usize,
        dense_pop: f64,
        dense_gate: f64,
        context_chars: usize,
        ranker_json: Option<String>,
        prune_json: Option<String>,
        prune_k: usize,
        max_out_degree: Option<usize>,
        ranker_features: Option<Vec<String>>,
        prune_features: Option<Vec<String>>,
        doc_context: bool,
        ppr_iters: usize,
        ppr_alpha: f64,
        gnn_window: usize,
        type_window: usize,
        mention_model_dir: Option<String>,
        feature_groups: Option<HashMap<String, Vec<String>>>,
        coref: bool,
        coref_k: usize,
        coref_links: &str,
        coref_threshold: f64,
        pair_json: Option<String>,
    ) -> PyResult<Self> {
        check_groups(feature_groups.as_ref(), ranker_features.is_some())?;
        let reuse_window = mention_model_dir.is_some() && mention_model_dir == model_dir;
        let mut k: Vec<Py<PyAny>> = Vec::new();
        let a = Arrays {
            key_hash: view(arrays, "key_hash", &mut k)?,
            key_lid: view(arrays, "key_lid", &mut k)?,
            l_entity: view(arrays, "l_entity", &mut k)?,
            l_kind: view(arrays, "l_kind", &mut k)?,
            l_len: view(arrays, "l_len", &mut k)?,
            l_text: utf8(arrays, "l_text", &mut k)?,
            tok_hash: view(arrays, "tok_hash", &mut k)?,
            tok_ptr: view(arrays, "tok_ptr", &mut k)?,
            tok_lid: view(arrays, "tok_lid", &mut k)?,
            redirect_to: view(arrays, "redirect_to", &mut k)?,
            is_disamb: view(arrays, "is_disamb", &mut k)?,
            type_flag: view(arrays, "type_flag", &mut k)?,
            pem_hash: view(arrays, "pem_hash", &mut k)?,
            pem_entity: view(arrays, "pem_entity", &mut k)?,
            pem_p: view(arrays, "pem_p", &mut k)?,
            in_degree: view(arrays, "in_degree", &mut k)?,
        };
        let uri = utf8(arrays, "uri", &mut k)?;
        if a.pem_hash.len() != a.pem_entity.len() || a.pem_hash.len() != a.pem_p.len() {
            return Err(PyValueError::new_err("pem arrays differ in length"));
        }
        if a.is_disamb.len() != a.redirect_to.len() || a.type_flag.len() != a.redirect_to.len() {
            return Err(PyValueError::new_err("entity fact arrays differ in length"));
        }
        // `dense_vectors` (f16 [n, d]) + `dense_has` are given with `model_dir` (a local model2vec directory)
        let dense = match model_dir {
            None => None,
            Some(dir) => {
                let (vecs, rows, d) = view2::<f16>(arrays, "dense_vectors", &mut k)?;
                let model = StaticModel::from_pretrained(&dir, None, None, None)
                    .map_err(|e| PyValueError::new_err(format!("model2vec model '{dir}': {e}")))?;
                if model.dim() != d {
                    return Err(PyValueError::new_err(
                        "model dimension differs from dense_vectors",
                    ));
                }
                let has = view::<bool>(arrays, "dense_has", &mut k)?;
                let pre = load_prefix(&dir, &model);
                Some(Dense {
                    model,
                    vecs,
                    has,
                    rows,
                    d,
                    k: dense_k,
                    pool: dense_pool.max(1),
                    pop: dense_pop,
                    gate: dense_gate,
                    chars: context_chars,
                    pre,
                })
            }
        };
        let load = |p: &str| -> PyResult<Gbdt> {
            let t = std::fs::read_to_string(p)
                .map_err(|e| PyValueError::new_err(format!("{p}: {e}")))?;
            Gbdt::parse(&t).map_err(|e| PyValueError::new_err(format!("{p}: {e}")))
        };
        let coref = if coref {
            let links = match coref_links {
                "subset" => Links::Subset,
                "tokens" => Links::Tokens,
                "model" => Links::Model,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "coref_links: unknown {other:?}"
                    )))
                }
            };
            let model = match (&pair_json, links) {
                (Some(p), Links::Model) => Some(load(p)?),
                (None, Links::Model) => {
                    return Err(PyValueError::new_err("coref_links 'model' needs pair_json"))
                }
                _ => None,
            };
            if model
                .as_ref()
                .is_some_and(|m| m.n_features() > PAIR_FEATURES)
            {
                return Err(PyValueError::new_err(
                    "pair model uses more than the pair features",
                ));
            }
            Some(CorefCfg {
                k: coref_k,
                links,
                threshold: coref_threshold,
                model,
            })
        } else {
            None
        };
        let pipe = match ranker_json {
            None => None,
            Some(rj) => {
                let kge = if arrays.contains("kge_vectors")? {
                    let (vecs, rows, d) = view2::<f16>(arrays, "kge_vectors", &mut k)?;
                    Some(Emb { vecs, rows, d })
                } else {
                    None
                };
                let pr = match &prune_json {
                    Some(p) => Some(load(p)?),
                    None => None,
                };
                let ranker = load(&rj)?;
                let team = if arrays.contains("team_flags")? {
                    Some(view::<u8>(arrays, "team_flags", &mut k)?)
                } else {
                    None
                };
                if doc_context && dense.is_none() {
                    return Err(PyValueError::new_err(
                        "doc_context needs the dense stage (dense_path/model_dir)",
                    ));
                }
                let mut avail: Vec<&'static str> = FULL.to_vec();
                if team.is_some() {
                    avail.extend(TEAM);
                }
                if doc_context {
                    avail.extend(DOC);
                }
                let extras = Extras::new(
                    arrays,
                    ExtraCfg {
                        ppr_iters,
                        ppr_alpha,
                        gnn_window,
                        type_window,
                        mention_model_dir,
                        reuse_window,
                    },
                    &mut k,
                )?;
                avail.extend(extras.names());
                if pr.is_some() {
                    avail.extend(STAGE1);
                }
                if let Some(c) = &coref {
                    avail.extend(COREF);
                    if c.links == Links::Model {
                        avail.extend(COREF_MODEL);
                    }
                }
                let ranker_names = resolve(ranker_features, &FULL, &avail, "ranker")?;
                let prune_names = resolve(prune_features, &CHEAP, &CHEAP, "prune")?;
                if ranker.n_features() > ranker_names.len()
                    || pr
                        .as_ref()
                        .is_some_and(|g| g.n_features() > prune_names.len())
                {
                    return Err(PyValueError::new_err(
                        "model uses more features than its card lists",
                    ));
                }
                let stage1 = ranker_names.iter().any(|n| STAGE1.contains(n));
                let need = Need::of(&ranker_names);
                Some(Pipe {
                    indptr: view(arrays, "indptr", &mut k)?,
                    indices: view(arrays, "indices", &mut k)?,
                    coarse: view(arrays, "coarse_types", &mut k)?,
                    kge,
                    prune: pr,
                    ranker,
                    prune_names,
                    ranker_names,
                    team,
                    doc_context,
                    extras,
                    prune_k,
                    max_out_degree,
                    stage1,
                    need,
                })
            }
        };
        Ok(Engine {
            _keep: k,
            uri,
            a,
            dense,
            pipe,
            caches: Caches::new(),
            pools: std::sync::Mutex::new(HashMap::new()),
            cfg: Cfg {
                prior_k,
                common_entities,
                heuristic_expansion,
                threshold: threshold_trigram,
                search_limit,
                fuzzy_kind,
                coref,
            },
        })
    }

    /// `Disambiguator.run` (ranker, two-stage, graph_mode fast): per mention `(entity id or -1, score)`.
    /// `mentions` are `(start, end, tag)` with code-point offsets and tag in PER/LOC/ORG/MISC or None.
    #[pyo3(signature = (doc_text, mentions))]
    fn annotate(
        &self,
        py: Python<'_>,
        doc_text: &str,
        mentions: Vec<(usize, usize, Option<String>)>,
    ) -> PyResult<Vec<(i64, f64)>> {
        if self.pipe.is_none() {
            return Err(PyValueError::new_err(
                "engine built without the ranking pipeline (ranker_json)",
            ));
        }
        let spans: Vec<(usize, usize)> = mentions.iter().map(|m| (m.0, m.1)).collect();
        let tags = tag_codes(&mentions);
        let (best, _) = py.detach(|| self.annotate_impl(doc_text, &spans, &tags, false));
        Ok(best.into_iter().map(|(e, s)| (e as i64, s)).collect())
    }

    /// Like `annotate` with URIs (None when the mention has no candidate).
    #[pyo3(signature = (doc_text, mentions))]
    fn annotate_uris(
        &self,
        py: Python<'_>,
        doc_text: &str,
        mentions: Vec<(usize, usize, Option<String>)>,
    ) -> PyResult<Vec<(Option<String>, f64)>> {
        let r = self.annotate(py, doc_text, mentions)?;
        r.into_iter()
            .map(|(e, s)| {
                if e < 0 {
                    Ok((None, s))
                } else {
                    self.uri(e as usize).map(|u| (Some(u), s))
                }
            })
            .collect()
    }

    /// Intermediates of `annotate` for parity tests: dict with pairs1/x1 (stage 1, only when pruning
    /// ran), kept (per-mention candidates after pruning), pairs2/x2 (stage 2), scores, best.
    #[pyo3(signature = (doc_text, mentions))]
    fn annotate_debug<'py>(
        &self,
        py: Python<'py>,
        doc_text: &str,
        mentions: Vec<(usize, usize, Option<String>)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if self.pipe.is_none() {
            return Err(PyValueError::new_err(
                "engine built without the ranking pipeline (ranker_json)",
            ));
        }
        let spans: Vec<(usize, usize)> = mentions.iter().map(|m| (m.0, m.1)).collect();
        let tags = tag_codes(&mentions);
        let (_, tr) = py.detach(|| self.annotate_impl(doc_text, &spans, &tags, true));
        let tr = tr.unwrap();
        let d = PyDict::new(py);
        let mat = |v: Vec<f64>, c: usize| -> PyResult<Bound<'py, PyArray2<f64>>> {
            let r = if c == 0 { 0 } else { v.len() / c };
            PyArray1::from_vec(py, v).reshape([r, c])
        };
        d.set_item("pairs1", tr.pairs1)?;
        let pipe = self.pipe.as_ref().unwrap();
        d.set_item("x1", mat(tr.x1, pipe.prune_names.len())?)?;
        d.set_item("kept", tr.kept)?;
        d.set_item("pairs2", tr.pairs2)?;
        d.set_item("x2", mat(tr.x2, pipe.ranker_names.len())?)?;
        d.set_item("scores", PyArray1::from_vec(py, tr.scores))?;
        d.set_item("best", tr.best)?;
        Ok(d)
    }

    /// Drops the label-level caches (a new generation id invalidates anything still in flight).
    fn clear_cache(&self) {
        self.caches.clear();
    }

    /// Hit/miss counters and sizes of the three caches (phase = exact/fuzzy search, prior, dense pool);
    /// `reset=True` zeroes the counters.
    #[pyo3(signature = (reset=false))]
    fn cache_stats<'py>(&self, py: Python<'py>, reset: bool) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let take = |a: &std::sync::atomic::AtomicU64| {
            if reset {
                a.swap(0, Relaxed)
            } else {
                a.load(Relaxed)
            }
        };
        for (name, h, m, len) in [
            (
                "phase",
                &self.caches.phase.hits,
                &self.caches.phase.misses,
                self.caches.phase.len(),
            ),
            (
                "prior",
                &self.caches.prior.hits,
                &self.caches.prior.misses,
                self.caches.prior.len(),
            ),
            (
                "pool",
                &self.caches.pool.hits,
                &self.caches.pool.misses,
                self.caches.pool.len(),
            ),
        ] {
            let e = PyDict::new(py);
            e.set_item("hits", take(h))?;
            e.set_item("misses", take(m))?;
            e.set_item("entries", len)?;
            d.set_item(name, e)?;
        }
        d.set_item("generation", self.caches.gen.load(Relaxed))?;
        Ok(d)
    }

    /// `annotate` for many documents on a rayon pool of `threads` threads (default: all cores) inside one GIL
    /// release. `docs` = [(text, [(start, end, tag)])]; returns one result list per document, in order.
    #[pyo3(signature = (docs, threads=None))]
    fn annotate_batch(
        &self,
        py: Python<'_>,
        docs: Vec<(String, Vec<(usize, usize, Option<String>)>)>,
        threads: Option<usize>,
    ) -> PyResult<Vec<Vec<(i64, f64)>>> {
        use rayon::prelude::*;
        if self.pipe.is_none() {
            return Err(PyValueError::new_err(
                "engine built without the ranking pipeline (ranker_json)",
            ));
        }
        let nt = threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
            .max(1);
        let pool = {
            let mut g = self.pools.lock().unwrap();
            match g.get(&nt) {
                Some(p) => p.clone(),
                None => {
                    let p = Arc::new(
                        rayon::ThreadPoolBuilder::new()
                            .num_threads(nt)
                            .build()
                            .map_err(|e| PyValueError::new_err(e.to_string()))?,
                    );
                    g.insert(nt, p.clone());
                    p
                }
            }
        };
        let out = py.detach(|| {
            pool.install(|| {
                docs.par_iter()
                    .map(|(text, ments)| {
                        let spans: Vec<(usize, usize)> = ments.iter().map(|m| (m.0, m.1)).collect();
                        let tags = tag_codes(ments);
                        let (best, _) = self.annotate_impl(text, &spans, &tags, false);
                        best.into_iter()
                            .map(|(e, s)| (e as i64, s))
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            })
        });
        Ok(out)
    }

    fn n_entities(&self) -> usize {
        self.a.redirect_to.len()
    }

    /// URI of an entity of the base snapshot (phase 1 does not use it; kept for the server).
    fn uri(&self, e: usize) -> PyResult<String> {
        let n = match &self.uri.off {
            Offs::I32(o) => o.len(),
            Offs::I64(o) => o.len(),
        };
        if e + 1 >= n {
            return Err(PyValueError::new_err("entity id out of range"));
        }
        Ok(self.uri.get(e).to_string())
    }

    /// Returns `(per_mention, seeds, priors, meta, qvec)`; qvec is a float32 [n_mentions, d] array of
    /// the L2-normalised context embeddings (None without a dense model). Rest:: priors maps `(mention, entity) -> p(e|m)`;
    /// meta lists `(mention, entity, flags, best_sim)` for every candidate pair in per-mention order
    /// (flags: 1 exact, 2 fuzzy, 4 prior; best_sim = -1.0 when no string match).
    #[pyo3(signature = (doc_text, mentions))]
    #[allow(clippy::type_complexity)]
    fn candidates<'py>(
        &self,
        py: Python<'py>,
        doc_text: &str,
        mentions: Vec<(usize, usize)>,
    ) -> PyResult<(
        Vec<Vec<i32>>,
        Vec<i32>,
        Bound<'py, PyDict>,
        Vec<(usize, i32, u8, f64)>,
        Option<Bound<'py, PyArray2<f32>>>,
    )> {
        let ((per, seeds, priors, meta, _), qv) = py.detach(|| {
            let spans = char_spans(doc_text, &mentions);
            let qv = self
                .dense
                .as_ref()
                .map(|dn| self.encode(dn, doc_text, &mentions));
            let tags = vec![0u8; mentions.len()];
            (
                self.run(doc_text, &spans, &tags, &mentions, qv.as_deref()),
                qv,
            )
        });
        let qvec = match (qv, &self.dense) {
            (Some(v), Some(dn)) => Some(PyArray1::from_vec(py, v).reshape([mentions.len(), dn.d])?),
            _ => None,
        };
        let d = PyDict::new(py);
        for (i, e, p) in priors {
            d.set_item((i, e), p)?;
        }
        Ok((per, seeds, d, meta, qvec))
    }
}

/// Feature list of a model card (default `dflt`), each name must be one of `avail`; unknown names are refused.
fn resolve(
    given: Option<Vec<String>>,
    dflt: &[&'static str],
    avail: &[&'static str],
    what: &str,
) -> PyResult<Vec<&'static str>> {
    match given {
        None => Ok(dflt.to_vec()),
        Some(v) => v
            .iter()
            .map(|n| {
                avail.iter().find(|a| **a == n.as_str()).copied().ok_or_else(|| {
                    PyValueError::new_err(format!("{what} model feature '{n}' is not computed by the engine (unknown, or its data is not loaded)"))
                })
            })
            .collect(),
    }
}
