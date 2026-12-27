//! Optional ranker groups beyond the team flags: `pagerank`, `ppr`, `gnn_sim`, `gnn_coh` and `types`
//! (config D). Each is on when its arrays are passed to the engine; the model card decides which
//! columns are used.

use crate::coh::{self, Emb};
use crate::context_cols::{self, TypeSets, GNN_COH, GNN_SIM, TYPES};
use crate::engine::{view, view2};
use crate::graph_extra::{self, Graphs, PAGERANK, PPR};
use crate::mention::{self, Layer};
use crate::perf;
use half::f16;
use model2vec_rs::model::StaticModel;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

struct Ppr {
    rev_indptr: &'static [i64],
    rev_indices: &'static [i32],
    iters: usize,
    alpha: f64,
}

struct Gnn {
    z: Emb,
    has: &'static [bool],
    tower: Option<(Layer, Layer)>,
    window: usize,
}

struct Types {
    sets: TypeSets,
    mlp: (Layer, Layer),
    window: usize,
}

/// Settings of the optional groups (from the ranker card, passed by `engines.rust.make_engine`).
pub struct ExtraCfg {
    pub ppr_iters: usize,
    pub ppr_alpha: f64,
    pub gnn_window: usize,
    pub type_window: usize,
    pub mention_model_dir: Option<String>,
    /// the dense stage's context vectors are the same window with the same model
    pub reuse_window: bool,
}

pub struct Extras {
    pagerank: Option<(&'static [f32], usize)>,
    ppr: Option<Ppr>,
    gnn: Option<Gnn>,
    types: Option<Types>,
    model: Option<StaticModel>,
    reuse_window: bool,
}

pub struct Ctx<'a> {
    pub text: &'a str,
    pub mentions: &'a [(usize, usize)],
    pub n_mentions: usize,
    pub window_vecs: Option<&'a [f32]>,
    pub dense_chars: usize,
    pub pairs: &'a [(usize, i32)],
    pub groups: &'a [(usize, usize)],
    pub pv: &'a [f64],
    pub indptr: &'static [i32],
    pub indices: &'static [i32],
    pub max_out_degree: Option<usize>,
}

fn layer(d: &Bound<'_, PyDict>, w: &str, b: &str, keep: &mut Vec<Py<PyAny>>) -> PyResult<Layer> {
    let (w, inp, out) = view2::<f32>(d, w, keep)?;
    let b = view::<f32>(d, b, keep)?;
    if b.len() != out {
        return Err(PyValueError::new_err(
            "layer bias and weights differ in width",
        ));
    }
    Ok(Layer { w, b, inp, out })
}

/// Offsets of a CSR over `nnz` values: start at 0, never decrease, end at `nnz`.
fn csr_ok(indptr: &[i64], nnz: usize) -> bool {
    indptr.first().is_none_or(|&a| a == 0)
        && indptr.windows(2).all(|w| w[0] <= w[1])
        && indptr.last().is_none_or(|&b| b as usize == nnz)
}

fn bad(msg: &str) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

impl Extras {
    /// Artefact arrays are validated here so that lookups while annotating cannot index out of range.
    pub fn new(d: &Bound<'_, PyDict>, cfg: ExtraCfg, keep: &mut Vec<Py<PyAny>>) -> PyResult<Self> {
        let pagerank = if d.contains("pagerank")? {
            let rev = view::<i64>(d, "rev_indptr", keep)?;
            Some((
                view::<f32>(d, "pagerank", keep)?,
                rev.len().saturating_sub(1),
            ))
        } else {
            None
        };
        let ppr = if d.contains("rev_indices")? {
            let p = Ppr {
                rev_indptr: view(d, "rev_indptr", keep)?,
                rev_indices: view(d, "rev_indices", keep)?,
                iters: cfg.ppr_iters,
                alpha: cfg.ppr_alpha,
            };
            if !csr_ok(p.rev_indptr, p.rev_indices.len()) || p.rev_indices.iter().any(|&v| v < 0) {
                return Err(bad("reverse CSR (rev_indptr / rev_indices) is malformed"));
            }
            Some(p)
        } else {
            None
        };
        let gnn = if d.contains("gnn_vectors")? {
            let (vecs, rows, dim) = view2::<f16>(d, "gnn_vectors", keep)?;
            let tower = if d.contains("gnn_w1")? {
                let t = (
                    layer(d, "gnn_w1", "gnn_b1", keep)?,
                    layer(d, "gnn_w2", "gnn_b2", keep)?,
                );
                if t.1.out != dim || t.0.out != t.1.inp {
                    return Err(PyValueError::new_err(
                        "GNN tower shapes do not fit the vectors",
                    ));
                }
                Some(t)
            } else {
                None
            };
            Some(Gnn {
                z: Emb { vecs, rows, d: dim },
                has: view(d, "gnn_has", keep)?,
                tower,
                window: cfg.gnn_window,
            })
        } else {
            None
        };
        let types = if d.contains("type_indptr")? {
            let mlp = (
                layer(d, "typer_w1", "typer_b1", keep)?,
                layer(d, "typer_w2", "typer_b2", keep)?,
            );
            if mlp.0.out != mlp.1.inp {
                return Err(PyValueError::new_err("typer layer shapes do not chain"));
            }
            let sets = TypeSets {
                indptr: view(d, "type_indptr", keep)?,
                indices: view(d, "type_indices", keep)?,
            };
            if !csr_ok(sets.indptr, sets.indices.len()) {
                return Err(bad("type CSR (type_indptr / type_indices) is malformed"));
            }
            let k = mlp.1.out;
            if let Some(&j) = sets.indices.iter().find(|&&j| j < 0 || j as usize >= k) {
                return Err(PyValueError::new_err(format!(
                    "type id {j} is outside the typer's {k} types"
                )));
            }
            Some(Types {
                sets,
                mlp,
                window: cfg.type_window,
            })
        } else {
            None
        };
        let needs_model = types.is_some() || gnn.as_ref().is_some_and(|g| g.tower.is_some());
        let model = match (&cfg.mention_model_dir, needs_model) {
            (Some(dir), true) => Some(
                StaticModel::from_pretrained(dir, None, None, None)
                    .map_err(|e| PyValueError::new_err(format!("model2vec model '{dir}': {e}")))?,
            ),
            (None, true) => {
                return Err(PyValueError::new_err(
                    "gnn_sim and types need a local model2vec directory (mention_model_dir)",
                ))
            }
            _ => None,
        };
        if let Some(m) = &model {
            let inp = 4 * m.dim();
            let bad_t = types.as_ref().is_some_and(|t| t.mlp.0.inp != inp);
            let bad_g = gnn
                .as_ref()
                .and_then(|g| g.tower.as_ref())
                .is_some_and(|t| t.0.inp != inp);
            if bad_t || bad_g {
                return Err(PyValueError::new_err(
                    "typer / GNN tower input width differs from 4 x the encoder dimension",
                ));
            }
        }
        Ok(Extras {
            pagerank,
            ppr,
            gnn,
            types,
            model,
            reuse_window: cfg.reuse_window,
        })
    }

    /// Column names this configuration computes.
    pub fn names(&self) -> Vec<&'static str> {
        let mut v = Vec::new();
        if self.pagerank.is_some() {
            v.extend(PAGERANK);
        }
        if self.ppr.is_some() {
            v.extend(PPR);
        }
        if let Some(g) = &self.gnn {
            if g.tower.is_some() {
                v.extend(GNN_SIM);
            }
            v.extend(GNN_COH);
        }
        if self.types.is_some() {
            v.extend(TYPES);
        }
        v
    }

    fn encode(&self, cx: &Ctx, window: usize) -> Vec<f32> {
        let model = self.model.as_ref().expect("mention model");
        let wv = cx
            .window_vecs
            .filter(|_| self.reuse_window && window == cx.dense_chars);
        mention::encode(model, cx.text, cx.mentions, window, wv)
    }

    /// The columns of every loaded group whose name is in `want`.
    pub fn columns(&self, cx: &Ctx, want: &[&str]) -> Vec<(&'static str, Vec<f64>)> {
        let on = |names: &[&str]| names.iter().any(|n| want.contains(n));
        let mut out: Vec<(&'static str, Vec<f64>)> = Vec::new();
        let mut put = |names: &[&'static str], cols: Vec<Vec<f64>>| {
            out.extend(names.iter().copied().zip(cols));
        };
        let t = perf::start();
        let ent: Vec<i32> = cx.pairs.iter().map(|p| p.1).collect();
        if let Some((pr, n)) = self.pagerank.filter(|_| on(&PAGERANK)) {
            put(
                &PAGERANK,
                graph_extra::pagerank_cols(pr, n, &ent, cx.groups).into(),
            );
        }
        if let Some(p) = self.ppr.as_ref().filter(|_| on(&PPR)) {
            let g = Graphs {
                indptr: cx.indptr,
                indices: cx.indices,
                rev_indptr: p.rev_indptr,
                rev_indices: p.rev_indices,
                cap: cx.max_out_degree,
            };
            let cm: Vec<usize> = cx.pairs.iter().map(|p| p.0).collect();
            let cols = graph_extra::ppr_cols(
                &g,
                &ent,
                &cm,
                cx.pv,
                cx.groups,
                cx.n_mentions,
                p.iters,
                p.alpha,
            );
            put(&PPR, cols.into());
        }
        perf::end(perf::S2_GRAPH_EXTRA, t);
        let t = perf::start();
        let mut enc: Option<(usize, Vec<f32>)> = None;
        if let Some(g) = &self.gnn {
            if let Some((l1, l2)) = g.tower.as_ref().filter(|_| on(&GNN_SIM)) {
                let x = self.encode(cx, g.window);
                let ctx = mention::tower(l1, l2, &x, cx.mentions.len());
                enc = Some((g.window, x));
                put(
                    &GNN_SIM,
                    context_cols::gnn_sim_cols(&g.z, g.has, &ctx, cx.pairs, cx.groups).into(),
                );
            }
            if on(&GNN_COH) {
                let cols = coh::coherence(&g.z, cx.pairs, cx.groups, cx.pv, cx.n_mentions);
                put(&GNN_COH, cols.into());
            }
        }
        perf::end(perf::S2_GNN, t);
        let t = perf::start();
        if let Some(t) = self.types.as_ref().filter(|_| on(&TYPES)) {
            let x = match enc {
                Some((w, x)) if w == t.window => x,
                _ => self.encode(cx, t.window),
            };
            let n = cx.mentions.len();
            let prob = mention::typer(&t.mlp.0, &t.mlp.1, &x, n);
            let cols = context_cols::type_cols(&prob, t.mlp.1.out, &t.sets, cx.pairs, cx.groups);
            put(&TYPES, cols.into());
        }
        perf::end(perf::S2_TYPES, t);
        out
    }
}
