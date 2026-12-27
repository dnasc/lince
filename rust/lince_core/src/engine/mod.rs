//! The Rust engine, a port of the Python `Disambiguator`.
//!
//! The arrays are owned by Python (numpy arrays / Arrow buffers viewed as numpy arrays); the engine
//! keeps strong references to them and reads them through `&'static` slices. They must not be
//! mutated or resized while the engine lives (the MemIndex arrays are immutable snapshots).

mod annotate;
mod bindings;
mod candidates;
mod coref;
mod dense;
mod features;

use crate::coh::Emb;
use crate::extras::Extras;
use crate::gbdt::Gbdt;
use crate::groups::Need;
use crate::perf::Caches;
use half::f16;
use model2vec_rs::model::{StaticModel, StaticTokenizer};
use numpy::{Element, PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;
use std::sync::Arc;

const TYPE_OTHER: i8 = 2;
const F_EXACT: u8 = 1;
const F_FUZZY: u8 = 2;
const F_PRIOR: u8 = 4;
const F_DENSE: u8 = 16; // 8 is reserved for 'partial' (as the Python feature order)

enum Offs {
    I32(&'static [i32]),
    I64(&'static [i64]),
}

/// Arrow utf8/large_utf8 array: offsets + data buffer.
struct Utf8 {
    off: Offs,
    data: &'static [u8],
}

impl Utf8 {
    fn get(&self, i: usize) -> &'static str {
        let (a, b) = match &self.off {
            Offs::I32(o) => (o[i] as usize, o[i + 1] as usize),
            Offs::I64(o) => (o[i] as usize, o[i + 1] as usize),
        };
        std::str::from_utf8(&self.data[a..b]).unwrap_or("")
    }
}

struct Arrays {
    key_hash: &'static [u64],
    key_lid: &'static [i32],
    l_entity: &'static [i32],
    l_kind: &'static [i8],
    l_len: &'static [i32],
    l_text: Utf8,
    tok_hash: &'static [u64],
    tok_ptr: &'static [i64],
    tok_lid: &'static [i32],
    redirect_to: &'static [i32],
    is_disamb: &'static [bool],
    type_flag: &'static [i8],
    pem_hash: &'static [u64],
    pem_entity: &'static [i32],
    pem_p: &'static [f64],
    in_degree: &'static [i64],
}

struct Cfg {
    prior_k: usize,
    common_entities: bool,
    heuristic_expansion: bool,
    threshold: f64,
    search_limit: usize,
    fuzzy_kind: i8,
    coref: Option<coref::CorefCfg>,
}

/// Dense stage: model2vec encoder + entity description vectors (f16, row = entity id).
struct Dense {
    model: StaticModel,
    vecs: &'static [f16],
    has: &'static [bool],
    rows: usize,
    d: usize,
    k: usize,
    pool: usize,
    pop: f64,
    gate: f64,
    chars: usize,
    /// token embedding table (f32 [vocab, d]) of the model2vec model for prefix-sum context encoding; None when the
    /// model is not a plain mean-pooled F32 table (then the exact per-window path is always used)
    pre: Option<Prefix>,
}

struct Prefix {
    emb: Vec<f32>,
    tok: StaticTokenizer,
    /// windows longer than this many characters are encoded exactly (the model truncates them)
    max_chars: usize,
}

#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyclass)]
#[pyclass(frozen)]
pub struct Engine {
    _keep: Vec<Py<PyAny>>,
    uri: Utf8,
    a: Arrays,
    cfg: Cfg,
    dense: Option<Dense>,
    pipe: Option<Pipe>,
    caches: Caches,
    pools: std::sync::Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>,
}

/// Phase 3: graph, types, graph embeddings and the two GBDTs.
struct Pipe {
    indptr: &'static [i32],
    indices: &'static [i32],
    coarse: &'static [i8],
    kge: Option<Emb>,
    prune: Option<Gbdt>,
    ranker: Gbdt,
    /// feature order of each model (from its card), all resolved against the columns the engine computes
    prune_names: Vec<&'static str>,
    ranker_names: Vec<&'static str>,
    /// sports-team flag per entity (uint8), TEAM columns
    team: Option<&'static [u8]>,
    /// DOC columns: similarity of the whole document to the entity descriptions
    doc_context: bool,
    /// pagerank, ppr, gnn and fine-type groups
    extras: Extras,
    prune_k: usize,
    max_out_degree: Option<usize>,
    /// STAGE1 columns requested: stage 1 scores every pair, also when no mention needs a cut
    stage1: bool,
    /// groups with at least one column in `ranker_names`; the others are not computed
    need: Need,
}

fn get_arr<'py>(d: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(name)?
        .ok_or_else(|| PyValueError::new_err(format!("missing array '{name}'")))
}

pub(crate) fn view<T: Element>(
    d: &Bound<'_, PyDict>,
    name: &str,
    keep: &mut Vec<Py<PyAny>>,
) -> PyResult<&'static [T]> {
    let obj = get_arr(d, name)?;
    let arr = obj
        .cast::<PyArray1<T>>()
        .map_err(|e| PyValueError::new_err(format!("array '{name}': {e}")))?;
    let ro = arr
        .try_readonly()
        .map_err(|e| PyValueError::new_err(format!("array '{name}': {e}")))?;
    let s = ro
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("array '{name}' must be contiguous: {e}")))?;
    // SAFETY: the array object is kept alive in `keep` for the engine's lifetime and is never mutated.
    let s: &'static [T] = unsafe { std::mem::transmute::<&[T], &'static [T]>(s) };
    keep.push(obj.unbind());
    Ok(s)
}

pub(crate) fn view2<T: Element>(
    d: &Bound<'_, PyDict>,
    name: &str,
    keep: &mut Vec<Py<PyAny>>,
) -> PyResult<(&'static [T], usize, usize)> {
    let obj = get_arr(d, name)?;
    let arr = obj
        .cast::<PyArray2<T>>()
        .map_err(|e| PyValueError::new_err(format!("array '{name}': {e}")))?;
    let ro = arr
        .try_readonly()
        .map_err(|e| PyValueError::new_err(format!("array '{name}': {e}")))?;
    let s = ro
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("array '{name}' must be C-contiguous: {e}")))?;
    let (r, c) = (arr.shape()[0], arr.shape()[1]);
    // SAFETY: as in `view`.
    let s: &'static [T] = unsafe { std::mem::transmute::<&[T], &'static [T]>(s) };
    keep.push(obj.unbind());
    Ok((s, r, c))
}

fn utf8(d: &Bound<'_, PyDict>, name: &str, keep: &mut Vec<Py<PyAny>>) -> PyResult<Utf8> {
    let offs_name = format!("{name}_offsets");
    let off = match view::<i32>(d, &offs_name, keep) {
        Ok(o) => Offs::I32(o),
        Err(_) => Offs::I64(view::<i64>(d, &offs_name, keep)?),
    };
    let data = view::<u8>(d, &format!("{name}_data"), keep)?;
    Ok(Utf8 { off, data })
}

/// f16 -> f32, exact for every finite value and branch-free (so loops over rows vectorise): the magnitude bits are
/// shifted into the f32 mantissa/exponent and rescaled by 2^112 (this also handles f16 subnormals); Inf/NaN are
/// selected explicitly.
#[inline(always)]
pub(crate) fn h2f(h: f16) -> f32 {
    let b = h.to_bits() as u32;
    let mag = f32::from_bits((b & 0x7fff) << 13) * f32::from_bits(0x7780_0000);
    let special = f32::from_bits(0x7f80_0000 | ((b & 0x3ff) << 13));
    let v = if (b & 0x7c00) == 0x7c00 { special } else { mag };
    f32::from_bits(v.to_bits() | ((b & 0x8000) << 16))
}

/// Number of f16 bit patterns (of 65536) for which `h2f` differs from `half`'s conversion (NaNs compare by class).
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn h2f_selftest() -> usize {
    (0..=u16::MAX)
        .filter(|&b| {
            let h = f16::from_bits(b);
            let (x, y) = (h2f(h), h.to_f32());
            !(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
        })
        .count()
}

fn facts(a: &Arrays, e: i32) -> (i32, bool, i8) {
    let i = e as usize;
    if e >= 0 && i < a.redirect_to.len() {
        let r = a.redirect_to[i];
        (if r >= 0 { r } else { e }, a.is_disamb[i], a.type_flag[i])
    } else {
        (e, false, 0)
    }
}

type Row = (i32, &'static str);
type Out = (
    Vec<Vec<i32>>,
    Vec<i32>,
    Vec<(usize, i32, f64)>,
    Vec<(usize, i32, u8, f64)>,
    coref::Coref,
);

/// Python slice semantics on code-point offsets -> byte offsets.
fn char_spans(text: &str, mentions: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if text.is_ascii() {
        let n = text.len();
        return mentions
            .iter()
            .map(|&(s, e)| {
                let s = s.min(n);
                (s, e.min(n).max(s))
            })
            .collect();
    }
    let mut idx: Vec<usize> = text.char_indices().map(|(b, _)| b).collect();
    idx.push(text.len());
    let n = idx.len() - 1;
    mentions
        .iter()
        .map(|&(s, e)| {
            let s = s.min(n);
            (idx[s], idx[e.min(n).max(s)])
        })
        .collect()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()
}

const TAGS: [&str; 5] = ["NONE", "PER", "LOC", "ORG", "MISC"];

fn tag_codes(m: &[(usize, usize, Option<String>)]) -> Vec<u8> {
    m.iter()
        .map(|t| {
            t.2.as_deref()
                .and_then(|s| TAGS.iter().position(|x| *x == s))
                .unwrap_or(0) as u8
        })
        .collect()
}
