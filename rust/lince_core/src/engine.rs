//! Phase 1 of the Rust engine: candidate generation (string + prior) over zero-copy views of the
//! MemIndex arrays. Reproduces `Disambiguator._candidates` for the base snapshot (no overlay).
//!
//! The arrays are owned by Python (numpy arrays / Arrow buffers viewed as numpy arrays); the engine
//! keeps strong references to them and reads them through `&'static` slices. They must not be
//! mutated or resized while the engine lives (the MemIndex arrays are immutable snapshots).
use crate::coh::{self, Emb};
use crate::context_cols::{GNN_COH, GNN_SIM, TYPES};
use crate::digits::py_isdigit;
use crate::extras::{Ctx, ExtraCfg, Extras};
use crate::gbdt::Gbdt;
use crate::graph_extra::{PAGERANK, PPR};
use crate::perf::{self, Caches, PoolEnt};
use crate::stage1;
use crate::text::{
    clean_affix_impl, duck_hash_bytes, duck_key_impl, duck_tokens_impl, ngram_impl, preprocess_impl,
};
use half::f16;
use model2vec_rs::model::{StaticModel, StaticTokenizer};
use numpy::{Element, PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering::Relaxed;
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

struct Need {
    coherence: bool,
    hits: bool,
    kge: bool,
    team: bool,
    doc: bool,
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

fn heuristic_expansion(seen: &mut Vec<String>, label: &str) -> String {
    let mut best: Option<&String> = None;
    for k in seen.iter() {
        if k.contains(label)
            && k != label
            && best.is_none_or(|b| k.chars().count() < b.chars().count())
        {
            best = Some(k);
        }
    }
    match best.cloned() {
        Some(b) => b,
        None => {
            if !seen.iter().any(|k| k == label) {
                seen.push(label.to_string());
            }
            label.to_string()
        }
    }
}

type Row = (i32, &'static str);
type Out = (
    Vec<Vec<i32>>,
    Vec<i32>,
    Vec<(usize, i32, f64)>,
    Vec<(usize, i32, u8, f64)>,
);

fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c) // Python str.isspace / re \s
}

/// Python `context_window` on code points: the mention with up to `chars` characters each side,
/// cut at word boundaries, whitespace collapsed and stripped.
fn context_window(text: &[char], s: usize, e: usize, chars: usize) -> String {
    let n = text.len();
    let sl = |a: usize, b: usize| -> &[char] {
        let (a, b) = (a.min(n), b.min(n));
        if a < b {
            &text[a..b]
        } else {
            &[]
        }
    };
    let mut left = sl(s.saturating_sub(chars), s);
    let mut right = sl(e, e.saturating_add(chars));
    if s > chars {
        if let Some(i) = left.iter().position(|&c| c == ' ') {
            left = &left[i + 1..];
        }
    }
    if e.saturating_add(chars) < n {
        if let Some(i) = right.iter().rposition(|&c| c == ' ') {
            right = &right[..i];
        }
    }
    let mut out = String::new();
    let mut ws = false;
    for &c in left.iter().chain(sl(s, e)).chain(right) {
        if py_isspace(c) {
            ws = true;
        } else {
            if ws {
                out.push(' ');
                ws = false;
            }
            out.push(c);
        }
    }
    // leading/trailing whitespace dropped: a pending `ws` at the end is never emitted; a leading one
    // is removed below
    out.trim_start_matches(' ').to_string()
}

impl Engine {
    fn deg(&self, e: i32) -> i64 {
        self.a.in_degree.get(e as usize).copied().unwrap_or(0)
    }

    fn lid_range(&self, h: u64) -> &'static [i32] {
        let kh = self.a.key_hash;
        let lo = kh.partition_point(|&x| x < h);
        let hi = kh.partition_point(|&x| x <= h);
        &self.a.key_lid[lo..hi]
    }

    fn postings(&self, h: u64) -> &'static [i32] {
        let th = self.a.tok_hash;
        let i = th.partition_point(|&x| x < h);
        if i == th.len() || th[i] != h {
            return &[];
        }
        &self.a.tok_lid[self.a.tok_ptr[i] as usize..self.a.tok_ptr[i + 1] as usize]
    }

    /// `MemIndex.search_exact` for one query, then the in-degree cap of `_search_uncached`.
    fn search_exact(&self, q: &str, kind: i8) -> Vec<Row> {
        let key = duck_key_impl(q);
        if key.is_empty() {
            return vec![];
        }
        let mut lids: Vec<i32> = self
            .lid_range(duck_hash_bytes(key.as_bytes()))
            .iter()
            .copied()
            .filter(|&l| self.a.l_kind[l as usize] == kind)
            .collect();
        lids.sort_unstable();
        let mut rows: Vec<Row> = lids
            .iter()
            .map(|&l| (self.a.l_entity[l as usize], self.a.l_text.get(l as usize)))
            .collect();
        rows.sort_unstable();
        rows.dedup();
        self.cap(rows)
    }

    /// `MemIndex.search_tokens(limit=2000, length_window=2*(1-threshold))`, then the in-degree cap.
    fn search_tokens(&self, q: &str, kind: i8) -> Vec<Row> {
        let mut toks = duck_tokens_impl(q);
        toks.sort();
        toks.dedup();
        if toks.is_empty() {
            return vec![];
        }
        let mut lists: Vec<&'static [i32]> = toks
            .iter()
            .map(|t| self.postings(duck_hash_bytes(t.as_bytes())))
            .collect();
        lists.sort_by_key(|l| l.len());
        let w = 2.0 * (1.0 - self.cfg.threshold);
        let qlen = q.chars().count() as f64;
        let lo = (qlen * (1.0 - w)) as i64;
        let hi = (qlen * (1.0 + w)) as i64 + 1;
        let mut lids: Vec<i32> = Vec::new();
        'outer: for &l in lists[0] {
            let lu = l as usize;
            if self.a.l_kind[lu] != kind {
                continue;
            }
            let ln = self.a.l_len[lu] as i64;
            if ln < lo || ln > hi {
                continue;
            }
            for o in &lists[1..] {
                if o.binary_search(&l).is_err() {
                    continue 'outer;
                }
            }
            lids.push(l);
        }
        // order of the SQL path: shortest label, then entity (ties: label id)
        let key = |l: &i32| (self.a.l_len[*l as usize], self.a.l_entity[*l as usize], *l);
        let take = 4000usize; // limit * 2 with the default limit of 2000
        if lids.len() > take {
            lids.select_nth_unstable_by_key(take - 1, key);
            lids.truncate(take);
        }
        lids.sort_unstable_by_key(key);
        let mut rows: Vec<(usize, i32, &'static str)> = lids
            .iter()
            .map(|&l| {
                let t = self.a.l_text.get(l as usize);
                (t.chars().count(), self.a.l_entity[l as usize], t)
            })
            .collect();
        rows.sort_unstable();
        rows.dedup();
        rows.truncate(2000);
        self.cap(rows.into_iter().map(|(_, e, t)| (e, t)).collect())
    }

    /// Cap per mention by popularity (stable sort on -in_degree), as `_search_uncached`.
    fn cap(&self, mut r: Vec<Row>) -> Vec<Row> {
        if r.len() > self.cfg.search_limit {
            r.sort_by_key(|x| Reverse(self.deg(x.0)));
            r.truncate(self.cfg.search_limit);
        }
        r
    }

    fn search(&self, q: &str, kind: i8, exact: bool) -> Vec<Row> {
        if exact {
            self.search_exact(q, kind)
        } else {
            self.search_tokens(q, kind)
        }
    }

    /// `_search_with_fallbacks` for one label; returns the rows and the query label they answer.
    fn search_fallback(&self, label: &str, kind: i8, exact: bool) -> (Vec<Row>, String) {
        let r = self.search(label, kind, exact);
        if !r.is_empty() {
            return (r, label.to_string());
        }
        let retry = if label.ends_with("'s") {
            &label[..label.rfind("'s").unwrap()]
        } else if label.ends_with('s') {
            &label[..label.rfind('s').unwrap()]
        } else {
            return (r, label.to_string());
        };
        (self.search(retry, kind, exact), retry.to_string())
    }

    fn prior(&self, q: &str, k: usize) -> Vec<(i32, f64)> {
        let key = duck_key_impl(q);
        if key.is_empty() || self.a.pem_hash.is_empty() {
            return vec![];
        }
        let h = duck_hash_bytes(key.as_bytes());
        let ph = self.a.pem_hash;
        let lo = ph.partition_point(|&x| x < h);
        let hi = ph.partition_point(|&x| x <= h).min(lo + k);
        (lo..hi)
            .map(|i| (self.a.pem_entity[i], self.a.pem_p[i]))
            .collect()
    }

    /// One search phase (exact or fuzzy) for a label: candidate rows with their trigram similarity, filtered and
    /// mapped to redirect targets, in search order (duplicates kept: the caller keeps the best similarity).
    fn phase_candidates(&self, label: &str, kind: i8, exact: bool) -> Arc<[(i32, f64)]> {
        let (a, cfg) = (&self.a, &self.cfg);
        let (cands, q) = self.search_fallback(label, kind, exact);
        let mut out = Vec::new();
        for (e, cl) in cands {
            let sim = ngram_impl(&preprocess_impl(cl), &q, 3);
            if exact && sim < 1.0 {
                continue;
            }
            if !exact && sim < cfg.threshold {
                continue;
            }
            let target = facts(a, e).0;
            let (_, disamb, tflag) = facts(a, target);
            if disamb || (!cfg.common_entities && tflag == TYPE_OTHER) {
                continue;
            }
            out.push((target, sim));
        }
        out.into()
    }

    /// Prior candidates of the cleaned label and of the raw surface, merged (max p per target), filtered.
    fn prior_merged(&self, label: &str, surf: &str) -> Arc<[(i32, f64)]> {
        let (a, cfg) = (&self.a, &self.cfg);
        let fetch = cfg.prior_k.max(100);
        let mut merged: Vec<(i32, f64)> = Vec::new();
        let mut pos: HashMap<i32, usize> = HashMap::new();
        let mut both = self.prior(label, fetch);
        both.extend(self.prior(surf, fetch));
        for (e, p) in both {
            let (target, disamb, tflag) = facts(a, e);
            if disamb || (!cfg.common_entities && tflag == TYPE_OTHER) {
                continue;
            }
            match pos.get(&target) {
                Some(&j) => merged[j].1 = merged[j].1.max(p),
                None => {
                    pos.insert(target, merged.len());
                    merged.push((target, p.max(0.0)));
                }
            }
        }
        merged.into()
    }

    /// `MemIndex.entities_with_tokens(label)` (no kind filter): sorted unique entities, then the
    /// in-degree cap to `pool` (ties at the cut broken by entity id; result sorted by id).
    fn dense_pool(&self, label: &str, pool: usize) -> Vec<i32> {
        let mut toks = duck_tokens_impl(label);
        toks.sort();
        toks.dedup();
        if toks.is_empty() {
            return vec![];
        }
        let mut lists: Vec<&'static [i32]> = toks
            .iter()
            .map(|t| self.postings(duck_hash_bytes(t.as_bytes())))
            .collect();
        lists.sort_by_key(|l| l.len());
        let mut ents: Vec<i32> = Vec::new();
        'outer: for &l in lists[0] {
            for o in &lists[1..] {
                if o.binary_search(&l).is_err() {
                    continue 'outer;
                }
            }
            ents.push(self.a.l_entity[l as usize]);
        }
        ents.sort_unstable();
        ents.dedup();
        if ents.len() > pool {
            let key = |e: &i32| (Reverse(self.deg(*e)), *e);
            ents.select_nth_unstable_by_key(pool - 1, key);
            ents.truncate(pool);
            ents.sort_unstable();
        }
        ents
    }

    /// f16 row . f32 query, 8 independent lanes (as `dense_topk`).
    fn dot(&self, dn: &Dense, e: i32, q: &[f32]) -> f32 {
        let i = e as usize;
        if e < 0 || i >= dn.rows {
            return 0.0;
        }
        let row = &dn.vecs[i * dn.d..(i + 1) * dn.d];
        let mut acc = [0f32; 8];
        let mut rc = row.chunks_exact(8);
        let mut qc = q.chunks_exact(8);
        for (r, qq) in (&mut rc).zip(&mut qc) {
            for j in 0..8 {
                acc[j] += h2f(r[j]) * qq[j];
            }
        }
        let mut s: f32 = acc.iter().sum();
        for (r, qq) in rc.remainder().iter().zip(qc.remainder()) {
            s += h2f(*r) * qq;
        }
        s
    }

    /// `Disambiguator._add_dense` for the mentions in `todo` (longest-first order irrelevant here).
    fn add_dense(
        &self,
        dn: &Dense,
        qv: &[f32],
        todo: &[usize],
        labels: &[String],
        per: &mut [Vec<i32>],
        meta: &mut HashMap<(usize, i32), (u8, f64)>,
        gen: u64,
    ) {
        for &i in todo {
            let tp = perf::start();
            let pool = self.caches.pool.get_or_insert(gen, 3, &labels[i], "", || {
                let ents = self.dense_pool(&labels[i], dn.pool);
                let bonus = ents
                    .iter()
                    .map(|&e| dn.pop * (self.deg(e) as f64).ln_1p())
                    .collect();
                Arc::new(PoolEnt { ents, bonus })
            });
            perf::end(perf::DENSE_POOL, tp);
            let ents = &pool.ents;
            if ents.is_empty() {
                continue;
            }
            let ts = perf::start();
            let q = &qv[i * dn.d..(i + 1) * dn.d];
            let sims: Vec<f64> = ents
                .iter()
                .zip(&pool.bonus)
                .map(|(&e, &b)| self.dot(dn, e, q) as f64 + b)
                .collect();
            let k = (dn.k * 3).min(sims.len());
            let mut ord: Vec<u32> = (0..sims.len() as u32).collect();
            let cmp = |a: &u32, b: &u32| {
                sims[*b as usize]
                    .total_cmp(&sims[*a as usize])
                    .then(a.cmp(b))
            };
            if k < ord.len() && k > 0 {
                ord.select_nth_unstable_by(k - 1, cmp);
            }
            ord.truncate(k);
            ord.sort_unstable_by(cmp);
            let mut n = 0;
            for &o in &ord {
                let (target, disamb, tflag) = facts(&self.a, ents[o as usize]);
                if disamb || (!self.cfg.common_entities && tflag == TYPE_OTHER) {
                    continue;
                }
                if !per[i].contains(&target) {
                    per[i].push(target);
                }
                meta.entry((i, target)).or_insert((0, -1.0)).0 |= F_DENSE;
                n += 1;
                if n >= dn.k {
                    break;
                }
            }
            perf::end(perf::DENSE_SCORE, ts);
        }
    }

    /// L2-normalised context embedding of every mention (code-point offsets). With the prefix-sum path (default,
    /// see `encode_prefix`) the document is tokenised once; windows whose tokenisation could differ from the
    /// per-window one (boundary inside a word, truncation) use the exact path.
    fn encode(&self, dn: &Dense, text: &str, mentions: &[(usize, usize)]) -> Vec<f32> {
        let t = perf::start();
        let chars: Vec<char> = text.chars().collect();
        let mut out = vec![0f32; mentions.len() * dn.d];
        let pre = if perf::PREFIX_ENCODE.load(Relaxed) {
            dn.pre.as_ref()
        } else {
            None
        };
        let pf = pre.map(|p| self.prefix_tables(dn, p, text, &chars));
        for (row, &(s, e)) in out.chunks_mut(dn.d).zip(mentions) {
            if let (Some(p), Some(tb)) = (pre, &pf) {
                perf::PREFIX_WINDOWS.fetch_add(1, Relaxed);
                if self.window_prefix(dn, p, tb, &chars, s, e, row) {
                    continue;
                }
                perf::PREFIX_FALLBACK.fetch_add(1, Relaxed);
            }
            let w = context_window(&chars, s, e, dn.chars);
            let v = if w.is_empty() {
                vec![0f32; dn.d]
            } else {
                dn.model.encode_single(&w)
            };
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            for (o, x) in row.iter_mut().zip(&v) {
                *o = x / norm;
            }
        }
        perf::end(perf::ENC_CTX, t);
        out
    }

    /// Whitespace-delimited words of the document (code-point spans), the number of model tokens before each
    /// word (`toff`, words + 1 entries) and the f64 prefix sums of the token vectors (`(tokens + 1) * d`).
    /// A word is tokenised on its own: the pre-tokenizer splits at whitespace, so this equals tokenising the
    /// document (or any window starting and ending at word boundaries) as a whole.
    fn prefix_tables(&self, dn: &Dense, p: &Prefix, text: &str, chars: &[char]) -> PrefixTables {
        let d = dn.d;
        let mut bidx: Vec<usize> = Vec::with_capacity(chars.len() + 1);
        bidx.extend(text.char_indices().map(|(b, _)| b));
        bidx.push(text.len());
        let mut words: Vec<(u32, u32)> = Vec::new();
        let mut i = 0;
        let n = chars.len();
        while i < n {
            if py_isspace(chars[i]) {
                i += 1;
                continue;
            }
            let st = i;
            while i < n && !py_isspace(chars[i]) {
                i += 1;
            }
            words.push((st as u32, i as u32));
        }
        let mut toff: Vec<u32> = Vec::with_capacity(words.len() + 1);
        let mut sums: Vec<f64> = vec![0.0; d];
        let mut run = vec![0.0f64; d];
        toff.push(0);
        let mut nt = 0u32;
        for &(cs, ce) in &words {
            for id in p
                .tok
                .tokenize(&text[bidx[cs as usize]..bidx[ce as usize]], None)
            {
                let row = &p.emb[id as usize * d..(id as usize + 1) * d];
                for (r, &x) in run.iter_mut().zip(row) {
                    *r += x as f64;
                }
                sums.extend_from_slice(&run);
                nt += 1;
            }
            toff.push(nt);
        }
        PrefixTables { words, toff, sums }
    }

    /// Context window of one mention from the prefix tables; false when the exact path must be used.
    #[allow(clippy::too_many_arguments)]
    fn window_prefix(
        &self,
        dn: &Dense,
        p: &Prefix,
        tb: &PrefixTables,
        chars: &[char],
        s: usize,
        e: usize,
        out: &mut [f32],
    ) -> bool {
        let n = chars.len();
        if !(s <= e && e <= n) {
            return false;
        }
        // character range of the window, as `context_window`
        let k = dn.chars;
        let la = s.saturating_sub(k);
        let mut a = la;
        if s > k {
            if let Some(i) = chars[la..s].iter().position(|&c| c == ' ') {
                a = la + i + 1;
            }
        }
        let re = e.saturating_add(k).min(n);
        let mut b = re;
        if e.saturating_add(k) < n {
            if let Some(i) = chars[e..re].iter().rposition(|&c| c == ' ') {
                b = e + i;
            }
        }
        // at most 512 characters: the model cannot truncate it by characters or by its 512 tokens
        if b - a > 512.min(p.max_chars) {
            return false;
        }
        let w = &tb.words;
        let i = w.partition_point(|x| x.1 as usize <= a);
        if i < w.len() && (w[i].0 as usize) < a {
            return false; // window starts inside a word
        }
        let j = w.partition_point(|x| (x.0 as usize) < b);
        if j > 0 && w[j - 1].1 as usize > b {
            return false; // window ends inside a word
        }
        let d = dn.d;
        if j <= i {
            out.fill(0.0);
            return true;
        }
        let (t0, t1) = (tb.toff[i] as usize, tb.toff[j] as usize);
        if t1 == t0 {
            out.fill(0.0);
            return true;
        }
        let cnt = (t1 - t0) as f64;
        let (hi, lo) = (
            &tb.sums[t1 * d..(t1 + 1) * d],
            &tb.sums[t0 * d..(t0 + 1) * d],
        );
        let mut sq = 0f32;
        for ((o, &x), &y) in out.iter_mut().zip(hi).zip(lo) {
            let v = ((x - y) / cnt) as f32;
            *o = v;
            sq += v * v;
        }
        let norm = sq.sqrt().max(1e-12);
        for o in out.iter_mut() {
            *o /= norm;
        }
        true
    }

    /// `DenseIndex.encode_text`: whitespace runs collapsed (not stripped), one L2-normalised vector.
    fn encode_doc(&self, dn: &Dense, text: &str) -> Vec<f32> {
        let mut w = String::with_capacity(text.len());
        let mut ws = false;
        for c in text.chars() {
            if py_isspace(c) {
                if !ws {
                    w.push(' ');
                }
                ws = true;
            } else {
                ws = false;
                w.push(c);
            }
        }
        let v = if w.is_empty() {
            vec![0f32; dn.d]
        } else {
            dn.model.encode_single(&w)
        };
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        v.iter().map(|x| x / norm).collect()
    }

    fn run(&self, text: &str, spans: &[(usize, usize)], qv: Option<&[f32]>) -> Out {
        let cfg = &self.cfg;
        let n = spans.len();
        let surf: Vec<&str> = spans.iter().map(|&(s, e)| &text[s..e]).collect();
        let nch: Vec<usize> = surf.iter().map(|s| s.chars().count()).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&x, &y| nch[y].cmp(&nch[x]).then(x.cmp(&y))); // longest first, stable
        let mut seen: Vec<String> = Vec::new();
        let mut labels = vec![String::new(); n];
        let tm = perf::start();
        for &i in &order {
            let mut label = surf[i].to_string();
            if cfg.heuristic_expansion {
                label = heuristic_expansion(&mut seen, &label);
            }
            labels[i] = preprocess_impl(&clean_affix_impl(&label));
        }
        perf::end(perf::LABELS, tm);
        let gen = self.caches.gen.load(Relaxed);

        let mut per: Vec<Vec<i32>> = vec![Vec::new(); n];
        let mut meta: HashMap<(usize, i32), (u8, f64)> = HashMap::new();
        let mut pending = order.clone();
        for (kind, exact) in [(0i8, true), (cfg.fuzzy_kind, false)] {
            if pending.is_empty() {
                break;
            }
            let mut still = Vec::new();
            let tm = perf::start();
            for &i in &pending {
                let list =
                    self.caches
                        .phase
                        .get_or_insert(gen, exact as u8, &labels[i], "", || {
                            self.phase_candidates(&labels[i], kind, exact)
                        });
                let mut added = false;
                for &(target, sim) in list.iter() {
                    if !per[i].contains(&target) {
                        per[i].push(target);
                    }
                    let m = meta.entry((i, target)).or_insert((0, -1.0));
                    m.0 |= if exact { F_EXACT } else { F_FUZZY };
                    m.1 = m.1.max(sim);
                    added = true;
                }
                if !added {
                    still.push(i);
                }
            }
            perf::end(perf::SEARCH, tm);
            pending = still;
        }

        let tm = perf::start();
        let mut priors: Vec<(usize, i32, f64)> = Vec::new();
        for &i in &order {
            let merged = self
                .caches
                .prior
                .get_or_insert(gen, 2, &labels[i], surf[i], || {
                    self.prior_merged(&labels[i], surf[i])
                });
            for &(e, p) in merged.iter() {
                priors.push((i, e, p));
            }
            if cfg.prior_k > 0 {
                let mut top = merged.to_vec();
                top.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
                for &(e, _) in top.iter().take(cfg.prior_k) {
                    if !per[i].contains(&e) {
                        per[i].push(e);
                    }
                    meta.entry((i, e)).or_insert((0, -1.0)).0 |= F_PRIOR;
                }
            }
        }
        perf::end(perf::PRIOR, tm);

        if let (Some(dn), Some(qv)) = (&self.dense, qv) {
            if dn.k > 0 {
                let mut top = vec![0f64; n];
                for &(i, _, p) in &priors {
                    top[i] = top[i].max(p);
                }
                let todo: Vec<usize> = order
                    .iter()
                    .copied()
                    .filter(|&i| top[i] < dn.gate)
                    .collect();
                self.add_dense(dn, qv, &todo, &labels, &mut per, &mut meta, gen);
            }
        }

        let mut seeds = Vec::new();
        let mut in_seeds: HashSet<i32> = HashSet::new();
        for &i in &order {
            for &e in &per[i] {
                if in_seeds.insert(e) {
                    seeds.push(e);
                }
            }
        }
        let mut meta_out = Vec::new();
        for (i, cands) in per.iter().enumerate() {
            for &e in cands {
                let (f, s) = meta.get(&(i, e)).copied().unwrap_or((0, -1.0));
                meta_out.push((i, e, f, s));
            }
        }
        (per, seeds, priors, meta_out)
    }
}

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
                        gnn_window=150, type_window=150, mention_model_dir=None, feature_groups=None))]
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
    ) -> PyResult<Self> {
        if let Some(reg) = &feature_groups {
            check_groups(reg)?;
        }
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
                let lists = |cols: &[&str]| ranker_names.iter().any(|n| cols.contains(n));
                let need = Need {
                    coherence: lists(&CSR_COHERENCE),
                    hits: lists(&HITS),
                    kge: lists(&KGE),
                    team: lists(&TEAM),
                    doc: lists(&DOC),
                };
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
        let ((per, seeds, priors, meta), qv) = py.detach(|| {
            let spans = char_spans(doc_text, &mentions);
            let qv = self
                .dense
                .as_ref()
                .map(|dn| self.encode(dn, doc_text, &mentions));
            (self.run(doc_text, &spans, qv.as_deref()), qv)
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

/// Token embedding table for the prefix-sum encoder, when the model is a plain mean-pooled F32 table (no token
/// weights / mapping) and reproduces `encode_single` on probe texts; None otherwise.
fn load_prefix(dir: &str, model: &StaticModel) -> Option<Prefix> {
    let dir = std::path::Path::new(dir);
    let raw = std::fs::read(dir.join("model.safetensors")).ok()?;
    let hl = u64::from_le_bytes(raw.get(..8)?.try_into().ok()?) as usize;
    let hdr: serde_json::Value = serde_json::from_slice(raw.get(8..8 + hl)?).ok()?;
    let h = hdr.as_object()?;
    if h.contains_key("weights") || h.contains_key("mapping") {
        return None;
    }
    let t = h
        .get("embeddings")
        .or_else(|| h.get("0"))
        .or_else(|| h.get("embedding.weight"))?;
    if t["dtype"].as_str()? != "F32" {
        return None;
    }
    let shape = t["shape"].as_array()?;
    let (rows, d) = (shape[0].as_u64()? as usize, shape[1].as_u64()? as usize);
    let (o0, o1) = (
        t["data_offsets"][0].as_u64()? as usize,
        t["data_offsets"][1].as_u64()? as usize,
    );
    let body = raw.get(8 + hl + o0..8 + hl + o1)?;
    if d != model.dim() || body.len() != rows * d * 4 {
        return None;
    }
    let emb: Vec<f32> = body
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let cfg: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("config.json")).ok()?).ok()?;
    let max_len = match cfg.get("max_length") {
        None => Some(512usize),
        Some(serde_json::Value::Null) => None,
        Some(v) => Some(v.as_u64()? as usize),
    };
    if max_len != model.max_length() {
        return None;
    }
    let tok = model.tokenizer();
    let max_chars = max_len.map_or(usize::MAX, |m| m.saturating_mul(tok.median_token_length()));
    if tok.vocab_size() > rows {
        return None;
    }
    let pre = Prefix {
        emb,
        tok,
        max_chars,
    };
    // probe: pooled mean of the tokens must reproduce the model's own encoding
    for probe in [
        "Paris, France; the quick brown fox -- jumps over 12,345 lazy dogs! Ünïcode ★ x",
        "a",
        "New York City",
    ] {
        let ids = pre.tok.tokenize(probe, None);
        if ids.is_empty() {
            continue;
        }
        let mut v = vec![0f32; d];
        for id in &ids {
            for (a, b) in v
                .iter_mut()
                .zip(&pre.emb[*id as usize * d..(*id as usize + 1) * d])
            {
                *a += b;
            }
        }
        let n = ids.len() as f32;
        v.iter_mut().for_each(|x| *x /= n);
        let nr = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        let want = model.encode_single(probe);
        let wn = want.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        let err = v
            .iter()
            .zip(&want)
            .map(|(a, b)| (a / nr - b / wn).abs())
            .fold(0f32, f32::max);
        if err > 1e-5 {
            return None;
        }
    }
    Some(pre)
}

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

// ----- phase 3: features, pruning, ranking -----------------------------------------------------

/// Column order of `Disambiguator.CHEAP_FEATURES` / `FEATURES` (checked against the model cards in Python).
const CHEAP: [&str; 23] = [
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
const FULL: [&str; 30] = [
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

const TEAM: [&str; 4] = [
    "cand_is_team",
    "mention_team_share",
    "doc_sportiness",
    "doc_digits",
];
const DOC: [&str; 2] = ["doc_sim", "doc_sim_gap"];
const STAGE1: [&str; 2] = ["stage1_score", "stage1_gap"];
const CSR_COHERENCE: [&str; 2] = ["coherence", "coherence_gap"];
const HITS: [&str; 2] = ["hits_auth", "local_pagerank"];
const KGE: [&str; 3] = ["kge_coh", "kge_coh_w", "kge_gap"];

/// Leaf groups of `features/registry.py` the engine computes as a unit, skipping one whose columns
/// the ranker card does not list.
const GROUPS: [(&str, &[&str]); 11] = [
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

/// Refuse a feature registry whose groups differ from the engine's: skipping a group by the
/// engine's own column lists would otherwise drop a column the registry moved into it.
fn check_groups(reg: &HashMap<String, Vec<String>>) -> PyResult<()> {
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

/// Named f64 columns, one value per (mention, candidate) pair.
struct Cols {
    names: Vec<&'static str>,
    data: Vec<Vec<f64>>,
}

impl Cols {
    fn new() -> Self {
        Cols {
            names: vec![],
            data: vec![],
        }
    }
    fn put(&mut self, name: &'static str, v: Vec<f64>) {
        self.names.push(name);
        self.data.push(v);
    }
    fn get(&self, name: &str) -> &[f64] {
        let i = self.names.iter().position(|n| *n == name).expect("column");
        &self.data[i]
    }
    fn matrix(&self, names: &[&str], m: usize) -> Vec<f64> {
        let cols: Vec<&[f64]> = names.iter().map(|n| self.get(n)).collect();
        let mut x = Vec::with_capacity(m * names.len());
        for r in 0..m {
            for c in &cols {
                x.push(c[r]);
            }
        }
        x
    }
}

/// Pairs (mention, entity) in per-mention order and the consecutive per-mention groups.
struct Pairs {
    pairs: Vec<(usize, i32)>,
    groups: Vec<(usize, usize)>,
}

impl Pairs {
    fn new(per: &[Vec<i32>]) -> Pairs {
        let mut pairs = Vec::new();
        let mut groups = Vec::new();
        for (i, c) in per.iter().enumerate() {
            if !c.is_empty() {
                groups.push((pairs.len(), pairs.len() + c.len()));
            }
            pairs.extend(c.iter().map(|&e| (i, e)));
        }
        Pairs { pairs, groups }
    }
}

struct PrefixTables {
    words: Vec<(u32, u32)>,
    toff: Vec<u32>,
    sums: Vec<f64>,
}

fn py_split_count(s: &str) -> usize {
    s.split(py_isspace).filter(|t| !t.is_empty()).count()
}

/// Everything `annotate` computes, for the parity checks.
pub struct Trace {
    pub pairs1: Vec<(usize, i32)>,
    pub x1: Vec<f64>,
    pub kept: Vec<Vec<i32>>,
    pub pairs2: Vec<(usize, i32)>,
    pub x2: Vec<f64>,
    pub scores: Vec<f64>,
    pub best: Vec<(i32, f64)>,
}

impl Engine {
    fn cheap_cols(
        &self,
        pipe: &Pipe,
        per: &[Vec<i32>],
        pr: &HashMap<(usize, i32), f64>,
        meta: &HashMap<(usize, i32), (u8, f64)>,
        surf: &[(f64, f64)],
        tags: &[u8],
        qv: Option<&[f32]>,
    ) -> (Pairs, Cols) {
        let ps = Pairs::new(per);
        let m = ps.pairs.len();
        let mut c = Cols::new();
        if m == 0 {
            return (ps, c);
        }
        let ent: Vec<i32> = ps.pairs.iter().map(|p| p.1).collect();
        let pv: Vec<f64> = ps
            .pairs
            .iter()
            .map(|p| pr.get(p).copied().unwrap_or(0.0))
            .collect();
        let dv: Vec<f64> = ent.iter().map(|&e| self.deg(e) as f64).collect();
        let mt: Vec<(u8, f64)> = ps
            .pairs
            .iter()
            .map(|p| meta.get(p).copied().unwrap_or((0, -1.0)))
            .collect();
        let (mut prior_rank, mut prior_rel, mut deg_rank, mut n_cands) =
            (vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m]);
        for &(lo, hi) in &ps.groups {
            let top = pv[lo..hi].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            for i in lo..hi {
                prior_rank[i] = if pv[i] > 0.0 {
                    pv[lo..hi].iter().filter(|&&q| q > pv[i]).count() as f64
                } else {
                    999.0
                };
                prior_rel[i] = if top > 0.0 { pv[i] / top } else { 0.0 };
                deg_rank[i] = dv[lo..hi].iter().filter(|&&q| q > dv[i]).count() as f64;
                n_cands[i] = (hi - lo) as f64;
            }
        }
        let (mut dsim, mut drank, mut dgap, mut has) =
            (vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m]);
        if let (Some(dn), Some(qv)) = (&self.dense, qv) {
            for (i, &(mi, e)) in ps.pairs.iter().enumerate() {
                dsim[i] = self.dot(dn, e, &qv[mi * dn.d..(mi + 1) * dn.d]) as f64;
                has[i] = (e >= 0 && (e as usize) < dn.has.len() && dn.has[e as usize]) as u8 as f64;
            }
            for &(lo, hi) in &ps.groups {
                let mx = dsim[lo..hi]
                    .iter()
                    .cloned()
                    .fold(f64::NEG_INFINITY, f64::max);
                for i in lo..hi {
                    drank[i] = dsim[lo..hi].iter().filter(|&&q| q > dsim[i]).count() as f64;
                    dgap[i] = mx - dsim[i];
                }
            }
        }
        let coarse: Vec<f64> = ent
            .iter()
            .map(|&e| pipe.coarse.get(e as usize).copied().unwrap_or(0) as f64)
            .collect();
        let tag: Vec<f64> = ps.pairs.iter().map(|p| tags[p.0] as f64).collect();
        let tm: Vec<f64> = (0..m)
            .map(|i| {
                if tag[i] == 0.0 || coarse[i] == 0.0 {
                    -1.0
                } else {
                    (tag[i] == coarse[i]) as u8 as f64
                }
            })
            .collect();
        let n = per.len() as f64;
        c.put("prior", pv.clone());
        c.put("log_prior", pv.iter().map(|p| (p + 1e-4).ln()).collect());
        c.put("prior_rank", prior_rank);
        c.put("prior_rel", prior_rel);
        c.put(
            "src_exact",
            mt.iter()
                .map(|x| (x.0 & F_EXACT != 0) as u8 as f64)
                .collect(),
        );
        c.put(
            "src_fuzzy",
            mt.iter()
                .map(|x| (x.0 & F_FUZZY != 0) as u8 as f64)
                .collect(),
        );
        c.put(
            "src_prior",
            mt.iter()
                .map(|x| (x.0 & F_PRIOR != 0) as u8 as f64)
                .collect(),
        );
        c.put("src_partial", vec![0.0; m]);
        c.put(
            "src_dense",
            mt.iter()
                .map(|x| (x.0 & F_DENSE != 0) as u8 as f64)
                .collect(),
        );
        c.put("string_sim", mt.iter().map(|x| x.1).collect());
        c.put("log_indegree", dv.iter().map(|d| d.ln_1p()).collect());
        c.put("n_candidates", n_cands);
        c.put(
            "mention_chars",
            ps.pairs.iter().map(|p| surf[p.0].0).collect(),
        );
        c.put(
            "mention_tokens",
            ps.pairs.iter().map(|p| surf[p.0].1).collect(),
        );
        c.put("n_mentions", vec![n; m]);
        c.put("indegree_rank", deg_rank);
        c.put("entity_coarse", coarse);
        c.put("mention_tag", tag);
        c.put("type_match", tm);
        c.put("dense_sim", dsim);
        c.put("dense_rank", drank);
        c.put("dense_gap", dgap);
        c.put("has_description", has);
        (ps, c)
    }

    /// Out-neighbours of `u` unless it is a hub (`candidate_coherence.nonhub`) or outside the graph.
    fn nonhub(&self, pipe: &Pipe, u: i32) -> Option<&'static [i32]> {
        if u < 0 || u as usize + 1 >= pipe.indptr.len() {
            return None;
        }
        let (a, b) = (
            pipe.indptr[u as usize] as usize,
            pipe.indptr[u as usize + 1] as usize,
        );
        if pipe.max_out_degree.is_some_and(|c| b - a > c) {
            return None;
        }
        Some(&pipe.indices[a..b])
    }

    /// `fastcoh.candidate_coherence` (counts, not yet divided by n_mentions - 1).
    fn coherence(&self, pipe: &Pipe, ps: &Pairs, n_mentions: usize) -> Vec<f64> {
        let mut cands: Vec<i32> = ps.pairs.iter().map(|p| p.1).collect();
        cands.sort_unstable();
        cands.dedup();
        let nc = cands.len();
        let mut rows: Vec<Vec<u32>> = vec![Vec::new(); nc];
        let mut l1: HashMap<i32, u32, std::hash::BuildHasherDefault<FxHasher>> = HashMap::default();
        let mut l1_nodes: Vec<i32> = Vec::new();
        for (i, &u) in cands.iter().enumerate() {
            if let Some(nb) = self.nonhub(pipe, u) {
                for &v in nb {
                    match cands.binary_search(&v) {
                        Ok(p) => {
                            rows[i].push(p as u32);
                            rows[p].push(i as u32);
                        }
                        Err(_) => {
                            let id = *l1.entry(v).or_insert_with(|| {
                                l1_nodes.push(v);
                                (l1_nodes.len() - 1) as u32
                            });
                            rows[i].push(nc as u32 + id);
                        }
                    }
                }
            }
        }
        for (id, &w) in l1_nodes.iter().enumerate() {
            if let Some(nb) = self.nonhub(pipe, w) {
                for &v in nb {
                    if let Ok(p) = cands.binary_search(&v) {
                        rows[p].push((nc + id) as u32);
                    }
                }
            }
        }
        let mut by_col: Vec<Vec<u32>> = vec![Vec::new(); nc + l1_nodes.len()];
        for (i, r) in rows.iter_mut().enumerate() {
            r.sort_unstable();
            r.dedup();
            for &x in r.iter() {
                by_col[x as usize].push(i as u32);
            }
        }
        // mentions of each candidate
        let mut ments: Vec<Vec<usize>> = vec![Vec::new(); nc];
        for &(mi, e) in &ps.pairs {
            let p = cands.binary_search(&e).unwrap();
            if !ments[p].contains(&mi) {
                ments[p].push(mi);
            }
        }
        // hit[c] = number of mentions with a candidate related to c (R[c, c'] = M[c, c'] or shared column)
        let mut marks: Vec<Vec<bool>> = Vec::with_capacity(nc);
        let mut seen = vec![usize::MAX; nc];
        for c in 0..nc {
            let mut mk = vec![false; n_mentions];
            let mut visit = |c2: usize, mk: &mut Vec<bool>| {
                if seen[c2] != c {
                    seen[c2] = c;
                    for &mi in &ments[c2] {
                        mk[mi] = true;
                    }
                }
            };
            for &x in &rows[c] {
                if (x as usize) < nc {
                    visit(x as usize, &mut mk);
                }
                for &c2 in &by_col[x as usize] {
                    visit(c2 as usize, &mut mk);
                }
            }
            marks.push(mk);
        }
        ps.pairs
            .iter()
            .map(|&(mi, e)| {
                let mk = &marks[cands.binary_search(&e).unwrap()];
                (mk.iter().filter(|&&b| b).count() - mk[mi] as usize) as f64
            })
            .collect()
    }

    /// `Disambiguator.run` for the ranker/fast configuration; `trace` also keeps the intermediates.
    fn annotate_impl(
        &self,
        text: &str,
        mentions: &[(usize, usize)],
        tags: &[u8],
        trace: bool,
    ) -> (Vec<(i32, f64)>, Option<Trace>) {
        let t_all = perf::start();
        let pipe = self.pipe.as_ref().expect("pipeline not configured");
        let spans = char_spans(text, mentions);
        let n = spans.len();
        let qv = self
            .dense
            .as_ref()
            .map(|dn| self.encode(dn, text, mentions));
        let skip = perf::SKIP_GROUPS.load(Relaxed);
        let on = |needed: bool| needed || !skip;
        let dvec = if pipe.doc_context && on(pipe.need.doc) {
            let t = perf::start();
            let v = self.dense.as_ref().map(|dn| self.encode_doc(dn, text));
            perf::end(perf::ENC_DOC, t);
            v
        } else {
            None
        };
        let (mut per, mut seeds, priors, meta_v) = self.run(text, &spans, qv.as_deref());
        let pr: HashMap<(usize, i32), f64> = priors.iter().map(|&(i, e, p)| ((i, e), p)).collect();
        let meta: HashMap<(usize, i32), (u8, f64)> = meta_v
            .iter()
            .map(|&(i, e, f, s)| ((i, e), (f, s)))
            .collect();
        let surf: Vec<(f64, f64)> = spans
            .iter()
            .map(|&(s, e)| {
                (
                    text[s..e].chars().count() as f64,
                    py_split_count(&text[s..e]) as f64,
                )
            })
            .collect();
        let mut tr = Trace {
            pairs1: vec![],
            x1: vec![],
            kept: vec![],
            pairs2: vec![],
            x2: vec![],
            scores: vec![],
            best: vec![],
        };

        // stage 1: keep the prune_k best candidates per mention
        let mut s1: HashMap<(usize, i32), f64> = HashMap::new();
        if let Some(pm) = &pipe.prune {
            let cut = per.iter().any(|c| c.len() > pipe.prune_k);
            if cut || (pipe.stage1 && per.iter().any(|c| !c.is_empty())) {
                let t = perf::start();
                let (ps, cols) =
                    self.cheap_cols(pipe, &per, &pr, &meta, &surf, tags, qv.as_deref());
                let m = ps.pairs.len();
                let block = perf::BLOCK_GBDT.load(Relaxed) && pm.block_ok();
                let x = if trace || !block {
                    cols.matrix(&pipe.prune_names, m)
                } else {
                    Vec::new()
                };
                perf::end(perf::S1_FEAT, t);
                let t = perf::start();
                let colv: Vec<&[f64]> = pipe.prune_names.iter().map(|nm| cols.get(nm)).collect();
                let k = pipe.prune_k;
                let (kept, sc) = stage1::prune(pm, &colv, &x, &ps.groups, k, block, pipe.stage1);
                let mut keep_set: HashSet<i32> = HashSet::new();
                for (&(lo, _), rows) in ps.groups.iter().zip(&kept) {
                    let keep: HashSet<i32> = rows.iter().map(|&r| ps.pairs[r].1).collect();
                    per[ps.pairs[lo].0].retain(|e| keep.contains(e));
                    keep_set.extend(keep);
                }
                if cut {
                    seeds.retain(|e| keep_set.contains(e));
                }
                if let Some(sc) = sc {
                    s1 = ps.pairs.iter().copied().zip(sc).collect();
                }
                perf::end(perf::S1_GBDT, t);
                if trace {
                    tr.pairs1 = ps.pairs.clone();
                    tr.x1 = x;
                }
            }
        }

        // stage 2
        let t2 = perf::start();
        let (ps, mut cols) = self.cheap_cols(pipe, &per, &pr, &meta, &surf, tags, qv.as_deref());
        perf::end(perf::S2_FEAT, t2);
        let m = ps.pairs.len();
        let mut best = vec![(-1i32, 0.0f64); n];
        if m > 0 {
            if on(pipe.need.coherence) {
                let div = (n.saturating_sub(1)).max(1) as f64;
                let t = perf::start();
                let coh: Vec<f64> = self
                    .coherence(pipe, &ps, n)
                    .into_iter()
                    .map(|c| c / div)
                    .collect();
                perf::end(perf::S2_COH, t);
                let mut gap = vec![0.0; m];
                for &(lo, hi) in &ps.groups {
                    let mx = coh[lo..hi]
                        .iter()
                        .cloned()
                        .fold(f64::NEG_INFINITY, f64::max);
                    for i in lo..hi {
                        gap[i] = mx - coh[i];
                    }
                }
                cols.put("coherence", coh);
                cols.put("coherence_gap", gap);
            }
            let pv = cols.get("prior").to_vec();
            if on(pipe.need.kge) {
                let t = perf::start();
                let [kc, kw, kg] = match &pipe.kge {
                    Some(emb) => coh::coherence(emb, &ps.pairs, &ps.groups, &pv, n),
                    None => [vec![0.0; m], vec![0.0; m], vec![0.0; m]],
                };
                perf::end(perf::S2_KGE, t);
                cols.put("kge_coh", kc);
                cols.put("kge_coh_w", kw);
                cols.put("kge_gap", kg);
            }
            let t = perf::start();
            if on(pipe.need.hits) {
                cols.put("hits_auth", vec![0.0; m]);
                cols.put("local_pagerank", vec![0.0; m]);
            }
            if pipe.stage1 {
                let [v, g] = stage1::columns(&s1, &ps.pairs, &ps.groups);
                cols.put("stage1_score", v);
                cols.put("stage1_gap", g);
            }
            if let Some(flags) = pipe.team.filter(|_| on(pipe.need.team)) {
                let ent: Vec<i32> = ps.pairs.iter().map(|p| p.1).collect();
                let team: Vec<f64> = ent
                    .iter()
                    .map(|&e| flags.get(e as usize).copied().unwrap_or(0) as f64)
                    .collect();
                let (mut share, mut top_team) = (vec![0.0; m], Vec::with_capacity(ps.groups.len()));
                for &(lo, hi) in &ps.groups {
                    let mean = team[lo..hi].iter().sum::<f64>() / (hi - lo) as f64;
                    share[lo..hi].fill(mean);
                    let mut b = lo; // first maximum, as np.argmax
                    for k in lo + 1..hi {
                        if pv[k] > pv[b] {
                            b = k;
                        }
                    }
                    top_team.push(team[b]);
                }
                let digits = text.chars().filter(|&c| py_isdigit(c)).count() as f64
                    / text.chars().count().max(1) as f64;
                cols.put("cand_is_team", team);
                cols.put("mention_team_share", share);
                cols.put(
                    "doc_sportiness",
                    vec![top_team.iter().sum::<f64>() / top_team.len() as f64; m],
                );
                cols.put("doc_digits", vec![digits; m]);
            }
            if pipe.doc_context && on(pipe.need.doc) {
                let (mut ds, mut dg) = (vec![0.0; m], vec![0.0; m]);
                if let (Some(dn), Some(dv)) = (&self.dense, &dvec) {
                    for (i, &(_, e)) in ps.pairs.iter().enumerate() {
                        ds[i] = self.dot(dn, e, dv) as f64;
                    }
                    for &(lo, hi) in &ps.groups {
                        let mx = ds[lo..hi].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        for i in lo..hi {
                            dg[i] = mx - ds[i];
                        }
                    }
                }
                cols.put("doc_sim", ds);
                cols.put("doc_sim_gap", dg);
            }
            let cx = Ctx {
                text,
                mentions,
                n_mentions: n,
                window_vecs: qv.as_deref(),
                dense_chars: self.dense.as_ref().map_or(0, |dn| dn.chars),
                pairs: &ps.pairs,
                groups: &ps.groups,
                pv: &pv,
                indptr: pipe.indptr,
                indices: pipe.indices,
                max_out_degree: pipe.max_out_degree,
            };
            for (name, v) in pipe.extras.columns(&cx, &pipe.ranker_names) {
                cols.put(name, v);
            }
            let block = perf::BLOCK_GBDT.load(Relaxed) && pipe.ranker.block_ok();
            let x = if trace || !block {
                cols.matrix(&pipe.ranker_names, m)
            } else {
                Vec::new()
            };
            let nf = pipe.ranker_names.len();
            perf::end(perf::S2_OTHER, t);
            let t = perf::start();
            let sc: Vec<f64> = if block {
                let colv: Vec<&[f64]> = pipe.ranker_names.iter().map(|nm| cols.get(nm)).collect();
                pipe.ranker.predict_cols(&colv, None, m)
            } else {
                (0..m)
                    .map(|r| pipe.ranker.predict_row(&x[r * nf..(r + 1) * nf]))
                    .collect()
            };
            perf::end(perf::S2_GBDT, t);
            let pos: HashMap<i32, usize> = seeds.iter().enumerate().map(|(k, &e)| (e, k)).collect();
            for &(lo, hi) in &ps.groups {
                let mut b = lo;
                for k in lo + 1..hi {
                    let (ek, eb) = (ps.pairs[k].1, ps.pairs[b].1);
                    let better = sc[k] > sc[b] || (sc[k] == sc[b] && pos[&ek] < pos[&eb]);
                    if better {
                        b = k;
                    }
                }
                best[ps.pairs[lo].0] = (ps.pairs[b].1, sc[b]);
            }
            if trace {
                tr.pairs2 = ps.pairs.clone();
                tr.x2 = x;
                tr.scores = sc;
            }
        }
        if trace {
            tr.kept = per;
            tr.best = best.clone();
        }
        perf::end(perf::TOTAL, t_all);
        (best, trace.then_some(tr))
    }
}

#[derive(Default)]
struct FxHasher(u64);
impl std::hash::Hasher for FxHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0.rotate_left(5) ^ x as u64).wrapping_mul(0x517cc1b727220a95);
        }
    }
    fn write_i32(&mut self, i: i32) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517cc1b727220a95);
    }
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
