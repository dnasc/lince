//! Phase 1 of the Rust engine: candidate generation (string + prior) over zero-copy views of the
//! MemIndex arrays. Reproduces `Disambiguator._candidates` for the base snapshot (no overlay).
//!
//! The arrays are owned by Python (numpy arrays / Arrow buffers viewed as numpy arrays); the engine
//! keeps strong references to them and reads them through `&'static` slices. They must not be
//! mutated or resized while the engine lives (the MemIndex arrays are immutable snapshots).
use crate::text::{clean_affix_impl, duck_hash_bytes, duck_key_impl, duck_tokens_impl, ngram_impl, preprocess_impl};
use half::f16;
use model2vec_rs::model::StaticModel;
use numpy::{Element, PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};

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
    rows: usize,
    d: usize,
    k: usize,
    pool: usize,
    pop: f64,
    gate: f64,
    chars: usize,
}

#[pyclass(frozen)]
pub struct Engine {
    _keep: Vec<PyObject>,
    uri: Utf8,
    a: Arrays,
    cfg: Cfg,
    dense: Option<Dense>,
}

fn get_arr<'py>(d: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(name)?.ok_or_else(|| PyValueError::new_err(format!("missing array '{name}'")))
}

fn view<T: Element>(d: &Bound<'_, PyDict>, name: &str, keep: &mut Vec<PyObject>) -> PyResult<&'static [T]> {
    let obj = get_arr(d, name)?;
    let arr = obj
        .downcast::<PyArray1<T>>()
        .map_err(|e| PyValueError::new_err(format!("array '{name}': {e}")))?;
    let ro = arr.try_readonly().map_err(|e| PyValueError::new_err(format!("array '{name}': {e}")))?;
    let s = ro.as_slice().map_err(|e| PyValueError::new_err(format!("array '{name}' must be contiguous: {e}")))?;
    // SAFETY: the array object is kept alive in `keep` for the engine's lifetime and is never mutated.
    let s: &'static [T] = unsafe { std::mem::transmute::<&[T], &'static [T]>(s) };
    keep.push(obj.unbind());
    Ok(s)
}

fn view2<T: Element>(d: &Bound<'_, PyDict>, name: &str, keep: &mut Vec<PyObject>) -> PyResult<(&'static [T], usize, usize)> {
    let obj = get_arr(d, name)?;
    let arr = obj
        .downcast::<PyArray2<T>>()
        .map_err(|e| PyValueError::new_err(format!("array '{name}': {e}")))?;
    let ro = arr.try_readonly().map_err(|e| PyValueError::new_err(format!("array '{name}': {e}")))?;
    let s = ro.as_slice().map_err(|e| PyValueError::new_err(format!("array '{name}' must be C-contiguous: {e}")))?;
    let (r, c) = (arr.shape()[0], arr.shape()[1]);
    // SAFETY: as in `view`.
    let s: &'static [T] = unsafe { std::mem::transmute::<&[T], &'static [T]>(s) };
    keep.push(obj.unbind());
    Ok((s, r, c))
}

fn utf8(d: &Bound<'_, PyDict>, name: &str, keep: &mut Vec<PyObject>) -> PyResult<Utf8> {
    let offs_name = format!("{name}_offsets");
    let off = match view::<i32>(d, &offs_name, keep) {
        Ok(o) => Offs::I32(o),
        Err(_) => Offs::I64(view::<i64>(d, &offs_name, keep)?),
    };
    let data = view::<u8>(d, &format!("{name}_data"), keep)?;
    Ok(Utf8 { off, data })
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
        if k.contains(label) && k != label && best.is_none_or(|b| k.chars().count() < b.chars().count()) {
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
type Out = (Vec<Vec<i32>>, Vec<i32>, Vec<(usize, i32, f64)>, Vec<(usize, i32, u8, f64)>);

fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c) // Python str.isspace / re \s
}

/// Python `context_window` on code points: the mention with up to `chars` characters each side,
/// cut at word boundaries, whitespace collapsed and stripped.
fn context_window(text: &[char], s: usize, e: usize, chars: usize) -> String {
    let n = text.len();
    let sl = |a: usize, b: usize| -> &[char] {
        let (a, b) = (a.min(n), b.min(n));
        if a < b { &text[a..b] } else { &[] }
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
        let mut lids: Vec<i32> =
            self.lid_range(duck_hash_bytes(key.as_bytes())).iter().copied().filter(|&l| self.a.l_kind[l as usize] == kind).collect();
        lids.sort_unstable();
        let mut rows: Vec<Row> = lids.iter().map(|&l| (self.a.l_entity[l as usize], self.a.l_text.get(l as usize))).collect();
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
        let mut lists: Vec<&'static [i32]> = toks.iter().map(|t| self.postings(duck_hash_bytes(t.as_bytes()))).collect();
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
        (lo..hi).map(|i| (self.a.pem_entity[i], self.a.pem_p[i])).collect()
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
        let mut lists: Vec<&'static [i32]> = toks.iter().map(|t| self.postings(duck_hash_bytes(t.as_bytes()))).collect();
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
                acc[j] += r[j].to_f32() * qq[j];
            }
        }
        let mut s: f32 = acc.iter().sum();
        for (r, qq) in rc.remainder().iter().zip(qc.remainder()) {
            s += r.to_f32() * qq;
        }
        s
    }

    /// `Disambiguator._add_dense` for the mentions in `todo` (longest-first order irrelevant here).
    fn add_dense(&self, dn: &Dense, qv: &[f32], todo: &[usize], labels: &[String], per: &mut [Vec<i32>],
                 meta: &mut HashMap<(usize, i32), (u8, f64)>) {
        for &i in todo {
            let ents = self.dense_pool(&labels[i], dn.pool);
            if ents.is_empty() {
                continue;
            }
            let q = &qv[i * dn.d..(i + 1) * dn.d];
            let sims: Vec<f64> = ents
                .iter()
                .map(|&e| self.dot(dn, e, q) as f64 + dn.pop * (self.deg(e) as f64).ln_1p())
                .collect();
            let k = (dn.k * 3).min(sims.len());
            let mut ord: Vec<u32> = (0..sims.len() as u32).collect();
            let cmp = |a: &u32, b: &u32| sims[*b as usize].total_cmp(&sims[*a as usize]).then(a.cmp(b));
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
        }
    }

    fn encode(&self, dn: &Dense, text: &str, mentions: &[(usize, usize)]) -> Vec<f32> {
        let chars: Vec<char> = text.chars().collect();
        let mut out = vec![0f32; mentions.len() * dn.d];
        for (row, &(s, e)) in out.chunks_mut(dn.d).zip(mentions) {
            let w = context_window(&chars, s, e, dn.chars);
            let v = if w.is_empty() { vec![0f32; dn.d] } else { dn.model.encode_single(&w) };
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            for (o, x) in row.iter_mut().zip(&v) {
                *o = x / norm;
            }
        }
        out
    }

    fn run(&self, text: &str, spans: &[(usize, usize)], qv: Option<&[f32]>) -> Out {
        let (a, cfg) = (&self.a, &self.cfg);
        let n = spans.len();
        let surf: Vec<&str> = spans.iter().map(|&(s, e)| &text[s..e]).collect();
        let nch: Vec<usize> = surf.iter().map(|s| s.chars().count()).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&x, &y| nch[y].cmp(&nch[x]).then(x.cmp(&y))); // longest first, stable
        let mut seen: Vec<String> = Vec::new();
        let mut labels = vec![String::new(); n];
        for &i in &order {
            let mut label = surf[i].to_string();
            if cfg.heuristic_expansion {
                label = heuristic_expansion(&mut seen, &label);
            }
            labels[i] = preprocess_impl(&clean_affix_impl(&label));
        }

        let mut per: Vec<Vec<i32>> = vec![Vec::new(); n];
        let mut meta: HashMap<(usize, i32), (u8, f64)> = HashMap::new();
        let mut pending = order.clone();
        for (kind, exact) in [(0i8, true), (cfg.fuzzy_kind, false)] {
            if pending.is_empty() {
                break;
            }
            let mut still = Vec::new();
            for &i in &pending {
                let (cands, q) = self.search_fallback(&labels[i], kind, exact);
                let mut added = false;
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
            pending = still;
        }

        let fetch = cfg.prior_k.max(100);
        let mut priors: Vec<(usize, i32, f64)> = Vec::new();
        for &i in &order {
            let mut merged: Vec<(i32, f64)> = Vec::new();
            let mut pos: HashMap<i32, usize> = HashMap::new();
            let mut both = self.prior(&labels[i], fetch);
            both.extend(self.prior(surf[i], fetch));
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
            for &(e, p) in &merged {
                priors.push((i, e, p));
            }
            if cfg.prior_k > 0 {
                let mut top = merged.clone();
                top.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
                for &(e, _) in top.iter().take(cfg.prior_k) {
                    if !per[i].contains(&e) {
                        per[i].push(e);
                    }
                    meta.entry((i, e)).or_insert((0, -1.0)).0 |= F_PRIOR;
                }
            }
        }

        if let (Some(dn), Some(qv)) = (&self.dense, qv) {
            if dn.k > 0 {
                let mut top = vec![0f64; n];
                for &(i, _, p) in &priors {
                    top[i] = top[i].max(p);
                }
                let todo: Vec<usize> = order.iter().copied().filter(|&i| top[i] < dn.gate).collect();
                self.add_dense(dn, qv, &todo, &labels, &mut per, &mut meta);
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

#[pymethods]
impl Engine {
    /// `arrays`: name -> 1-d numpy array. Arrow arrays are passed as `<name>_offsets` / `<name>_data`
    /// (int32 or int64 offsets, uint8 data) for `l_text` and `uri`.
    #[new]
    #[pyo3(signature = (arrays, prior_k=30, common_entities=true, heuristic_expansion=true,
                        threshold_trigram=0.87, search_limit=100, fuzzy_kind=0, model_dir=None, dense_k=0,
                        dense_pool=50_000, dense_pop=0.05, dense_gate=0.9, context_chars=150))]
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
    ) -> PyResult<Self> {
        let mut k: Vec<PyObject> = Vec::new();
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
                    return Err(PyValueError::new_err("model dimension differs from dense_vectors"));
                }
                Some(Dense { model, vecs, rows, d, k: dense_k, pool: dense_pool.max(1), pop: dense_pop, gate: dense_gate, chars: context_chars })
            }
        };
        Ok(Engine {
            _keep: k,
            uri,
            a,
            dense,
            cfg: Cfg { prior_k, common_entities, heuristic_expansion, threshold: threshold_trigram, search_limit, fuzzy_kind },
        })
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
    ) -> PyResult<(Vec<Vec<i32>>, Vec<i32>, Bound<'py, PyDict>, Vec<(usize, i32, u8, f64)>, Option<Bound<'py, PyArray2<f32>>>)> {
        let ((per, seeds, priors, meta), qv) = py.allow_threads(|| {
            let spans = char_spans(doc_text, &mentions);
            let qv = self.dense.as_ref().map(|dn| self.encode(dn, doc_text, &mentions));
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

/// Python slice semantics on code-point offsets -> byte offsets.
fn char_spans(text: &str, mentions: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if text.is_ascii() {
        let n = text.len();
        return mentions.iter().map(|&(s, e)| {
            let s = s.min(n);
            (s, e.min(n).max(s))
        }).collect();
    }
    let mut idx: Vec<usize> = text.char_indices().map(|(b, _)| b).collect();
    idx.push(text.len());
    let n = idx.len() - 1;
    mentions.iter().map(|&(s, e)| {
        let s = s.min(n);
        (idx[s], idx[e.min(n).max(s)])
    }).collect()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()
}
