//! Performance plumbing: per-stage timers, runtime switches for the fast paths (so old and new paths can be
//! compared in one process) and the sharded cross-document cache of label-level work.
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

// ---- stage timers -------------------------------------------------------------------------

pub const ENC_CTX: usize = 0;
pub const ENC_DOC: usize = 1;
pub const LABELS: usize = 2;
pub const SEARCH: usize = 3;
pub const PRIOR: usize = 4;
pub const DENSE_POOL: usize = 5;
pub const DENSE_SCORE: usize = 6;
pub const S1_FEAT: usize = 7;
pub const S1_GBDT: usize = 8;
pub const S2_FEAT: usize = 9;
pub const S2_COH: usize = 10;
pub const S2_KGE: usize = 11;
pub const S2_OTHER: usize = 12;
pub const S2_GBDT: usize = 13;
pub const TOTAL: usize = 14;
/// inside s2_other_cols
pub const S2_GRAPH_EXTRA: usize = 15;
pub const S2_GNN: usize = 16;
pub const S2_TYPES: usize = 17;
const NAMES: [&str; 18] = [
    "dense_encode_ctx",
    "dense_encode_doc",
    "labels",
    "candidates_exact_fuzzy",
    "prior",
    "dense_pool",
    "dense_score_topk",
    "s1_features",
    "s1_prune_gbdt",
    "s2_features",
    "s2_coherence",
    "s2_kge",
    "s2_other_cols",
    "s2_gbdt",
    "total_annotate",
    "s2_graph_extra",
    "s2_gnn",
    "s2_types",
];

static ON: AtomicBool = AtomicBool::new(false);
static NS: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];

#[inline]
pub fn start() -> Option<Instant> {
    if ON.load(Relaxed) {
        Some(Instant::now())
    } else {
        None
    }
}

#[inline]
pub fn end(id: usize, t: Option<Instant>) {
    if let Some(t) = t {
        NS[id].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// Enable or disable the per-stage timers (CPU time summed over threads).
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn profile_enable(on: bool) {
    ON.store(on, Relaxed);
}

/// Stage -> seconds since the last call (resets the counters).
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
pub fn profile_take<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (n, c) in NAMES.iter().zip(NS.iter()) {
        d.set_item(*n, c.swap(0, Relaxed) as f64 * 1e-9)?;
    }
    Ok(d)
}

// ---- runtime switches ---------------------------------------------------------------------

pub static PREFIX_ENCODE: AtomicBool = AtomicBool::new(true);
pub static BLOCK_GBDT: AtomicBool = AtomicBool::new(true);
pub static PRUNE_SKIP: AtomicBool = AtomicBool::new(true);
pub static PRUNE_EARLY_EXIT: AtomicBool = AtomicBool::new(false);
pub static CACHE_ON: AtomicBool = AtomicBool::new(true);
/// Accelerate's sgemm for the mention MLPs (macOS only; `matrixmultiply` when off or elsewhere).
pub static ACCELERATE: AtomicBool = AtomicBool::new(true);
/// Skip the stage-2 groups none of whose columns the ranker card lists (off: compute them all).
pub static SKIP_GROUPS: AtomicBool = AtomicBool::new(true);
pub static PREFIX_WINDOWS: AtomicU64 = AtomicU64::new(0);
pub static PREFIX_FALLBACK: AtomicU64 = AtomicU64::new(0);
pub static PRUNE_ROWS_TOTAL: AtomicU64 = AtomicU64::new(0);
pub static PRUNE_ROWS_SCORED: AtomicU64 = AtomicU64::new(0);
pub static CACHE_CAP: AtomicUsize = AtomicUsize::new(400_000);
pub static POOL_CAP: AtomicUsize = AtomicUsize::new(8_000);

/// Switch fast paths on/off (None keeps the current value): prefix_encode, block_gbdt, prune_skip,
/// prune_early_exit, cache, accelerate, skip_groups.
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (prefix_encode=None, block_gbdt=None, prune_skip=None, prune_early_exit=None, cache=None, cache_entries=None, pool_entries=None, accelerate=None, skip_groups=None))]
pub fn set_opts(
    prefix_encode: Option<bool>,
    block_gbdt: Option<bool>,
    prune_skip: Option<bool>,
    prune_early_exit: Option<bool>,
    cache: Option<bool>,
    cache_entries: Option<usize>,
    pool_entries: Option<usize>,
    accelerate: Option<bool>,
    skip_groups: Option<bool>,
) {
    for (v, a) in [
        (prefix_encode, &PREFIX_ENCODE),
        (block_gbdt, &BLOCK_GBDT),
        (prune_skip, &PRUNE_SKIP),
        (prune_early_exit, &PRUNE_EARLY_EXIT),
        (cache, &CACHE_ON),
        (accelerate, &ACCELERATE),
        (skip_groups, &SKIP_GROUPS),
    ] {
        if let Some(b) = v {
            a.store(b, Relaxed);
        }
    }
    if let Some(n) = cache_entries {
        CACHE_CAP.store(n, Relaxed);
    }
    if let Some(n) = pool_entries {
        POOL_CAP.store(n, Relaxed);
    }
}

/// Counters of the fast paths: prefix-sum windows / exact fallbacks, prune rows scored / total.
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (reset=false))]
pub fn counters<'py>(py: Python<'py>, reset: bool) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (n, a) in [
        ("prefix_windows", &PREFIX_WINDOWS),
        ("prefix_fallback", &PREFIX_FALLBACK),
        ("prune_rows_total", &PRUNE_ROWS_TOTAL),
        ("prune_rows_scored", &PRUNE_ROWS_SCORED),
    ] {
        d.set_item(
            n,
            if reset {
                a.swap(0, Relaxed)
            } else {
                a.load(Relaxed)
            },
        )?;
    }
    Ok(d)
}

// ---- sharded, bounded cache keyed by normalised label -----------------------------------

const SHARDS: usize = 64;

struct Entry<V> {
    gen: u64,
    a: Box<str>,
    b: Box<str>,
    tag: u8,
    v: V,
}

/// Label-level cache: key = (generation, tag, a, b); 64 shards of `Mutex<HashMap<hash, entry>>`.
/// A shard that reaches its capacity is cleared (bounded memory, no per-entry bookkeeping).
pub struct Cache<V> {
    shards: Vec<Mutex<HashMap<u64, Entry<V>>>>,
    cap: &'static AtomicUsize,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
}

fn hash_key(gen: u64, tag: u8, a: &str, b: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ gen.wrapping_mul(0x9e3779b97f4a7c15) ^ tag as u64;
    for chunk in [a.as_bytes(), &[0xffu8], b.as_bytes()] {
        let mut it = chunk.chunks_exact(8);
        for c in &mut it {
            h = (h.rotate_left(5) ^ u64::from_le_bytes(c.try_into().unwrap()))
                .wrapping_mul(0x517cc1b727220a95);
        }
        for &x in it.remainder() {
            h = (h.rotate_left(5) ^ x as u64).wrapping_mul(0x517cc1b727220a95);
        }
    }
    h ^ (h >> 29)
}

impl<V: Clone> Cache<V> {
    pub fn new(cap: &'static AtomicUsize) -> Self {
        Cache {
            shards: (0..SHARDS).map(|_| Mutex::new(HashMap::new())).collect(),
            cap,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    pub fn get_or_insert(&self, gen: u64, tag: u8, a: &str, b: &str, f: impl FnOnce() -> V) -> V {
        if !CACHE_ON.load(Relaxed) {
            return f();
        }
        let h = hash_key(gen, tag, a, b);
        let shard = &self.shards[(h >> 58) as usize % SHARDS];
        if let Some(e) = shard.lock().unwrap().get(&h) {
            if e.gen == gen && e.tag == tag && *e.a == *a && *e.b == *b {
                self.hits.fetch_add(1, Relaxed);
                return e.v.clone();
            }
        }
        self.misses.fetch_add(1, Relaxed);
        let v = f();
        let cap = (self.cap.load(Relaxed) / SHARDS).max(1);
        let mut g = shard.lock().unwrap();
        if g.len() >= cap {
            g.clear();
        }
        g.insert(
            h,
            Entry {
                gen,
                a: a.into(),
                b: b.into(),
                tag,
                v: v.clone(),
            },
        );
        v
    }

    pub fn clear(&self) {
        for s in &self.shards {
            s.lock().unwrap().clear();
        }
    }

    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| s.lock().unwrap().len()).sum()
    }
}

pub type Cands = Arc<[(i32, f64)]>;
/// Dense candidate pool of a label: entities (sorted) and their precomputed popularity bonus.
pub struct PoolEnt {
    pub ents: Vec<i32>,
    pub bonus: Vec<f64>,
}
pub type Ents = Arc<PoolEnt>;

pub struct Caches {
    pub gen: AtomicU64,
    pub phase: Cache<Cands>,
    pub prior: Cache<Cands>,
    pub pool: Cache<Ents>,
}

impl Caches {
    pub fn new() -> Self {
        Caches {
            gen: AtomicU64::new(1),
            phase: Cache::new(&CACHE_CAP),
            prior: Cache::new(&CACHE_CAP),
            pool: Cache::new(&POOL_CAP),
        }
    }
    pub fn clear(&self) {
        self.gen.fetch_add(1, Relaxed);
        self.phase.clear();
        self.prior.clear();
        self.pool.clear();
    }
}
