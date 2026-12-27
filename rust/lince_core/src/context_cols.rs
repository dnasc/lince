//! Feature groups that read the mention in context: `gnn_sim` (`gnn.gnn_columns`) and `types`
//! (`types.type_columns`).

use crate::coh::{dot8, Emb};
use crate::graph_extra::{gap, rank};
use crate::npsum::pairwise;

pub const GNN_SIM: [&str; 3] = ["gnn_sim", "gnn_rank", "gnn_gap"];
pub const GNN_COH: [&str; 3] = ["gnn_coh", "gnn_coh_w", "gnn_coh_gap"];
pub const TYPES: [&str; 8] = [
    "type_n",
    "type_sum",
    "type_mean",
    "type_cos",
    "type_ll",
    "type_max",
    "type_ll_gap",
    "type_cos_gap",
];

/// gnn_sim = ctx . z (-1 without a vector), its rank and gap within the mention.
pub fn gnn_sim_cols(
    z: &Emb,
    has: &[bool],
    ctx: &[f32],
    pairs: &[(usize, i32)],
    groups: &[(usize, usize)],
) -> [Vec<f64>; 3] {
    let d = z.d;
    let ent: Vec<i32> = pairs.iter().map(|p| p.1).collect();
    let zr = z.gather(&ent);
    let sim: Vec<f64> = pairs
        .iter()
        .enumerate()
        .map(|(i, &(mi, e))| {
            if e >= 0 && has.get(e as usize).copied().unwrap_or(false) {
                dot8(&ctx[mi * d..(mi + 1) * d], &zr[i * d..(i + 1) * d]) as f64
            } else {
                -1.0
            }
        })
        .collect();
    let (r, g) = (rank(&sim, groups), gap(&sim, groups));
    [sim, r, g]
}

/// Entity -> type-vocabulary ids (CSR); rows past the end have no types.
pub struct TypeSets {
    pub indptr: &'static [i64],
    pub indices: &'static [i16],
}

impl TypeSets {
    fn get(&self, e: i32) -> &[i16] {
        let e = e as usize;
        if e + 1 >= self.indptr.len() {
            return &[];
        }
        &self.indices[self.indptr[e] as usize..self.indptr[e + 1] as usize]
    }
}

/// `type_columns` from `prob` (n_mentions x k, float32): float32 sums as numpy, -1 for untyped entities.
pub fn type_cols(
    prob: &[f32],
    k: usize,
    ts: &TypeSets,
    pairs: &[(usize, i32)],
    groups: &[(usize, usize)],
) -> [Vec<f64>; 8] {
    let m = pairs.len();
    let n_m = prob.len() / k.max(1);
    let (eps_lo, eps_hi) = (1e-4f64 as f32, (1.0f64 - 1e-4) as f32);
    let mut logit = vec![0f32; prob.len()];
    let mut base = vec![0f32; n_m];
    let mut pnorm = vec![0f32; n_m];
    let mut tmp = vec![0f32; k];
    for i in 0..n_m {
        let row = &prob[i * k..(i + 1) * k];
        for (j, &q) in row.iter().enumerate() {
            let p = q.clamp(eps_lo, eps_hi);
            let l1 = (-p).ln_1p();
            logit[i * k + j] = p.ln() - l1;
            tmp[j] = l1;
        }
        base[i] = pairwise(&tmp);
        for (t, &q) in tmp.iter_mut().zip(row) {
            *t = q * q;
        }
        pnorm[i] = pairwise(&tmp).sqrt() + 1e-9f64 as f32;
    }
    let mut c: [Vec<f64>; 8] = std::array::from_fn(|_| vec![-1.0; m]);
    c[0].fill(0.0);
    let mut pi: Vec<f32> = Vec::new();
    let mut li: Vec<f32> = Vec::new();
    for (r, &(i, e)) in pairs.iter().enumerate() {
        let t = ts.get(e);
        if t.is_empty() {
            continue;
        }
        pi.clear();
        li.clear();
        pi.extend(t.iter().map(|&j| prob[i * k + j as usize]));
        li.extend(t.iter().map(|&j| logit[i * k + j as usize]));
        let s = pairwise(&pi);
        let sq = (t.len() as f64).sqrt();
        c[0][r] = t.len() as f64;
        c[1][r] = s as f64;
        c[2][r] = (s / t.len() as f32) as f64;
        c[3][r] = s as f64 / (pnorm[i] as f64 * sq);
        c[4][r] = (base[i] + pairwise(&li)) as f64 / sq;
        c[5][r] = pi.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    }
    for &(lo, hi) in groups {
        for (src, dst) in [(4, 6), (3, 7)] {
            let best = (lo..hi)
                .filter(|&r| c[0][r] > 0.0)
                .map(|r| c[src][r])
                .fold(f64::NEG_INFINITY, f64::max);
            if best == f64::NEG_INFINITY {
                continue;
            }
            for r in lo..hi {
                c[dst][r] = if c[0][r] > 0.0 {
                    best - c[src][r]
                } else {
                    -1.0
                };
            }
        }
    }
    c
}
