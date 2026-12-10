//! Embedding coherence with the other mentions (`Columns._kge_columns`, `gnn.gnn_columns`): mean over the
//! other mentions of the best cosine to their candidates (plain and prior-weighted), and its gap.

use crate::engine::h2f;
use half::f16;

pub struct Emb {
    pub vecs: &'static [f16],
    pub rows: usize,
    pub d: usize,
}

impl Emb {
    /// f32 rows of `ent` (zero rows outside the table).
    pub fn gather(&self, ent: &[i32]) -> Vec<f32> {
        let d = self.d;
        let mut out = vec![0f32; ent.len() * d];
        for (o, &e) in out.chunks_mut(d).zip(ent) {
            let r = e as usize;
            if e >= 0 && r < self.rows {
                for (x, &h) in o.iter_mut().zip(&self.vecs[r * d..(r + 1) * d]) {
                    *x = h2f(h);
                }
            }
        }
        out
    }
}

/// 8-lane f32 dot product.
pub fn dot8(x: &[f32], y: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let mut xc = x.chunks_exact(8);
    let mut yc = y.chunks_exact(8);
    for (p, q) in (&mut xc).zip(&mut yc) {
        for j in 0..8 {
            acc[j] += p[j] * q[j];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (p, q) in xc.remainder().iter().zip(yc.remainder()) {
        s += p * q;
    }
    s
}

/// coh, coh_w, gap (zeros with fewer than two mentions).
pub fn coherence(
    emb: &Emb,
    pairs: &[(usize, i32)],
    groups: &[(usize, usize)],
    pv: &[f64],
    n_mentions: usize,
) -> [Vec<f64>; 3] {
    let m = pairs.len();
    let (mut coh, mut cw, mut gap) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
    if n_mentions <= 1 {
        return [coh, cw, gap];
    }
    let d = emb.d;
    let ent: Vec<i32> = pairs.iter().map(|p| p.1).collect();
    let e = emb.gather(&ent);
    let mut cos = vec![0f32; m * m];
    for a in 0..m {
        for b in a..m {
            let v = dot8(&e[a * d..(a + 1) * d], &e[b * d..(b + 1) * d]);
            cos[a * m + b] = v;
            cos[b * m + a] = v;
        }
    }
    let w: Vec<f32> = pv.iter().map(|&p| p.max(1e-3) as f32).collect();
    for i in 0..m {
        let own = pairs[i].0;
        let (mut s, mut sw, mut cnt) = (0f64, 0f64, 0usize);
        for &(lo, hi) in groups {
            if pairs[lo].0 == own {
                continue;
            }
            let (mut b, mut bw) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for k in lo..hi {
                let c = cos[i * m + k];
                b = b.max(c);
                bw = bw.max(c * w[k]);
            }
            s += b as f64;
            sw += bw as f64;
            cnt += 1;
        }
        let cnt = cnt.max(1) as f64;
        coh[i] = s / cnt;
        cw[i] = sw / cnt;
    }
    for &(lo, hi) in groups {
        let mx = coh[lo..hi]
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        for i in lo..hi {
            gap[i] = mx - coh[i];
        }
    }
    [coh, cw, gap]
}
