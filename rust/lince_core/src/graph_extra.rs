//! `graph_extra` groups `pagerank` (log_pagerank, pagerank_rank) and `ppr` (ppr, ppr_gap): ports of
//! `Columns._extra_graph_columns` and `graph.signals.ppr_mass`.

use crate::npsum::pairwise;

pub const PAGERANK: [&str; 2] = ["log_pagerank", "pagerank_rank"];
pub const PPR: [&str; 2] = ["ppr", "ppr_gap"];

/// Forward CSR (the engine's graph) and the static reverse CSR of `data/kb/graph`.
pub struct Graphs<'a> {
    pub indptr: &'a [i32],
    pub indices: &'a [i32],
    pub rev_indptr: &'a [i64],
    pub rev_indices: &'a [i32],
    pub cap: Option<usize>,
}

impl Graphs<'_> {
    fn out(&self, u: i64) -> &[i32] {
        let u = u as usize;
        if u + 1 >= self.indptr.len() {
            return &[];
        }
        &self.indices[self.indptr[u] as usize..self.indptr[u + 1] as usize]
    }
    fn inn(&self, u: i64) -> &[i32] {
        let u = u as usize;
        if u + 1 >= self.rev_indptr.len() {
            return &[];
        }
        &self.rev_indices[self.rev_indptr[u] as usize..self.rev_indptr[u + 1] as usize]
    }
    fn ok(&self, deg: usize) -> bool {
        self.cap.is_none_or(|c| deg <= c)
    }
}

pub fn gap(v: &[f64], groups: &[(usize, usize)]) -> Vec<f64> {
    let mut g = vec![0.0; v.len()];
    for &(lo, hi) in groups {
        let mx = v[lo..hi].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        for i in lo..hi {
            g[i] = mx - v[i];
        }
    }
    g
}

/// Rank within the mention: number of candidates with a strictly larger value.
pub fn rank(v: &[f64], groups: &[(usize, usize)]) -> Vec<f64> {
    let mut r = vec![0.0; v.len()];
    for &(lo, hi) in groups {
        for i in lo..hi {
            r[i] = v[lo..hi].iter().filter(|&&q| q > v[i]).count() as f64;
        }
    }
    r
}

/// log(pagerank * n + 1e-9) and its rank; `n` is the entity count of the reverse CSR (`GraphAux.n`).
pub fn pagerank_cols(
    pr: &[f32],
    n: usize,
    ent: &[i32],
    groups: &[(usize, usize)],
) -> [Vec<f64>; 2] {
    let p: Vec<f64> = ent
        .iter()
        .map(|&e| pr.get(e as usize).copied().unwrap_or(0.0) as f64)
        .collect();
    let lg = p.iter().map(|&x| (x * n as f64 + 1e-9).ln()).collect();
    [lg, rank(&p, groups)]
}

/// Personalised PageRank from the other mentions' candidates: ppr = log(sum over the other mentions of
/// the walk mass on the candidate + 1e-6), ppr_gap to the best candidate of the mention.
pub fn ppr_cols(
    g: &Graphs,
    ent: &[i32],
    cm: &[usize],
    pv: &[f64],
    groups: &[(usize, usize)],
    n_mentions: usize,
    iters: usize,
    alpha: f64,
) -> [Vec<f64>; 2] {
    let m = ent.len();
    let mut score = vec![0.0; m];
    if n_mentions > 1 {
        let mut u: Vec<i64> = ent.iter().map(|&e| e as i64).collect();
        u.sort_unstable();
        u.dedup();
        let inv: Vec<usize> = ent
            .iter()
            .map(|&e| u.binary_search(&(e as i64)).unwrap())
            .collect();
        // restart columns: only mentions with candidates (the others stay zero)
        let cols: Vec<usize> = groups.iter().map(|&(lo, _)| cm[lo]).collect();
        let nc = cols.len();
        let mut restart = vec![0.0f64; u.len() * nc];
        for (c, &(lo, hi)) in groups.iter().enumerate() {
            let w: Vec<f64> = pv[lo..hi].iter().map(|&p| p.max(1e-3)).collect();
            let s = pairwise(&w);
            for k in lo..hi {
                restart[inv[k] * nc + c] += w[k - lo] / s;
            }
        }
        let x = ppr_mass(g, &u, &restart, nc, iters, alpha);
        let mut row = vec![0.0f64; n_mentions];
        for i in 0..m {
            row.fill(0.0);
            for (c, &j) in cols.iter().enumerate() {
                if j != cm[i] {
                    row[j] = x[inv[i] * nc + c];
                }
            }
            score[i] = (pairwise(&row) + 1e-6).ln();
        }
    }
    let gp = gap(&score, groups);
    [score, gp]
}

/// `signals.ppr_mass`: walk mass on every candidate (rows of `cands`, sorted unique) per restart column.
fn ppr_mass(
    g: &Graphs,
    cands: &[i64],
    restart: &[f64],
    nc: usize,
    iters: usize,
    alpha: f64,
) -> Vec<f64> {
    let mut nodes: Vec<i64> = cands.to_vec();
    for &c in cands {
        let o = g.out(c);
        if g.ok(o.len()) {
            nodes.extend(o.iter().map(|&v| v as i64));
        }
        let i = g.inn(c);
        if g.ok(i.len()) {
            nodes.extend(i.iter().map(|&v| v as i64));
        }
    }
    nodes.sort_unstable();
    nodes.dedup();
    let n = nodes.len();
    // undirected binary adjacency from the out-edges of the non-hub nodes inside the neighbourhood
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (a, &s) in nodes.iter().enumerate() {
        let o = g.out(s);
        if !g.ok(o.len()) {
            continue;
        }
        for &d in o {
            if let Ok(b) = nodes.binary_search(&(d as i64)) {
                adj[a].push(b as u32);
                adj[b].push(a as u32);
            }
        }
    }
    for r in adj.iter_mut() {
        r.sort_unstable();
        r.dedup();
    }
    let inv_deg: Vec<f64> = adj.iter().map(|r| 1.0 / (r.len().max(1) as f64)).collect();
    let mut r = vec![0.0f64; n * nc];
    let ci: Vec<usize> = cands
        .iter()
        .map(|c| nodes.binary_search(c).unwrap())
        .collect();
    for (k, &i) in ci.iter().enumerate() {
        r[i * nc..(i + 1) * nc].copy_from_slice(&restart[k * nc..(k + 1) * nc]);
    }
    let mut x = r.clone();
    let mut y = vec![0.0f64; n * nc];
    let keep = 1.0 - alpha;
    for _ in 0..iters {
        for (i, nb) in adj.iter().enumerate() {
            let yi = &mut y[i * nc..(i + 1) * nc];
            yi.fill(0.0);
            for &j in nb {
                let j = j as usize;
                let a = inv_deg[j];
                for (o, &xv) in yi.iter_mut().zip(&x[j * nc..(j + 1) * nc]) {
                    *o += a * xv;
                }
            }
        }
        for ((xv, &rv), &yv) in x.iter_mut().zip(&r).zip(&y) {
            *xv = keep * rv + alpha * yv;
        }
    }
    let mut out = vec![0.0f64; cands.len() * nc];
    for (k, &i) in ci.iter().enumerate() {
        out[k * nc..(k + 1) * nc].copy_from_slice(&x[i * nc..(i + 1) * nc]);
    }
    out
}
