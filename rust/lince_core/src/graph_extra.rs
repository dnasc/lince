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
    let (ptr, adj) = neighbourhood_csr(g, &nodes);
    let inv_deg: Vec<f64> = ptr
        .windows(2)
        .map(|w| 1.0 / ((w[1] - w[0]).max(1) as f64))
        .collect();
    let ci: Vec<usize> = cands
        .iter()
        .map(|c| nodes.binary_search(c).unwrap())
        .collect();
    // columns in blocks of B (zero padded), each block a (n, B) slab: the B sums of a row stay in
    // registers over its edges. Per (row, column) the terms and their order are those of `pt @ x`
    // (1/deg[j] * x[j] over sorted j), so the values do not change.
    let nb = nc.div_ceil(B);
    let at = |b: usize, i: usize| b * n + i;
    let mut r = vec![[0.0f64; B]; nb * n];
    for (k, &i) in ci.iter().enumerate() {
        for c in 0..nc {
            r[at(c / B, i)][c % B] = restart[k * nc + c];
        }
    }
    let mut x = r.clone();
    let mut xs = vec![[0.0f64; B]; nb * n];
    let keep = 1.0 - alpha;
    for _ in 0..iters {
        for b in 0..nb {
            for (i, &a) in inv_deg.iter().enumerate() {
                let (src, dst) = (&x[at(b, i)], &mut xs[at(b, i)]);
                for t in 0..B {
                    dst[t] = a * src[t];
                }
            }
        }
        for b in 0..nb {
            let slab = &xs[at(b, 0)..at(b + 1, 0)];
            for i in 0..n {
                let mut acc = [0.0f64; B];
                for &j in &adj[ptr[i]..ptr[i + 1]] {
                    let v = &slab[j as usize];
                    for t in 0..B {
                        acc[t] += v[t];
                    }
                }
                let (xi, ri) = (&mut x[at(b, i)], &r[at(b, i)]);
                for t in 0..B {
                    xi[t] = keep * ri[t] + alpha * acc[t];
                }
            }
        }
    }
    let mut out = vec![0.0f64; cands.len() * nc];
    for (k, &i) in ci.iter().enumerate() {
        for c in 0..nc {
            out[k * nc + c] = x[at(c / B, i)][c % B];
        }
    }
    out
}

const B: usize = 8;

/// Open-addressing map from node id (non-negative; -1 marks an empty slot) to its row in the
/// sorted neighbourhood.
struct Rows {
    keys: Vec<i64>,
    rows: Vec<u32>,
    mask: usize,
}

impl Rows {
    fn new(nodes: &[i64]) -> Self {
        let cap = (2 * nodes.len()).next_power_of_two().max(2);
        let mut t = Rows {
            keys: vec![-1; cap],
            rows: vec![0; cap],
            mask: cap - 1,
        };
        for (i, &v) in nodes.iter().enumerate().filter(|p| *p.1 >= 0) {
            let mut h = Self::slot(v, t.mask);
            while t.keys[h] >= 0 {
                h = (h + 1) & t.mask;
            }
            t.keys[h] = v;
            t.rows[h] = i as u32;
        }
        t
    }
    fn slot(v: i64, mask: usize) -> usize {
        ((v as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as usize & mask
    }
    fn get(&self, v: i64) -> Option<u32> {
        if v < 0 {
            return None;
        }
        let mut h = Self::slot(v, self.mask);
        loop {
            match self.keys[h] {
                k if k == v => return Some(self.rows[h]),
                -1 => return None,
                _ => h = (h + 1) & self.mask,
            }
        }
    }
}

/// Undirected binary adjacency among `nodes` (sorted, unique, non-negative) from the out-edges of
/// its non-hub nodes, as a CSR with sorted rows. Rows are looked up in a hash table and bucketed
/// by a counting sort: with a binary search per out-edge and a global sort of the edge list this
/// step took as long as the eight walk iterations.
fn neighbourhood_csr(g: &Graphs, nodes: &[i64]) -> (Vec<usize>, Vec<u32>) {
    let n = nodes.len();
    let rows = Rows::new(nodes);
    let mut edges: Vec<(u32, u32)> = Vec::new();
    for (a, &s) in nodes.iter().enumerate() {
        let o = g.out(s);
        if !g.ok(o.len()) {
            continue;
        }
        for &d in o {
            if let Some(b) = rows.get(d as i64) {
                edges.push((a as u32, b));
            }
        }
    }
    let mut cnt = vec![0usize; n + 1];
    for &(a, b) in &edges {
        cnt[a as usize + 1] += 1;
        cnt[b as usize + 1] += 1;
    }
    for i in 0..n {
        cnt[i + 1] += cnt[i];
    }
    let mut fill = cnt.clone();
    let mut adj = vec![0u32; cnt[n]];
    for &(a, b) in &edges {
        adj[fill[a as usize]] = b;
        fill[a as usize] += 1;
        adj[fill[b as usize]] = a;
        fill[b as usize] += 1;
    }
    let mut ptr = vec![0usize; n + 1];
    let mut w = 0;
    for i in 0..n {
        let (lo, hi) = (cnt[i], cnt[i + 1]);
        adj[lo..hi].sort_unstable();
        let mut last = None;
        for k in lo..hi {
            let v = adj[k];
            if last != Some(v) {
                adj[w] = v;
                w += 1;
                last = Some(v);
            }
        }
        ptr[i + 1] = w;
    }
    adj.truncate(w);
    (ptr, adj)
}
