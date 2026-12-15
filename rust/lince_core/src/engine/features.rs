use super::dense::py_isspace;
use super::{Engine, Pipe, F_DENSE, F_EXACT, F_FUZZY, F_PRIOR};
use std::collections::HashMap;

/// Named f64 columns, one value per (mention, candidate) pair.
pub(super) struct Cols {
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
    pub(super) fn put(&mut self, name: &'static str, v: Vec<f64>) {
        self.names.push(name);
        self.data.push(v);
    }
    pub(super) fn get(&self, name: &str) -> &[f64] {
        let i = self.names.iter().position(|n| *n == name).expect("column");
        &self.data[i]
    }
    pub(super) fn matrix(&self, names: &[&str], m: usize) -> Vec<f64> {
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
pub(super) struct Pairs {
    pub(super) pairs: Vec<(usize, i32)>,
    pub(super) groups: Vec<(usize, usize)>,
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

pub(super) fn py_split_count(s: &str) -> usize {
    s.split(py_isspace).filter(|t| !t.is_empty()).count()
}

impl Engine {
    pub(super) fn cheap_cols(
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
    pub(super) fn coherence(&self, pipe: &Pipe, ps: &Pairs, n_mentions: usize) -> Vec<f64> {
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
