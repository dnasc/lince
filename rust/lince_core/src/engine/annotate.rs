use super::features::py_split_count;
use super::{char_spans, Engine};
use crate::coh;
use crate::digits::py_isdigit;
use crate::extras::Ctx;
use crate::perf;
use crate::stage1;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering::Relaxed;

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
    /// `Disambiguator.run` for the ranker/fast configuration; `trace` also keeps the intermediates.
    pub(super) fn annotate_impl(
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
        let (mut per, mut seeds, priors, meta_v, coref) =
            self.run(text, &spans, tags, mentions, qv.as_deref());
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
                let ck = self.cfg.coref.as_ref().map_or(0, |c| c.k);
                for (&(lo, _), rows) in ps.groups.iter().zip(&kept) {
                    let mut keep: HashSet<i32> = rows.iter().map(|&r| ps.pairs[r].1).collect();
                    // `keep_best`: a linked mention also keeps the antecedent's top `coref_k`
                    if let Some((_, _, info)) = coref.info.get(&ps.pairs[lo].0) {
                        let mi = ps.pairs[lo].0;
                        keep.extend(
                            per[mi]
                                .iter()
                                .filter(|e| info.get(e).is_some_and(|&r| r < ck)),
                        );
                    }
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
        if self.cfg.coref.is_some() {
            for (name, v) in self.coref_cols(&coref, &ps.pairs, &pr) {
                cols.put(name, v);
            }
        }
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
