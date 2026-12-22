//! Phase 1 of the Rust engine: candidate generation (string + prior) over zero-copy views of the
//! MemIndex arrays. Reproduces `Disambiguator._candidates` for the base snapshot (no overlay).
use super::{facts, Engine, Out, Row, F_EXACT, F_FUZZY, F_PRIOR, TYPE_OTHER};
use crate::perf;
use crate::text::{
    clean_affix_impl, duck_hash_bytes, duck_key_impl, duck_tokens_impl, ngram_impl, preprocess_impl,
};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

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

impl Engine {
    pub(super) fn deg(&self, e: i32) -> i64 {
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

    pub(super) fn prior(&self, q: &str, k: usize) -> Vec<(i32, f64)> {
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
    pub(super) fn dense_pool(&self, label: &str, pool: usize) -> Vec<i32> {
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

    /// `tags` and `chars` (code-point offsets) are read by coreference only.
    pub(super) fn run(
        &self,
        text: &str,
        spans: &[(usize, usize)],
        tags: &[u8],
        chars: &[(usize, usize)],
        qv: Option<&[f32]>,
    ) -> Out {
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

        let coref = match &cfg.coref {
            Some(cc) => self.coref(cc, &surf, tags, chars, &mut per, &priors),
            None => super::coref::Coref::default(),
        };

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
        (per, seeds, priors, meta_out, coref)
    }
}
