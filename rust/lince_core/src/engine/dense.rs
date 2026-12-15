use super::{facts, h2f, Dense, Engine, Prefix, F_DENSE, TYPE_OTHER};
use crate::perf::{self, PoolEnt};
use model2vec_rs::model::StaticModel;
use std::collections::HashMap;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

pub(super) fn py_isspace(c: char) -> bool {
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

struct PrefixTables {
    words: Vec<(u32, u32)>,
    toff: Vec<u32>,
    sums: Vec<f64>,
}

impl Engine {
    /// f16 row . f32 query, 8 independent lanes (as `dense_topk`).
    pub(super) fn dot(&self, dn: &Dense, e: i32, q: &[f32]) -> f32 {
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
    pub(super) fn add_dense(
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
    pub(super) fn encode(&self, dn: &Dense, text: &str, mentions: &[(usize, usize)]) -> Vec<f32> {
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
    pub(super) fn encode_doc(&self, dn: &Dense, text: &str) -> Vec<f32> {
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
}

/// Token embedding table for the prefix-sum encoder, when the model is a plain mean-pooled F32 table (no token
/// weights / mapping) and reproduces `encode_single` on probe texts; None otherwise.
pub(super) fn load_prefix(dir: &str, model: &StaticModel) -> Option<Prefix> {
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
