//! In-document coreference: which mention borrows candidates from which (`index/candidates.py`
//! `_add_coref`, `index/coref.py`). The three link sources of `Settings.coref_links`, the pair
//! features of the pairwise model, and the borrowing itself.
use super::Engine;
use crate::gbdt::Gbdt;
use pyo3::exceptions::PyValueError;
use pyo3::PyResult;
use std::collections::{HashMap, HashSet};
use unicode_general_category::{get_general_category as gc, GeneralCategory as G};
use unicode_normalization::UnicodeNormalization;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Links {
    Subset,
    Tokens,
    Model,
}

pub struct CorefCfg {
    pub k: usize,
    pub links: Links,
    pub threshold: f64,
    pub model: Option<Gbdt>,
}

impl CorefCfg {
    pub fn uses_tags(&self) -> bool {
        !matches!(self.links, Links::Subset)
    }

    /// None when coreference is off; refuses an unknown link source or a model that does not fit.
    pub fn new(
        on: bool,
        k: usize,
        links: &str,
        threshold: f64,
        model: Option<Gbdt>,
    ) -> PyResult<Option<CorefCfg>> {
        if !on {
            return Ok(None);
        }
        let links = match links {
            "subset" => Links::Subset,
            "tokens" => Links::Tokens,
            "model" => Links::Model,
            other => {
                return Err(PyValueError::new_err(format!(
                    "coref_links: unknown {other:?}"
                )))
            }
        };
        match (&model, links) {
            (None, Links::Model) => {
                Err(PyValueError::new_err("coref_links 'model' needs pair_json"))
            }
            (Some(m), _) if m.n_categorical() > 0 || m.n_features() != PAIR_FEATURES => {
                Err(PyValueError::new_err(format!(
                    "pair model must have {PAIR_FEATURES} float features and no categorical ones \
                     (has {} and {})",
                    m.n_features(),
                    m.n_categorical()
                )))
            }
            _ => Ok(Some(CorefCfg {
                k,
                links,
                threshold,
                model,
            })),
        }
    }
}

/// Per linked mention: (antecedent, its candidates before borrowing, rank of each by prior); the
/// borrowed (mention, entity) pairs; the link probability per linked mention.
#[derive(Default)]
pub struct Coref {
    pub info: HashMap<usize, (usize, HashSet<i32>, HashMap<i32, usize>)>,
    pub added: HashSet<(usize, i32)>,
    pub p: HashMap<usize, f64>,
    pub tokens: Vec<usize>,
}

const PER: u8 = 1;
/// Length of `index/coref.py` `PAIR_FEATURES`.
pub const PAIR_FEATURES: usize = 17;

fn is_letter(c: char) -> bool {
    matches!(
        gc(c),
        G::UppercaseLetter
            | G::LowercaseLetter
            | G::TitlecaseLetter
            | G::ModifierLetter
            | G::OtherLetter
    )
}

fn is_number(c: char) -> bool {
    matches!(gc(c), G::DecimalNumber | G::LetterNumber | G::OtherNumber)
}

/// Python `str.isupper`: some cased character, none lower or title case.
fn py_isupper(s: &str) -> bool {
    s.chars().any(|c| c.is_uppercase())
        && !s
            .chars()
            .any(|c| c.is_lowercase() || gc(c) == G::TitlecaseLetter)
}

/// `candidates.mention_tokens`: the distinct `\w+` runs of the lower-cased surface.
pub fn word_tokens(s: &str) -> HashSet<String> {
    s.to_lowercase()
        .split(|c: char| !(is_letter(c) || is_number(c) || c == '_'))
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect()
}

/// `coref.fold`: NFKC, lower case, accents stripped, every run of non letters/digits to one space.
pub fn fold(text: &str) -> String {
    let lower = text.nfkc().collect::<String>().to_lowercase();
    let mut out = String::new();
    let mut gap = false;
    for c in lower.nfd() {
        let cat = gc(c);
        if matches!(cat, G::NonspacingMark | G::SpacingMark | G::EnclosingMark) {
            continue;
        }
        if is_letter(c) || is_number(c) {
            if gap && !out.is_empty() {
                out.push(' ');
            }
            out.push(c);
            gap = false;
        } else {
            gap = true;
        }
    }
    out
}

fn trigrams(s: &str) -> HashSet<[char; 3]> {
    let p: Vec<char> = format!("  {s} ").chars().collect();
    p.windows(3).map(|w| [w[0], w[1], w[2]]).collect()
}

fn dice(a: &str, b: &str) -> f64 {
    let (ta, tb) = (trigrams(a), trigrams(b));
    (2 * ta.intersection(&tb).count()) as f64 / (ta.len() + tb.len()) as f64
}

fn acronym(short: &str, long_toks: &[String]) -> bool {
    let letters: String = short.chars().filter(|&c| is_letter(c)).collect();
    let initials: String = long_toks.iter().filter_map(|t| t.chars().next()).collect();
    long_toks.len() >= 2
        && letters.chars().count() >= 2
        && py_isupper(&letters)
        && letters.to_lowercase() == initials
}

struct View<'a> {
    pos: usize,
    surface: &'a str,
    toks: Vec<String>,
    tag: u8,
    start: usize,
    end: usize,
    top: i32,
}

fn order<'a, 'b>(a: &'b View<'a>, b: &'b View<'a>) -> (&'b View<'a>, &'b View<'a>) {
    let ka = (a.toks.len() as i64, -(a.pos as i64));
    let kb = (b.toks.len() as i64, -(b.pos as i64));
    if ka <= kb {
        (a, b)
    } else {
        (b, a)
    }
}

/// `coref._features`, in `PAIR_FEATURES` order.
fn features(a: &View, b: &View) -> [f64; PAIR_FEATURES] {
    let (s, lo) = order(a, b);
    let n = s.toks.len();
    let (first, second) = if a.pos < b.pos { (a, b) } else { (b, a) };
    let ss: HashSet<&String> = s.toks.iter().collect();
    let ls: HashSet<&String> = lo.toks.iter().collect();
    let union = ss.union(&ls).count();
    let inter = ss.intersection(&ls).count();
    let f = |x: bool| x as u8 as f64;
    let shorter = 0 < n && n < lo.toks.len();
    [
        n as f64,
        lo.toks.len() as f64,
        f(s.toks == lo.toks),
        f(shorter && lo.toks[lo.toks.len() - n..] == s.toks[..]),
        f(shorter && lo.toks[..n] == s.toks[..]),
        inter as f64 / union.max(1) as f64,
        f(acronym(s.surface, &lo.toks)),
        dice(&s.toks.join(" "), &lo.toks.join(" ")),
        s.tag as f64,
        lo.tag as f64,
        a.pos.abs_diff(b.pos) as f64,
        ((second.start as i64 - first.end as i64).max(0) as f64).ln_1p(),
        f(lo.pos < s.pos),
        f(py_isupper(s.surface)),
        f(py_isupper(lo.surface)),
        f(s.top >= 0 && lo.top >= 0),
        f(s.top >= 0 && s.top == lo.top),
    ]
}

/// Tag codes for `Engine.candidates`: refused when missing and the links read them.
pub(super) fn given_tags(
    cfg: Option<&CorefCfg>,
    n: usize,
    tags: Option<Vec<Option<String>>>,
) -> PyResult<Vec<u8>> {
    match tags {
        Some(t) if t.len() != n => Err(PyValueError::new_err("one tag per mention")),
        Some(t) => Ok(super::tag_codes(
            &t.into_iter().map(|t| (0, 0, t)).collect::<Vec<_>>(),
        )),
        None if cfg.is_some_and(|c| c.uses_tags()) => Err(PyValueError::new_err(
            "coref_links tokens/model read NER tags: pass tags",
        )),
        None => Ok(vec![0u8; n]),
    }
}

/// Stable for any raw score; the same expression as Python's ``link_probability``.
pub(super) fn logistic(r: f64) -> f64 {
    if r >= 0.0 {
        1.0 / (1.0 + (-r).exp())
    } else {
        let e = r.exp();
        e / (1.0 + e)
    }
}

fn subset_links(surf: &[&str]) -> Vec<(usize, usize, f64)> {
    let toks: Vec<HashSet<String>> = surf.iter().map(|s| word_tokens(s)).collect();
    let mut out = Vec::new();
    for (i, ti) in toks.iter().enumerate() {
        if ti.is_empty() {
            continue;
        }
        let mut best: Option<((usize, i64, i64), usize)> = None;
        for (j, tj) in toks.iter().enumerate() {
            if j != i && tj.len() > ti.len() && ti.is_subset(tj) {
                let key = (tj.len(), -(i.abs_diff(j) as i64), -((j > i) as i64));
                if best.is_none_or(|b| key > b.0) {
                    best = Some((key, j));
                }
            }
        }
        if let Some((_, j)) = best {
            out.push((i, j, 1.0));
        }
    }
    out
}

fn token_links(surf: &[&str], tags: &[u8]) -> Vec<(usize, usize, f64)> {
    let toks: Vec<Vec<String>> = surf
        .iter()
        .map(|s| {
            fold(s)
                .split(' ')
                .filter(|t| !t.is_empty())
                .map(str::to_string)
                .collect()
        })
        .collect();
    let mut out = Vec::new();
    for (i, ti) in toks.iter().enumerate() {
        let mut best: Option<((i64, i64), usize)> = None;
        for (j, tj) in toks.iter().enumerate() {
            if ti.is_empty() || tj.len() <= ti.len() || tj[tj.len() - ti.len()..] != ti[..] {
                continue;
            }
            if tags[i] != 0 && tags[j] != 0 && tags[j] != PER {
                continue;
            }
            let key = ((j < i) as i64, -(i.abs_diff(j) as i64));
            if best.is_none_or(|b| key > b.0) {
                best = Some((key, j));
            }
        }
        if let Some((_, j)) = best {
            out.push((i, j, 1.0));
        }
    }
    out
}

impl Engine {
    fn model_links(
        &self,
        model: &Gbdt,
        threshold: f64,
        surf: &[&str],
        tags: &[u8],
        chars: &[(usize, usize)],
    ) -> Vec<(usize, usize, f64)> {
        let views: Vec<View> = (0..surf.len())
            .map(|k| View {
                pos: k,
                surface: surf[k],
                toks: fold(surf[k])
                    .split(' ')
                    .filter(|t| !t.is_empty())
                    .map(str::to_string)
                    .collect(),
                tag: tags[k],
                start: chars[k].0,
                end: chars[k].1,
                top: self.prior(surf[k], 1).first().map_or(-1, |x| x.0),
            })
            .collect();
        let mut out: Vec<(usize, usize, f64)> = Vec::new();
        let mut at: HashMap<usize, usize> = HashMap::new();
        for i in 0..views.len() {
            for j in i + 1..views.len() {
                let (ni, nj) = (views[i].toks.len(), views[j].toks.len());
                if ni == nj {
                    continue;
                }
                let raw = model.predict_row(&features(&views[i], &views[j]));
                let p = logistic(raw);
                if p < threshold {
                    continue;
                }
                let (short, long) = if ni < nj { (i, j) } else { (j, i) };
                match at.get(&short) {
                    Some(&k) if p > out[k].2 => out[k] = (short, long, p),
                    Some(_) => {}
                    None => {
                        at.insert(short, out.len());
                        out.push((short, long, p));
                    }
                }
            }
        }
        out
    }

    /// `Candidates._add_coref`: the short mention of each link borrows the `k` best candidates (by
    /// prior, then in-degree) of the mention it links to, as they were before any borrowing.
    pub(super) fn coref(
        &self,
        cc: &CorefCfg,
        surf: &[&str],
        tags: &[u8],
        chars: &[(usize, usize)],
        per: &mut [Vec<i32>],
        priors: &[(usize, i32, f64)],
    ) -> Coref {
        let links = match (cc.links, &cc.model) {
            (Links::Model, Some(m)) => self.model_links(m, cc.threshold, surf, tags, chars),
            (Links::Tokens, _) => token_links(surf, tags),
            _ => subset_links(surf),
        };
        let pr: HashMap<(usize, i32), f64> = priors.iter().map(|&(i, e, p)| ((i, e), p)).collect();
        let snap: HashMap<usize, Vec<i32>> =
            links.iter().map(|&(_, j, _)| (j, per[j].clone())).collect();
        let mut c = Coref {
            tokens: surf.iter().map(|s| word_tokens(s).len()).collect(),
            ..Coref::default()
        };
        for &(i, j, p) in &links {
            let mut ranked = snap[&j].clone();
            ranked.sort_by(|&x, &y| {
                let (px, py) = (
                    pr.get(&(j, x)).copied().unwrap_or(0.0),
                    pr.get(&(j, y)).copied().unwrap_or(0.0),
                );
                py.partial_cmp(&px)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(self.deg(y).cmp(&self.deg(x)))
            });
            let info: HashMap<i32, usize> =
                ranked.iter().enumerate().map(|(r, &e)| (e, r)).collect();
            for &e in ranked.iter().take(cc.k) {
                if !per[i].contains(&e) {
                    per[i].push(e);
                    c.added.insert((i, e));
                }
            }
            c.info
                .insert(i, (j, snap[&j].iter().copied().collect(), info));
            c.p.insert(i, p);
        }
        c
    }

    /// `Columns._coref_columns` (and `coref_p`) for the stage-2 pairs.
    pub(super) fn coref_cols(
        &self,
        c: &Coref,
        pairs: &[(usize, i32)],
        pr: &HashMap<(usize, i32), f64>,
    ) -> Vec<(&'static str, Vec<f64>)> {
        let m = pairs.len();
        let (mut has, mut cand, mut prior, mut rank, mut added, mut toks, mut p) = (
            vec![0.0; m],
            vec![0.0; m],
            vec![0.0; m],
            vec![999.0; m],
            vec![0.0; m],
            vec![0.0; m],
            vec![0.0; m],
        );
        for (k, &(mi, e)) in pairs.iter().enumerate() {
            let Some((j, cands, info)) = c.info.get(&mi) else {
                continue;
            };
            has[k] = 1.0;
            cand[k] = cands.contains(&e) as u8 as f64;
            prior[k] = pr.get(&(*j, e)).copied().unwrap_or(0.0);
            rank[k] = info.get(&e).map_or(999.0, |&r| r as f64);
            added[k] = c.added.contains(&(mi, e)) as u8 as f64;
            toks[k] = c.tokens[*j] as f64;
            p[k] = c.p[&mi];
        }
        vec![
            ("coref_has", has),
            ("coref_cand", cand),
            ("coref_prior", prior),
            ("coref_rank", rank),
            ("coref_added", added),
            ("coref_tokens", toks),
            ("coref_p", p),
        ]
    }
}
