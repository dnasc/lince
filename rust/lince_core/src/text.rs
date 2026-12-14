//! Rust ports of lince.core.text and of the DuckDB normalisations/hash used to build the index.
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use pyo3::types::PyList;
use std::sync::OnceLock;
use unicode_general_category::{get_general_category as gc, GeneralCategory as G};
use unicode_normalization::char::canonical_combining_class;
use unicode_normalization::UnicodeNormalization;

const AFFIXES_RAW: &str = include_str!("../../../src/lince/core/corporationAffixes.txt");

// ---- Python str semantics -------------------------------------------------------------

fn is_py_space(c: char) -> bool {
    matches!(c, '\t'..='\r' | '\x1c'..='\x1f' | ' ' | '\u{85}' | '\u{a0}' | '\u{1680}'
        | '\u{2000}'..='\u{200a}' | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}')
}
fn py_strip(s: &str) -> &str {
    s.trim_matches(is_py_space)
}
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
/// Python `[^\W\d_]`: alphanumeric, not a decimal digit, not '_' (so letters plus Nl/No).
fn is_py_letter_run_char(c: char) -> bool {
    is_letter(c) || matches!(gc(c), G::LetterNumber | G::OtherNumber)
}

pub fn py_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut Vec<String>| {
        if !cur.is_empty() {
            let lower = cur.to_lowercase();
            let folded: String = lower
                .nfkd()
                .filter(|&c| canonical_combining_class(c) == 0)
                .collect();
            if !folded.is_empty() {
                out.push(folded);
            }
            cur.clear();
        }
    };
    for c in text.chars() {
        if is_py_letter_run_char(c) {
            cur.push(c);
        } else {
            flush(&mut cur, &mut out);
        }
    }
    flush(&mut cur, &mut out);
    out
}

pub fn py_label_key(text: &str) -> String {
    let folded: String = text
        .nfkd()
        .filter(|&c| canonical_combining_class(c) == 0)
        .collect();
    folded
        .to_lowercase()
        .chars()
        .filter(|&c| is_letter(c) || is_number(c))
        .collect()
}

pub fn preprocess_impl(label: &str) -> String {
    let mut l: String = py_strip(label)
        .chars()
        .filter(|c| !matches!(c, '#' | ',' | '.'))
        .collect();
    l = l.replace(['_', '-'], " ");
    let n = l.chars().count();
    if n > 4 && l == l.to_uppercase() {
        l = cap_first_lower_rest(&l);
    }
    if l.chars().count() > 4 && l == l.to_lowercase() {
        let mut it = l.chars();
        let f = it.next().unwrap();
        l = f.to_uppercase().chain(it).collect();
    }
    if !l.contains(' ') {
        let mut o = String::with_capacity(l.len() + 4);
        let mut prev_lower = false;
        for c in l.chars() {
            if prev_lower && c.is_ascii_uppercase() {
                o.push(' ');
            }
            prev_lower = c.is_ascii_lowercase();
            o.push(c);
        }
        l = py_strip(&o).to_string();
    }
    l
}

fn cap_first_lower_rest(l: &str) -> String {
    let mut it = l.chars();
    let f = it.next().unwrap();
    let rest: String = it.collect();
    let mut s: String = f.to_uppercase().collect();
    s.push_str(&rest.to_lowercase());
    s
}

pub fn ngram_impl(source: &str, target: &str, n: usize) -> f64 {
    let s: Vec<char> = source.chars().collect();
    let t: Vec<char> = target.chars().collect();
    let (sl, tl) = (s.len(), t.len());
    if sl == 0 || tl == 0 {
        return if sl == tl { 1.0 } else { 0.0 };
    }
    if sl < n || tl < n {
        let cost = (0..sl.min(tl)).filter(|&i| s[i] == t[i]).count();
        return cost as f64 / sl.max(tl) as f64;
    }
    let mut sa = vec!['\0'; n - 1];
    sa.extend_from_slice(&s);
    let mut p: Vec<f64> = (0..=sl).map(|i| i as f64).collect();
    let mut d = vec![0.0f64; sl + 1];
    let mut tj = vec!['\0'; n];
    for j in 1..=tl {
        if j < n {
            for k in 0..n - j {
                tj[k] = '\0';
            }
            tj[n - j..].copy_from_slice(&t[..j]);
        } else {
            tj.copy_from_slice(&t[j - n..j]);
        }
        d[0] = j as f64;
        for i in 1..=sl {
            let mut cost = 0i64;
            let mut tn = n as i64;
            for ni in 0..n {
                let a = sa[i - 1 + ni];
                if a != tj[ni] {
                    cost += 1;
                } else if a == '\0' {
                    tn -= 1;
                }
            }
            let ec = cost as f64 / tn as f64;
            d[i] = (d[i - 1] + 1.0).min(p[i] + 1.0).min(p[i - 1] + ec);
        }
        std::mem::swap(&mut p, &mut d);
    }
    1.0 - p[sl] / tl.max(sl) as f64
}

fn affixes() -> &'static Vec<&'static str> {
    static A: OnceLock<Vec<&'static str>> = OnceLock::new();
    A.get_or_init(|| AFFIXES_RAW.split('\n').filter(|l| !l.is_empty()).collect())
}

pub fn clean_affix_impl(label: &str) -> String {
    let mut l = label;
    for a in affixes() {
        if l.ends_with(a) {
            l = &l[..l.rfind(a).unwrap()];
        }
    }
    py_strip(l).to_string()
}

// ---- DuckDB ---------------------------------------------------------------------------

/// utf8proc simple lower-casing, as DuckDB `lower()` does per code point.
fn duck_lower(s: &str) -> String {
    s.chars()
        .map(|c| c.to_lowercase().next().unwrap_or(c))
        .collect()
}

/// utf8proc_remove_accents: decompose (canonical), drop Mn/Mc/Me, recompose. ASCII is returned as is.
fn duck_strip_accents(s: &str) -> String {
    if s.is_ascii() {
        return s.to_string();
    }
    s.nfd()
        .filter(|&c| !matches!(gc(c), G::NonspacingMark | G::SpacingMark | G::EnclosingMark))
        .nfc()
        .collect()
}

/// `regexp_replace(lower(strip_accents(s)), '[^\p{L}\p{N}]+', '', 'g')`
pub fn duck_key_impl(s: &str) -> String {
    duck_lower(&duck_strip_accents(s))
        .chars()
        .filter(|&c| is_letter(c) || is_number(c))
        .collect()
}

/// `regexp_split_to_array(strip_accents(lower(s)), '[^\p{L}]+')` without the empty strings.
pub fn duck_tokens_impl(s: &str) -> Vec<String> {
    let t = duck_strip_accents(&duck_lower(s));
    t.split(|c: char| !is_letter(c))
        .filter(|x| !x.is_empty())
        .map(str::to_string)
        .collect()
}

#[inline]
fn murmur64(mut x: u64) -> u64 {
    x ^= x >> 32;
    x = x.wrapping_mul(0xd6e8feb86659fd93);
    x ^= x >> 32;
    x = x.wrapping_mul(0xd6e8feb86659fd93);
    x ^= x >> 32;
    x
}

/// DuckDB `hash(VARCHAR)` (HashBytes in src/common/types/hash.cpp).
pub fn duck_hash_bytes(b: &[u8]) -> u64 {
    let mut h: u64 = 0xe17a1465u64 ^ (b.len() as u64).wrapping_mul(0xc6a4a7935bd1e995);
    let mut chunks = b.chunks_exact(8);
    for c in &mut chunks {
        h ^= u64::from_le_bytes(c.try_into().unwrap());
        h = h.wrapping_mul(0xd6e8feb86659fd93);
    }
    let r = chunks.remainder();
    if !r.is_empty() {
        let mut buf = [0u8; 8];
        buf[..r.len()].copy_from_slice(r);
        h ^= u64::from_le_bytes(buf);
        h = h.wrapping_mul(0xd6e8feb86659fd93);
    }
    murmur64(h)
}

// ---- Python API -----------------------------------------------------------------------

#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
fn tokens(text: &str) -> Vec<String> {
    py_tokens(text)
}
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
fn label_key(text: &str) -> String {
    py_label_key(text)
}
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
fn preprocess(label: &str) -> String {
    preprocess_impl(label)
}
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (source, target, n=3))]
fn ngram_similarity(source: &str, target: &str, n: usize) -> f64 {
    ngram_impl(source, target, n)
}
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
fn clean_corporation_affix(label: &str) -> String {
    clean_affix_impl(label)
}
/// Mutates `seen` in place like the Python version.
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
fn heuristic_expansion(seen: &Bound<'_, PyList>, label: &str) -> PyResult<String> {
    let seen_v: Vec<String> = seen.extract()?;
    let mut best: Option<&String> = None;
    for k in &seen_v {
        if k.contains(label)
            && k != label
            && best.is_none_or(|b| k.chars().count() < b.chars().count())
        {
            best = Some(k);
        }
    }
    match best {
        Some(b) => Ok(b.clone()),
        None => {
            if !seen_v.iter().any(|k| k == label) {
                seen.append(label)?;
            }
            Ok(label.to_string())
        }
    }
}
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
fn duck_key(s: &str) -> String {
    duck_key_impl(s)
}
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
fn duck_tokens(s: &str) -> Vec<String> {
    duck_tokens_impl(s)
}
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
fn duck_hash(s: &str) -> u64 {
    duck_hash_bytes(s.as_bytes())
}
/// Batch: uint64 array of DuckDB hashes.
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
fn duck_hash_many<'py>(py: Python<'py>, xs: Vec<String>) -> Bound<'py, PyArray1<u64>> {
    xs.iter()
        .map(|s| duck_hash_bytes(s.as_bytes()))
        .collect::<Vec<_>>()
        .into_pyarray(py)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tokens, m)?)?;
    m.add_function(wrap_pyfunction!(label_key, m)?)?;
    m.add_function(wrap_pyfunction!(preprocess, m)?)?;
    m.add_function(wrap_pyfunction!(ngram_similarity, m)?)?;
    m.add_function(wrap_pyfunction!(clean_corporation_affix, m)?)?;
    m.add_function(wrap_pyfunction!(heuristic_expansion, m)?)?;
    m.add_function(wrap_pyfunction!(duck_key, m)?)?;
    m.add_function(wrap_pyfunction!(duck_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(duck_hash, m)?)?;
    m.add_function(wrap_pyfunction!(duck_hash_many, m)?)?;
    Ok(())
}
