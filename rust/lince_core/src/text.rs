//! The DuckDB normalisations and hash used to build the index, and the label normalisation and
//! string similarity of `lince.core.text`, which stays the reference: same values, to the bit.
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use pyo3::types::PyList;
use unicode_general_category::{get_general_category as gc, GeneralCategory as G};
use unicode_normalization::UnicodeNormalization;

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

/// Python's `str.isspace`: Unicode White_Space plus the separators U+001C..U+001F.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn py_strip(s: &str) -> &str {
    s.trim_matches(py_space)
}

/// Python's `s[0].upper() + rest`, with `rest` already cased by the caller.
fn upper_first(s: &str, rest: impl FnOnce(&str) -> String) -> String {
    let mut it = s.chars();
    let first: String = it
        .next()
        .map(|c| c.to_uppercase().collect())
        .unwrap_or_default();
    first + &rest(it.as_str())
}

pub fn preprocess_impl(label: &str) -> String {
    let mut s: String = py_strip(label)
        .chars()
        .filter(|c| !matches!(c, '#' | ',' | '.'))
        .map(|c| if c == '_' || c == '-' { ' ' } else { c })
        .collect();
    if s.chars().count() > 4 && s == s.to_uppercase() {
        s = upper_first(&s, str::to_lowercase);
    }
    if s.chars().count() > 4 && s == s.to_lowercase() {
        s = upper_first(&s, str::to_string);
    }
    if !s.contains(' ') {
        let mut out = String::with_capacity(s.len() + 4);
        let mut prev = '\0';
        for c in s.chars() {
            if prev.is_ascii_lowercase() && c.is_ascii_uppercase() {
                out.push(' ');
            }
            out.push(c);
            prev = c;
        }
        s = py_strip(&out).to_string();
    }
    s
}

/// U+0000 is the pad: an input holding it compares as padding, like the Python version.
const PAD: char = '\0';

/// 1 - NGRAM-DIST / max length (Kondrak 2005, "N-Gram Similarity and Distance", SPIRE), with
/// n - 1 leading pads and positional n-gram costs. A position where both n-grams hold a pad is
/// left out of the cost's denominator. Same float operations as `ngram_similarity` in Python.
pub fn ngram_impl(source: &str, target: &str, n: usize) -> f64 {
    let a: Vec<char> = source.chars().collect();
    let b: Vec<char> = target.chars().collect();
    let (k, m) = (a.len(), b.len());
    if k == 0 || m == 0 {
        return if k == m { 1.0 } else { 0.0 };
    }
    if k < n || m < n {
        let same = a.iter().zip(&b).filter(|(x, y)| x == y).count();
        return same as f64 / k.max(m) as f64;
    }
    let pad = |v: &[char]| {
        let mut p = vec![PAD; n - 1];
        p.extend_from_slice(v);
        p
    };
    let (ap, bp) = (pad(&a), pad(&b));
    let mut prev: Vec<f64> = (0..=m).map(|j| j as f64).collect();
    let mut cur = vec![0f64; m + 1];
    for i in 1..=k {
        let ga = &ap[i - 1..i - 1 + n];
        cur[0] = i as f64;
        for j in 1..=m {
            let gb = &bp[j - 1..j - 1 + n];
            let (mut diff, mut both) = (0usize, 0usize);
            for (x, y) in ga.iter().zip(gb) {
                if x != y {
                    diff += 1;
                } else if *x == PAD {
                    both += 1;
                }
            }
            let cost = if diff == 0 {
                0.0
            } else {
                diff as f64 / (n - both) as f64
            };
            cur[j] = (cur[j - 1] + 1.0)
                .min(prev[j] + 1.0)
                .min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    1.0 - prev[m] / k.max(m) as f64
}

/// Checked in this order, each once, as `CORPORATION_AFFIXES` in Python.
const CORPORATION_AFFIXES: [&str; 8] = [
    " corp", " Corp", " ltd", " Ltd", " inc", " Inc", " co", " Co",
];

pub fn clean_affix_impl(label: &str) -> String {
    let mut s = label;
    for affix in CORPORATION_AFFIXES {
        if let Some(cut) = s.strip_suffix(affix) {
            s = cut;
        }
    }
    py_strip(s).to_string()
}

/// `heuristic_expansion` of Python: the shortest remembered label strictly containing `label`
/// (first remembered on ties), else `label`, remembered unless already there.
pub fn expand_impl(seen: &mut Vec<String>, label: &str) -> String {
    let mut best: Option<(usize, &String)> = None;
    for r in seen.iter() {
        if r != label && r.contains(label) {
            let len = r.chars().count();
            if best.is_none_or(|(l, _)| len < l) {
                best = Some((len, r));
            }
        }
    }
    if let Some((_, r)) = best {
        return r.clone();
    }
    if !seen.iter().any(|r| r == label) {
        seen.push(label.to_string());
    }
    label.to_string()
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
/// Appends to `seen` like the Python version.
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
fn heuristic_expansion(seen: &Bound<'_, PyList>, label: &str) -> PyResult<String> {
    let mut v: Vec<String> = seen.extract()?;
    let before = v.len();
    let out = expand_impl(&mut v, label);
    for r in &v[before..] {
        seen.append(r)?;
    }
    Ok(out)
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
