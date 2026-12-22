//! The DuckDB normalisations and hash used to build the index, and the label normalisation and
//! string similarity of `lince.core.text`. The latter are being reimplemented from a behaviour
//! specification (#271): the functions that panic with `unimplemented!` are the ones to write.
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

pub fn preprocess_impl(_label: &str) -> String {
    unimplemented!("#271: reimplement from the specification")
}

pub fn ngram_impl(_source: &str, _target: &str, _n: usize) -> f64 {
    unimplemented!("#271: reimplement from the specification")
}

pub fn clean_affix_impl(_label: &str) -> String {
    unimplemented!("#271: reimplement from the specification")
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
    let _ = (seen, label);
    unimplemented!("#271: reimplement from the specification")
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
