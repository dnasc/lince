//! Streaming N-Triples reader with the semantics of `lince.kb.schema.PARSE_NT` (DuckDB
//! `read_csv` + RE2 + `json_extract_string`), so a KB ingested from its output is identical.
//! Inputs PARSE_NT rejects are rejected here too; bare CR line endings are rejected as well.

use flate2::read::MultiGzDecoder;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyRuntimeError, PyStopIteration, PyValueError};
use pyo3::prelude::*;
use std::borrow::Cow;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::Mutex;

// read_csv's max_line_size and column delimiter in PARSE_NT.
const MAX_LINE: usize = 16_000_000;
const DELIM: &[u8] = b"\x01\x02\x03\x04";

/// RE2's `\s`, which is narrower than Unicode whitespace (no NBSP, no vertical tab).
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0c)
}

/// `^<([^>]*)>\s+<([^>]*)>\s+(.*?)\s*\.\s*$`, with the line already known to start with '<'.
fn split(line: &str) -> Option<(&str, &str, &str)> {
    let b = line.as_bytes();
    if b.first() != Some(&b'<') {
        return None;
    }
    let gt = 1 + memchr::memchr(b'>', &b[1..])?;
    let mut i = gt + 1;
    let ws = i;
    while i < b.len() && is_ws(b[i]) {
        i += 1;
    }
    if i == ws || b.get(i) != Some(&b'<') {
        return None;
    }
    let lt = i;
    let gt2 = lt + 1 + memchr::memchr(b'>', &b[lt + 1..])?;
    i = gt2 + 1;
    let ws = i;
    while i < b.len() && is_ws(b[i]) {
        i += 1;
    }
    if i == ws {
        return None;
    }
    let mut end = b.len();
    while end > i && is_ws(b[end - 1]) {
        end -= 1;
    }
    if end == i || b[end - 1] != b'.' {
        return None;
    }
    end -= 1;
    while end > i && is_ws(b[end - 1]) {
        end -= 1;
    }
    Some((&line[1..gt], &line[lt + 1..gt2], &line[i..end]))
}

fn hex4(b: &[u8], i: usize) -> Option<u32> {
    let h = b.get(i..i + 4)?;
    let s = std::str::from_utf8(h).ok()?;
    if !h.iter().all(u8::is_ascii_hexdigit) {
        return None;
    }
    u32::from_str_radix(s, 16).ok()
}

/// One JSON string, strictly (yyjson's errors: bad escape, control byte, lone surrogate,
/// trailing content), decoded.
fn json_string(src: &str) -> Result<Cow<'_, str>, &'static str> {
    let b = src.as_bytes();
    let mut out: Option<String> = None;
    let (mut i, mut run) = (1, 1);
    loop {
        let c = *b.get(i).ok_or("unexpected end of data")?;
        match c {
            b'"' => {
                if i + 1 != b.len() {
                    return Err("unexpected content after document");
                }
                return Ok(match out {
                    None => Cow::Borrowed(&src[1..i]),
                    Some(mut o) => {
                        o.push_str(&src[run..i]);
                        Cow::Owned(o)
                    }
                });
            }
            b'\\' => {
                let o = out.get_or_insert_with(String::new);
                o.push_str(&src[run..i]);
                let e = *b.get(i + 1).ok_or("unexpected end of data")?;
                i += 2;
                match e {
                    b'"' => o.push('"'),
                    b'\\' => o.push('\\'),
                    b'/' => o.push('/'),
                    b'b' => o.push('\x08'),
                    b'f' => o.push('\x0c'),
                    b'n' => o.push('\n'),
                    b'r' => o.push('\r'),
                    b't' => o.push('\t'),
                    b'u' => {
                        let hi = hex4(b, i).ok_or("invalid escaped sequence")?;
                        i += 4;
                        let cp = match hi {
                            0xD800..=0xDBFF => {
                                if b.get(i..i + 2) != Some(b"\\u") {
                                    return Err("no low surrogate in string");
                                }
                                let lo = hex4(b, i + 2).ok_or("invalid escaped sequence")?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err("invalid low surrogate in string");
                                }
                                i += 6;
                                0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                            }
                            0xDC00..=0xDFFF => return Err("invalid high surrogate in string"),
                            cp => cp,
                        };
                        o.push(char::from_u32(cp).ok_or("invalid escaped sequence")?);
                    }
                    _ => return Err("invalid escaped character in string"),
                }
                run = i;
            }
            c if c < 0x20 => return Err("unexpected control character in string"),
            _ => i += 1,
        }
    }
}

struct Row<'a> {
    s: &'a str,
    p: &'a str,
    o: Cow<'a, str>,
    is_lit: bool,
    lang: Option<&'a str>,
}

fn parse_line(line: &str) -> Result<Option<Row<'_>>, String> {
    let Some((s, p, o)) = split(line) else {
        return Ok(None);
    };
    if s.is_empty() {
        return Ok(None);
    }
    let lang = o.rfind('"').and_then(|q| {
        let tag = o.get(q + 1..)?.strip_prefix('@')?;
        let ok = !tag.is_empty() && tag.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-');
        ok.then_some(tag)
    });
    if o.starts_with('<') {
        // substr(o, 2, length(o) - 2) counts code points; a lone '<' comes back unchanged.
        let v = match o.char_indices().last() {
            Some((0, _)) => o,
            Some((k, _)) => &o[1..k],
            None => o,
        };
        return Ok(Some(Row {
            s,
            p,
            o: Cow::Borrowed(v),
            is_lit: false,
            lang,
        }));
    }
    // regexp_extract(o, '^(".*")', 1): first to last quote, else '' (which json rejects).
    let q = match o.rfind('"') {
        Some(q) if q > 0 && o.starts_with('"') => q,
        _ => return Err("malformed literal: input length is 0".into()),
    };
    let v = json_string(&o[..=q]).map_err(|e| format!("malformed literal: {e}"))?;
    Ok(Some(Row {
        s,
        p,
        o: v,
        is_lit: true,
        lang,
    }))
}

#[derive(Default)]
struct Col {
    offsets: Vec<i64>,
    data: Vec<u8>,
}

impl Col {
    fn new(cap: usize) -> Col {
        let mut offsets = Vec::with_capacity(cap + 1);
        offsets.push(0);
        Col {
            offsets,
            data: Vec::new(),
        }
    }
    fn push(&mut self, v: &str) {
        self.data.extend_from_slice(v.as_bytes());
        self.offsets.push(self.data.len() as i64);
    }
}

struct Chunk {
    s: Col,
    p: Col,
    o: Col,
    is_lit: Vec<u8>,
    lang: Col,
    lang_valid: Vec<u8>,
}

impl Chunk {
    fn new(cap: usize) -> Chunk {
        Chunk {
            s: Col::new(cap),
            p: Col::new(cap),
            o: Col::new(cap),
            is_lit: Vec::with_capacity(cap),
            lang: Col::new(cap),
            lang_valid: Vec::with_capacity(cap),
        }
    }
    fn push(&mut self, r: &Row, with_lang: bool) {
        self.s.push(r.s);
        self.p.push(r.p);
        self.o.push(&r.o);
        self.is_lit.push(r.is_lit as u8);
        if with_lang {
            self.lang.push(r.lang.unwrap_or(""));
            self.lang_valid.push(r.lang.is_some() as u8);
        }
    }
}

fn open(path: &str) -> Result<Box<dyn Read>, String> {
    let lower = path.to_ascii_lowercase();
    for ext in [".bz2", ".zst", ".xz", ".zip"] {
        if lower.ends_with(ext) {
            return Err(format!(
                "{path}: only plain and .gz N-Triples are supported"
            ));
        }
    }
    let f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(if lower.ends_with(".gz") {
        Box::new(MultiGzDecoder::new(f))
    } else {
        Box::new(f)
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Term {
    Lf,
    CrLf,
    Cr,
    Eof,
}

/// Appends one line to `buf` without its terminator; a line ends at LF, CRLF or a lone CR.
fn read_line(rd: &mut impl BufRead, buf: &mut Vec<u8>) -> std::io::Result<Term> {
    loop {
        let avail = rd.fill_buf()?;
        if avail.is_empty() {
            return Ok(Term::Eof);
        }
        match memchr::memchr2(b'\n', b'\r', avail) {
            None => {
                let n = avail.len();
                buf.extend_from_slice(avail);
                rd.consume(n);
            }
            Some(i) => {
                let c = avail[i];
                buf.extend_from_slice(&avail[..i]);
                rd.consume(i + 1);
                if c == b'\n' {
                    return Ok(Term::Lf);
                }
                let next = rd.fill_buf()?;
                if next.first() == Some(&b'\n') {
                    rd.consume(1);
                    return Ok(Term::CrLf);
                }
                return Ok(Term::Cr);
            }
        }
    }
}

enum Msg {
    Chunk(Box<Chunk>),
    Invalid(String),
    Panicked(String),
    Done,
}

fn produce(
    paths: Vec<String>,
    chunk_rows: usize,
    with_lang: bool,
    panic_after: Option<usize>,
    tx: SyncSender<Msg>,
) {
    let mut sent = 0usize;
    let run = || -> Result<(), String> {
        let mut chunk = Chunk::new(chunk_rows);
        let mut buf: Vec<u8> = Vec::with_capacity(1 << 16);
        for path in &paths {
            let mut rd = BufReader::with_capacity(1 << 20, open(path)?);
            // DuckDB fixes the terminator (LF, CRLF or CR) per file from the first one it sees and
            // refuses a file that mixes them.
            let mut mode: Option<Term> = None;
            let mut lineno = 0u64;
            loop {
                buf.clear();
                let term = read_line(&mut rd, &mut buf).map_err(|e| format!("{path}: {e}"))?;
                if term == Term::Eof && buf.is_empty() {
                    break;
                }
                lineno += 1;
                let err = |m: &str| format!("{path}:{lineno}: {m}");
                if term != Term::Eof && *mode.get_or_insert(term) != term {
                    return Err(err("mixed line terminators"));
                }
                let mut line: &[u8] = &buf;
                if lineno == 1 {
                    line = line.strip_prefix(b"\xef\xbb\xbf").unwrap_or(line);
                }
                if line.len() > MAX_LINE {
                    return Err(err("line longer than 16,000,000 bytes"));
                }
                if memchr::memmem::find(line, DELIM).is_some() {
                    return Err(err("line contains the \\x01\\x02\\x03\\x04 delimiter"));
                }
                let text = std::str::from_utf8(line).map_err(|_| err("invalid UTF-8"))?;
                if let Some(row) = parse_line(text).map_err(|e| err(&e))? {
                    chunk.push(&row, with_lang);
                    if chunk.is_lit.len() >= chunk_rows {
                        let full = std::mem::replace(&mut chunk, Chunk::new(chunk_rows));
                        if panic_after == Some(sent) {
                            panic!("injected after {sent} chunks");
                        }
                        sent += 1;
                        if tx.send(Msg::Chunk(Box::new(full))).is_err() {
                            return Ok(());
                        }
                    }
                }
            }
        }
        if !chunk.is_lit.is_empty() && tx.send(Msg::Chunk(Box::new(chunk))).is_err() {
            return Ok(());
        }
        Ok(())
    };
    // A panic must not look like the end of the input: the KB would be built from a prefix.
    let msg = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(Ok(())) => Msg::Done,
        Ok(Err(e)) => Msg::Invalid(e),
        Err(p) => Msg::Panicked(
            p.downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_default(),
        ),
    };
    let _ = tx.send(msg);
}

type ColOut<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<u8>>);

/// Iterator over chunks of (s, p, o, is_lit[, lang]) parsed from N-Triples files (plain or .gz).
/// Each string column is (int64 offsets, utf-8 bytes); parsing runs on a background thread.
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyclass)]
#[pyclass]
pub struct NtReader {
    rx: Mutex<Receiver<Msg>>,
    with_lang: bool,
    done: AtomicBool,
}

#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pymethods)]
#[pymethods]
impl NtReader {
    /// ``_panic_after_chunks`` is a test hook: the reader thread panics after that many chunks.
    #[new]
    #[pyo3(signature = (paths, chunk_rows=100_000, with_lang=false, _panic_after_chunks=None))]
    fn new(
        paths: Vec<String>,
        chunk_rows: usize,
        with_lang: bool,
        _panic_after_chunks: Option<usize>,
    ) -> PyResult<NtReader> {
        if chunk_rows == 0 {
            return Err(PyValueError::new_err("chunk_rows must be positive"));
        }
        // At most three chunks live: one being parsed, one queued, one being written.
        let (tx, rx) = sync_channel(1);
        std::thread::spawn(move || produce(paths, chunk_rows, with_lang, _panic_after_chunks, tx));
        Ok(NtReader {
            rx: Mutex::new(rx),
            with_lang,
            done: AtomicBool::new(false),
        })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// (s, p, o, is_lit, lang, lang_valid), flags as 0/1 bytes; lang and lang_valid are empty
    /// without with_lang.
    fn __next__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        ColOut<'py>,
        ColOut<'py>,
        ColOut<'py>,
        Bound<'py, PyArray1<u8>>,
        ColOut<'py>,
        Bound<'py, PyArray1<u8>>,
    )> {
        if self.done.load(Ordering::Relaxed) {
            return Err(PyStopIteration::new_err(()));
        }
        let got = py.detach(|| self.rx.lock().map(|rx| rx.recv().ok()).map_err(|_| ()));
        let chunk = match got {
            Err(_) => return Err(PyRuntimeError::new_err("NtReader poisoned")),
            Ok(Some(Msg::Chunk(c))) => c,
            Ok(Some(Msg::Done)) => {
                self.done.store(true, Ordering::Relaxed);
                return Err(PyStopIteration::new_err(()));
            }
            Ok(Some(Msg::Invalid(e))) => return Err(PyValueError::new_err(e)),
            Ok(Some(Msg::Panicked(e))) => {
                return Err(PyRuntimeError::new_err(format!(
                    "NtReader thread panicked: {e}"
                )))
            }
            Ok(None) => {
                return Err(PyRuntimeError::new_err(
                    "NtReader thread ended without finishing the input",
                ))
            }
        };
        let col = |c: Col| (c.offsets.into_pyarray(py), c.data.into_pyarray(py));
        let lang = if self.with_lang {
            chunk.lang
        } else {
            Col::new(0)
        };
        Ok((
            col(chunk.s),
            col(chunk.p),
            col(chunk.o),
            chunk.is_lit.into_pyarray(py),
            col(lang),
            chunk.lang_valid.into_pyarray(py),
        ))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NtReader>()
}
