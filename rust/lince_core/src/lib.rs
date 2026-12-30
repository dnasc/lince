#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod coh;
mod context_cols;
mod digits;
mod engine;
mod extras;
mod gbdt;
mod graph_extra;
mod groups;
mod matmul;
mod mention;
mod npsum;
mod ntparse;
mod perf;
mod stage1;
mod text;
use half::f16;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[cfg(feature = "stubs")]
pyo3_stub_gen::define_stub_info_gatherer!(stub_info);

fn sl<'a, T: numpy::Element>(a: &'a PyReadonlyArray1<'a, T>) -> PyResult<&'a [T]> {
    a.as_slice()
        .map_err(|e| PyValueError::new_err(format!("array must be contiguous: {e}")))
}

/// Core of MemIndex.entities_with_tokens: AND of posting lists (rarest first), kind filter, unique entities.
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
fn postings_and<'py>(
    py: Python<'py>,
    tok_ptr: PyReadonlyArray1<'py, i64>,
    tok_lid: PyReadonlyArray1<'py, i32>,
    token_slots: Vec<i64>,
    l_kind: PyReadonlyArray1<'py, i8>,
    kind: i64,
    l_entity: PyReadonlyArray1<'py, i32>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let (ptr, lid, lk, le) = (sl(&tok_ptr)?, sl(&tok_lid)?, sl(&l_kind)?, sl(&l_entity)?);
    let res: Vec<i64> = py.detach(|| {
        if token_slots.is_empty() || token_slots.iter().any(|&s| s < 0) {
            return Vec::new();
        }
        let mut lists: Vec<&[i32]> = token_slots
            .iter()
            .map(|&s| &lid[ptr[s as usize] as usize..ptr[s as usize + 1] as usize])
            .collect();
        lists.sort_by_key(|l| l.len());
        let mut ents: Vec<i64> = Vec::new();
        'outer: for &x in lists[0] {
            for other in &lists[1..] {
                if other.binary_search(&x).is_err() {
                    continue 'outer;
                }
            }
            if kind >= 0 && lk[x as usize] as i64 != kind {
                continue;
            }
            ents.push(le[x as usize] as i64);
        }
        ents.sort_unstable();
        ents.dedup();
        ents
    });
    Ok(res.into_pyarray(py))
}

/// f16 row . f32 query in 8 lanes along the row, then the lanes in turn (`lince.index.dense.lane_dot`).
#[inline]
pub(crate) fn dot8_f16(row: &[f16], q: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let mut rc = row.chunks_exact(8);
    let mut qc = q.chunks_exact(8);
    for (r, qq) in (&mut rc).zip(&mut qc) {
        for j in 0..8 {
            acc[j] += engine::h2f(r[j]) * qq[j];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (r, qq) in rc.remainder().iter().zip(qc.remainder()) {
        s += engine::h2f(*r) * qq;
    }
    s
}

/// `dot8_f16` of R rows at once: each row keeps its order, the R chains overlap (#303).
fn dot8_f16_rows<const R: usize>(rows: [&[f16]; R], qs: [&[f32]; R], buf: &mut [f32]) -> [f32; R] {
    use half::slice::HalfFloatSliceExt;
    let d = rows[0].len();
    let main = d - d % 8;
    for r in 0..R {
        rows[r].convert_to_f32_slice(&mut buf[r * d..(r + 1) * d]);
    }
    let mut acc = [[0f32; 8]; R];
    for k in (0..main).step_by(8) {
        for r in 0..R {
            let (x, y) = (&buf[r * d + k..r * d + k + 8], &qs[r][k..k + 8]);
            for j in 0..8 {
                acc[r][j] += x[j] * y[j];
            }
        }
    }
    let mut out = [0f32; R];
    for r in 0..R {
        let mut s: f32 = acc[r].iter().sum();
        for k in main..d {
            s += buf[r * d + k] * qs[r][k];
        }
        out[r] = s;
    }
    out
}

/// dot(vectors[ids[i]], q[i]) in the order of `dense_topk`; `q` has one row, or one per id.
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[cfg_attr(not(feature = "stubs"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pyfunction]
fn dense_dot<'py>(
    py: Python<'py>,
    #[gen_stub(override_type(
        type_repr = "numpy.typing.NDArray[numpy.float16]",
        imports = ("numpy", "numpy.typing")
    ))]
    vectors: PyReadonlyArray2<'py, f16>,
    ids: PyReadonlyArray1<'py, i64>,
    q: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let vs = vectors
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("vectors must be C-contiguous: {e}")))?;
    let qs = q
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("q must be C-contiguous: {e}")))?;
    let (n, d) = (vectors.shape()[0], vectors.shape()[1]);
    let ids = sl(&ids)?;
    let nq = q.shape()[0];
    if q.shape()[1] != d || (nq != 1 && nq != ids.len()) {
        return Err(PyValueError::new_err("shape mismatch"));
    }
    if ids.iter().any(|&i| i < 0 || i as usize >= n) {
        return Err(PyValueError::new_err("id out of range"));
    }
    let row = |k: usize| &vs[ids[k] as usize * d..(ids[k] as usize + 1) * d];
    let qrow = |k: usize| {
        if nq == 1 {
            &qs[..d]
        } else {
            &qs[k * d..(k + 1) * d]
        }
    };
    let out: Vec<f32> = py.detach(|| {
        let mut out = vec![0f32; ids.len()];
        let mut buf = vec![0f32; 4 * d];
        let main = ids.len() - ids.len() % 4;
        for k in (0..main).step_by(4) {
            let got = dot8_f16_rows::<4>(
                std::array::from_fn(|r| row(k + r)),
                std::array::from_fn(|r| qrow(k + r)),
                &mut buf,
            );
            out[k..k + 4].copy_from_slice(&got);
        }
        for k in main..ids.len() {
            out[k] = dot8_f16(row(k), qrow(k));
        }
        out
    });
    Ok(out.into_pyarray(py))
}

/// Top-k of dot(vectors[id], q) + bonus, descending, stable on ties.
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[cfg_attr(not(feature = "stubs"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pyfunction]
#[pyo3(signature = (vectors, ids, q, bonus, k))]
fn dense_topk<'py>(
    py: Python<'py>,
    // pyo3-stub-gen's NumPy mapping has no half::f16; tests/test_rust_stubs.py checks this text.
    #[gen_stub(override_type(
        type_repr = "numpy.typing.NDArray[numpy.float16]",
        imports = ("numpy", "numpy.typing")
    ))]
    vectors: PyReadonlyArray2<'py, f16>,
    ids: PyReadonlyArray1<'py, i64>,
    q: PyReadonlyArray1<'py, f32>,
    bonus: Option<PyReadonlyArray1<'py, f32>>,
    k: usize,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f32>>)> {
    let vs = vectors
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("vectors must be C-contiguous: {e}")))?;
    let d = vectors.shape()[1];
    let n = vectors.shape()[0];
    let (ids, q) = (sl(&ids)?, sl(&q)?);
    let bonus = match &bonus {
        Some(b) => Some(sl(b)?),
        None => None,
    };
    if q.len() != d || bonus.is_some_and(|b| b.len() != ids.len()) {
        return Err(PyValueError::new_err("shape mismatch"));
    }
    if ids.iter().any(|&i| i < 0 || i as usize >= n) {
        return Err(PyValueError::new_err("id out of range"));
    }
    let (oi, os) = py.detach(|| {
        let mut sc: Vec<f32> = ids
            .iter()
            .map(|&i| dot8_f16(&vs[i as usize * d..(i as usize + 1) * d], q))
            .collect();
        if let Some(b) = bonus {
            for (s, b) in sc.iter_mut().zip(b) {
                *s += b;
            }
        }
        let mut ord: Vec<u32> = (0..ids.len() as u32).collect();
        let cmp = |a: &u32, b: &u32| sc[*b as usize].total_cmp(&sc[*a as usize]).then(a.cmp(b));
        let k = k.min(ord.len());
        if k < ord.len() && k > 0 {
            ord.select_nth_unstable_by(k - 1, cmp);
            ord.truncate(k);
        }
        ord.truncate(k);
        ord.sort_unstable_by(cmp);
        let oi: Vec<i64> = ord.iter().map(|&o| ids[o as usize]).collect();
        let os: Vec<f32> = ord.iter().map(|&o| sc[o as usize]).collect();
        (oi, os)
    });
    Ok((oi.into_pyarray(py), os.into_pyarray(py)))
}

#[pymodule]
fn lince_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(postings_and, m)?)?;
    m.add_function(wrap_pyfunction!(dense_topk, m)?)?;
    m.add_function(wrap_pyfunction!(dense_dot, m)?)?;
    m.add_function(wrap_pyfunction!(perf::profile_enable, m)?)?;
    m.add_function(wrap_pyfunction!(perf::profile_take, m)?)?;
    m.add_function(wrap_pyfunction!(perf::set_opts, m)?)?;
    m.add_function(wrap_pyfunction!(perf::counters, m)?)?;
    m.add_function(wrap_pyfunction!(engine::h2f_selftest, m)?)?;
    engine::register(m)?;
    text::register(m)?;
    gbdt::register(m)?;
    ntparse::register(m)?;
    Ok(())
}
