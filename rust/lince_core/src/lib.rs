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
use std::collections::HashMap;

#[cfg(feature = "stubs")]
pyo3_stub_gen::define_stub_info_gatherer!(stub_info);

fn sl<'a, T: numpy::Element>(a: &'a PyReadonlyArray1<'a, T>) -> PyResult<&'a [T]> {
    a.as_slice()
        .map_err(|e| PyValueError::new_err(format!("array must be contiguous: {e}")))
}

type BfsOut = (Vec<i64>, Vec<i8>, Vec<i32>, Vec<i32>);

/// Same semantics as lince.graph.csr.bfs_subgraph for a base graph without deltas.
#[cfg_attr(feature = "stubs", pyo3_stub_gen::derive::gen_stub_pyfunction)]
#[pyfunction]
#[pyo3(signature = (indptr, indices, seeds, max_depth, max_out_degree=None))]
fn bfs_subgraph<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i32>,
    indices: PyReadonlyArray1<'py, i32>,
    seeds: PyReadonlyArray1<'py, i64>,
    max_depth: usize,
    max_out_degree: Option<usize>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i8>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
)> {
    let (ip, ix, sd) = (sl(&indptr)?, sl(&indices)?, sl(&seeds)?);
    let nb = ip.len() as i64 - 1;
    let out: BfsOut = py.detach(|| {
        let mut nodes: Vec<i64> = Vec::with_capacity(sd.len() * 64);
        let mut level: Vec<i8> = Vec::new();
        let mut local: HashMap<i64, i32> = HashMap::with_capacity(sd.len() * 64);
        for &s in sd {
            if !local.contains_key(&s) {
                local.insert(s, nodes.len() as i32);
                nodes.push(s);
                level.push(0);
            }
        }
        let (mut ls, mut ld) = (Vec::new(), Vec::new());
        let (mut lo, mut hi) = (0usize, nodes.len());
        for depth in 0..max_depth {
            if lo == hi {
                break;
            }
            // frontier = nodes[lo..hi]; canonical order is (src, dst) ascending
            let mut front: Vec<(i64, i32)> = (lo..hi).map(|p| (nodes[p], p as i32)).collect();
            front.sort_unstable();
            for (u, lu) in front {
                if u < 0 || u >= nb {
                    continue;
                }
                let (a, b) = (ip[u as usize] as usize, ip[u as usize + 1] as usize);
                if let Some(m) = max_out_degree {
                    if b - a > m {
                        continue;
                    }
                }
                for &v in &ix[a..b] {
                    // new nodes ordered by first appearance in (src, dst) edge list
                    let v = v as i64;
                    let lv = match local.get(&v) {
                        Some(&l) => l,
                        None => {
                            let l = nodes.len() as i32;
                            local.insert(v, l);
                            nodes.push(v);
                            level.push((depth + 1) as i8);
                            l
                        }
                    };
                    ls.push(lu);
                    ld.push(lv);
                }
            }
            lo = hi;
            hi = nodes.len();
        }
        (nodes, level, ls, ld)
    });
    Ok((
        out.0.into_pyarray(py),
        out.1.into_pyarray(py),
        out.2.into_pyarray(py),
        out.3.into_pyarray(py),
    ))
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

/// Top-k of dot(vectors[id], q) + bonus, descending, stable on ties.
// pyo3-stub-gen's NumPy mapping does not include half::f16. A per-argument override would need
// pyo3-stub-gen-derive outside the `stubs` feature (cfg_attr is not expanded inside the macro),
// so tests/test_rust_stubs.py checks this text against the signature below.
#[cfg_attr(
    feature = "stubs",
    pyo3_stub_gen::derive::gen_stub_pyfunction(python = r#"
        import numpy
        import numpy.typing

        def dense_topk(
            vectors: numpy.typing.NDArray[numpy.float16],
            ids: numpy.typing.NDArray[numpy.int64],
            q: numpy.typing.NDArray[numpy.float32],
            bonus: numpy.typing.NDArray[numpy.float32] | None,
            k: int,
        ) -> tuple[numpy.typing.NDArray[numpy.int64], numpy.typing.NDArray[numpy.float32]]:
            """Top-k of dot(vectors[id], q) + bonus, descending, stable on ties."""
    "#)
)]
#[pyfunction]
#[pyo3(signature = (vectors, ids, q, bonus, k))]
fn dense_topk<'py>(
    py: Python<'py>,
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
            .map(|&i| {
                let row = &vs[i as usize * d..(i as usize + 1) * d];
                let mut acc = [0f32; 8];
                let mut rc = row.chunks_exact(8);
                let mut qc = q.chunks_exact(8);
                for (r, qq) in (&mut rc).zip(&mut qc) {
                    for j in 0..8 {
                        acc[j] += r[j].to_f32() * qq[j];
                    }
                }
                let mut s: f32 = acc.iter().sum();
                for (r, qq) in rc.remainder().iter().zip(qc.remainder()) {
                    s += r.to_f32() * qq;
                }
                s
            })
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
    m.add_function(wrap_pyfunction!(bfs_subgraph, m)?)?;
    m.add_function(wrap_pyfunction!(postings_and, m)?)?;
    m.add_function(wrap_pyfunction!(dense_topk, m)?)?;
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
