//! Row-major float32 GEMM for the mention MLPs. On macOS it calls Accelerate's `cblas_sgemm`, the
//! BLAS NumPy uses there, so the Rust typer and tower multiply as the Python reference does; on AIDA
//! testb (5614 mentions, 1 thread) the typer's two layers take 0.04 s with it, 0.43 s with
//! `matrixmultiply` and 0.86 s with the former four-row loop. Elsewhere, or with
//! `set_opts(accelerate=False)`, `matrixmultiply` (already in the tree through `ndarray`).

#[cfg(target_os = "macos")]
mod accelerate {
    const ROW_MAJOR: i32 = 101;
    const NO_TRANS: i32 = 111;

    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }

    /// `false` when a dimension does not fit the 32-bit BLAS interface (the caller falls back).
    pub fn sgemm(x: &[f32], w: &[f32], y: &mut [f32], n: usize, k: usize, m: usize) -> bool {
        let (Ok(n32), Ok(k32), Ok(m32)) = (i32::try_from(n), i32::try_from(k), i32::try_from(m))
        else {
            return false;
        };
        // SAFETY: the caller checked x = n*k, w = k*m, y = n*m; beta = 0 never reads y.
        unsafe {
            cblas_sgemm(
                ROW_MAJOR,
                NO_TRANS,
                NO_TRANS,
                n32,
                m32,
                k32,
                1.0,
                x.as_ptr(),
                k32,
                w.as_ptr(),
                m32,
                0.0,
                y.as_mut_ptr(),
                m32,
            );
        }
        true
    }
}

/// `y = x @ w` with x (n, k), w (k, m), y (n, m), all row-major; `y` is overwritten.
pub fn sgemm(x: &[f32], w: &[f32], y: &mut [f32], n: usize, k: usize, m: usize) {
    assert!(x.len() == n * k && w.len() == k * m && y.len() == n * m);
    if n == 0 || m == 0 {
        return;
    }
    if k == 0 {
        // an empty product; Accelerate would reject lda = 0 with a message on stderr
        y.fill(0.0);
        return;
    }
    #[cfg(target_os = "macos")]
    if crate::perf::ACCELERATE.load(std::sync::atomic::Ordering::Relaxed)
        && accelerate::sgemm(x, w, y, n, k, m)
    {
        return;
    }
    // SAFETY: lengths checked above; strides describe dense row-major matrices; beta = 0 never
    // reads y.
    unsafe {
        matrixmultiply::sgemm(
            n,
            k,
            m,
            1.0,
            x.as_ptr(),
            k as isize,
            1,
            w.as_ptr(),
            m as isize,
            1,
            0.0,
            y.as_mut_ptr(),
            m as isize,
            1,
        );
    }
}
