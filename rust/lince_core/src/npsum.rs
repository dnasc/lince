//! NumPy's `add.reduce` over a contiguous axis (pairwise summation), so sums of more than seven
//! values round as in the Python reference.

pub trait Num: Copy + std::ops::Add<Output = Self> {
    const ZERO: Self;
}
impl Num for f32 {
    const ZERO: f32 = 0.0;
}
impl Num for f64 {
    const ZERO: f64 = 0.0;
}

/// `numpy/_core/src/umath/loops_utils.h.src::pairwise_sum` (block size 128, 8 accumulators).
pub fn pairwise<T: Num>(a: &[T]) -> T {
    let n = a.len();
    if n < 8 {
        let mut s = T::ZERO;
        for &x in a {
            s = s + x;
        }
        s
    } else if n <= 128 {
        let mut r = [T::ZERO; 8];
        r.copy_from_slice(&a[..8]);
        let full = n - n % 8;
        let mut i = 8;
        while i < full {
            for j in 0..8 {
                r[j] = r[j] + a[i + j];
            }
            i += 8;
        }
        let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &x in &a[full..] {
            s = s + x;
        }
        s
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(&a[..n2]) + pairwise(&a[n2..])
    }
}
