//! Contiguous f64 dot products in the order used by OpenBLAS on Skylake-X.
//!
//! The thirty-two sums are folded into sixteen *before* processing
//! the optional block of sixteen. Each of the final four lanes is
//! reduced from left to right. The scalar tail continues the same sum
//! with fused multiply-adds. Reassociating these operations can change
//! the convergence of sparse solvers.

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,fma")]
pub(super) unsafe fn dot(n: usize, a: *const f64, b: *const f64) -> f64 {
    // SAFETY: the caller supplies n contiguous elements in each vector.
    unsafe { reduce(n, a, b) }
}

/// # Safety
/// Both vectors have n readable, aligned entries. They may overlap.
#[inline(always)]
unsafe fn reduce(n: usize, a: *const f64, b: *const f64) -> f64 {
    // SAFETY: only access complete groups. The remaining entries
    // are processed one at a time up to (but excluding) n.
    unsafe {
        let fma = |i: usize, sum| (*a.add(i)).mul_add(*b.add(i), sum);
        let mut wide = [0.0; 32];
        let mut i = 0;
        while n - i >= 32 {
            for (j, sum) in wide.iter_mut().enumerate() {
                *sum = fma(i + j, *sum);
            }
            i += 32;
        }
        let mut narrow = [0.0; 16];
        for (j, sum) in narrow.iter_mut().enumerate() {
            let k = (j / 4) * 8 + j % 4;
            *sum = wide[k] + wide[k + 4];
        }
        if n - i >= 16 {
            for (j, sum) in narrow.iter_mut().enumerate() {
                *sum = fma(i + j, *sum);
            }
            i += 16;
        }
        let lane = |j: usize| narrow[j] + narrow[j + 4] + narrow[j + 8] + narrow[j + 12];
        let mut sum = (lane(0) + lane(2)) + (lane(1) + lane(3));
        while i < n {
            sum = fma(i, sum);
            i += 1;
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_boundaries_and_tail() {
        let large = 2.0f64.powi(60);
        let eps = 2.0f64.powi(-27);
        let mut a = [0.0; 65];
        let mut b = [1.0; 65];
        a[0] = large;
        a[4] = -large;
        a[2] = 1.0;
        // SAFETY: both inputs have room for every length below.
        unsafe {
            for n in [16, 17, 31, 32, 47, 48, 64, 65] {
                assert_eq!(reduce(n, a.as_ptr(), b.as_ptr()), 1.0);
            }
            a.fill(0.0);
            a[0] = -1.0;
            for i in [1, 16, 32, 64] {
                a[i] = 1.0 + eps;
                b[i] = 1.0 - eps;
                assert_eq!(reduce(i + 1, a.as_ptr(), b.as_ptr()), -eps * eps);
                a[i] = 0.0;
                b[i] = 1.0;
            }
        }
    }
}
