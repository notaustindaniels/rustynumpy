//! Double-precision reductions in the order used by OpenBLAS on Skylake-X.
//!
//! The thirty-two sums are folded into sixteen *before* processing
//! the optional block of sixteen. Each of the final four lanes is
//! reduced from left to right. The scalar tail continues the same sum
//! with fused multiply-adds. Reassociating these operations can change
//! the convergence of sparse solvers.

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,fma")]
pub(super) unsafe fn dot(n: usize, a: *const f64, sa: isize, b: *const f64, sb: isize) -> f64 {
    // SAFETY: the caller supplies n elements with these strides.
    unsafe {
        if sa == 1 && sb == 1 {
            reduce(n, a, b)
        } else {
            strided(n, a, sa, b, sb)
        }
    }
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

/// Non-unit strides use two sums of pairs, with any trailing products
/// accumulated into the even sum before the two are combined.
///
/// # Safety
/// Each vector has n readable entries, with strides in elements.
#[inline(always)]
unsafe fn strided(n: usize, a: *const f64, sa: isize, b: *const f64, sb: isize) -> f64 {
    let (mut even, mut odd) = (0.0, 0.0);
    let n = n as isize;
    let mut i = 0;
    // SAFETY: the four-element loop stops before an incomplete group.
    // The two terms of each pair are two strides apart.
    unsafe {
        let x = |j| *a.offset(j * sa);
        let y = |j| *b.offset(j * sb);
        let pair = |j| x(j).mul_add(y(j), x(j + 2) * y(j + 2));
        while n - i >= 4 {
            even += pair(i);
            odd += pair(i + 1);
            i += 4;
        }
        while i < n {
            even = x(i).mul_add(y(i), even);
            i += 1;
        }
    }
    even + odd
}

/// Small column-major DGEMV. Full groups of four rows with two
/// columns fuse the first product into the second. The scalar kernel
/// for one to three leftover rows uses the opposite order. If the
/// whole matrix has two or three rows stored without gaps, it also
/// handles each group of four columns as two separately rounded pairs.
///
/// # Safety
/// `a` addresses a row of n elements spaced lda apart. The vector
/// has n elements with stride sx. Full groups are used only for n == 2.
#[inline(always)]
unsafe fn row(
    a: *const f64,
    lda: isize,
    x: *const f64,
    sx: isize,
    n: isize,
    full_group: bool,
    pairs: bool,
) -> f64 {
    // SAFETY: read only complete groups, then the remaining elements.
    unsafe {
        let at = |j| *a.offset(j * lda);
        let value = |j| *x.offset(j * sx);
        let pair = |j| at(j).mul_add(value(j), at(j + 1) * value(j + 1));
        if full_group {
            debug_assert_eq!(n, 2);
            return pair(0) + 0.0;
        }
        let mut sum = 0.0;
        let mut i = 0;
        if pairs {
            while n - i >= 4 {
                sum += pair(i);
                sum += pair(i + 2);
                i += 4;
            }
        }
        while i < n {
            sum = at(i).mul_add(value(i), sum);
            i += 1;
        }
        sum + 0.0
    }
}

/// # Safety
/// The caller has checked the element types, CPU level and shape:
/// either two to three rows, or two columns and a contiguous vector.
/// The writable output is disjoint from the matrix and vector.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,fma")]
pub(in crate::loops) unsafe fn gemv(
    a: *const f64,
    lda: isize,
    x: *const f64,
    sx: isize,
    y: *mut f64,
    sy: isize,
    m: isize,
    n: isize,
) {
    let pairs = m < 4 && lda == m && sx == 1;
    for i in 0..m {
        // SAFETY: all rows have n columns and one writable output.
        unsafe {
            let sum = row(a.offset(i), lda, x, sx, n, i < (m & !3), pairs);
            y.offset(i * sy).write(sum);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strided_pairs_and_scalar_rows() {
        let eps = 2.0f64.powi(-27);
        let a = [1.0 + eps, 0.0, -1.0, 0.0];
        let b = [1.0 - eps, 0.0, 1.0, 0.0];
        // SAFETY: each vector covers four adjacent entries or two
        // entries with stride two.
        unsafe {
            assert_eq!(strided(4, a.as_ptr(), 1, b.as_ptr(), 1), -eps * eps);
            assert_eq!(strided(2, b.as_ptr(), 2, a.as_ptr(), 2), 0.0);
            assert_eq!(
                row(a.as_ptr(), 2, b.as_ptr(), 2, 2, true, false),
                -eps * eps
            );
            assert_eq!(row(a.as_ptr(), 2, b.as_ptr(), 2, 2, false, false), 0.0);
        }
    }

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
