//! Contiguous binary64 dot products on Apple silicon.
//!
//! NumPy's macOS wheels use Accelerate. The order of the additions and
//! the fused steps matter, for instance to the residuals of a nearly
//! singular sparse system. Group terms in pairs, with the middle of the
//! second vector aligned to 16 bytes. The outer pairs start two of the
//! four accumulators. No bytes outside the vectors are touched.

type Pair = [f64; 2];

#[inline(always)]
fn add(a: Pair, b: Pair) -> Pair {
    [a[0] + b[0], a[1] + b[1]]
}

/// # Safety
/// Both vectors must contain at least `n` readable, aligned numbers.
/// Called for `n >= 4`.
#[inline]
pub(super) unsafe fn dot(n: usize, a: *const f64, b: *const f64) -> f64 {
    debug_assert!(n >= 4);
    // SAFETY: the end pairs do not overlap the intervening complete pairs.
    // After the leading pair, i increases by exactly two per remaining pair.
    unsafe {
        let product = |i: usize| *a.add(i) * *b.add(i);
        let accumulate = |sum: Pair, i: usize| {
            let x = a.add(i).cast::<Pair>().read();
            let y = b.add(i).cast::<Pair>().read();
            [x[0].mul_add(y[0], sum[0]), x[1].mul_add(y[1], sum[1])]
        };
        let mut i = if n == 4 || b.addr().is_multiple_of(16) {
            2
        } else {
            1
        };
        let end = n - 2 + (n - i) % 2;
        let mut left = [product(0), if i == 2 { product(1) } else { 0.0 }];
        let mut right = [if end + 1 < n { product(end) } else { 0.0 }, product(n - 1)];
        let mut even = [0.0; 2];
        let mut odd = [0.0; 2];
        while i + 8 <= end {
            even = accumulate(even, i);
            odd = accumulate(odd, i + 2);
            left = accumulate(left, i + 4);
            right = accumulate(right, i + 6);
            i += 8;
        }
        if i >= 8 {
            left = add(left, even);
            right = add(right, odd);
        }
        if i < end {
            left = accumulate(left, i);
        }
        if i + 2 < end {
            right = accumulate(right, i + 2);
        }
        if i + 4 < end {
            left = accumulate(left, i + 4);
        }
        let lanes = add(left, right);
        // The result of DDOT is added to the initial positive zero.
        (lanes[0] + lanes[1]) + 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(align(16))]
    struct Aligned([f64; 34]);

    #[test]
    fn cancellation_and_fused_terms() {
        let mut a = [0.0; 33];
        let mut b = Aligned([1.0; 34]);
        let large = 2.0f64.powi(60);
        a[..3].copy_from_slice(&[large, -large, 1.0]);
        // SAFETY: a has length 33, b has room for both alignments.
        unsafe {
            for n in [5, 10, 16, 32, 33] {
                assert_eq!(dot(n, a.as_ptr(), b.0.as_ptr()), 0.0);
                assert_eq!(dot(n, a.as_ptr(), b.0.as_ptr().add(1)), 1.0);
            }
            a[..3].copy_from_slice(&[large, 1.0, -large]);
            assert_eq!(dot(4, a.as_ptr(), b.0.as_ptr()), 1.0);
            // The leading pair seeds the accumulator used by term two.
            let eps = 2.0f64.powi(-27);
            a[..3].copy_from_slice(&[-1.0, 0.0, 1.0 + eps]);
            b.0[2] = 1.0 - eps;
            assert_eq!(dot(6, a.as_ptr(), b.0.as_ptr()), -eps * eps);
        }
    }
}
