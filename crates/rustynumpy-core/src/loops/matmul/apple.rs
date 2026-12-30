//! Small complex products on Apple silicon.
//!
//! The Accelerate kernels used by NumPy's arm64 macOS wheels accumulate
//! four real dot products. In particular, the imaginary diagonal of a
//! finite Hermitian product cancels exactly before conversion to c64.
//! Combining the real and imaginary terms at every step changes the
//! input to iterative solvers, even when those terms are very small.

use super::{Operand, Scalar};
use crate::math::{Float, fpstatus};

#[derive(Default, Clone, Copy)]
struct Parts<R> {
    rr: R,
    ii: R,
    ir: R,
    ri: R,
}

impl<R: Float> Parts<R> {
    #[inline]
    fn accumulate<T: Scalar<Real = R>>(&mut self, a: T, b: T, fused: bool) {
        if fused {
            self.rr = a.re().mul_add(b.re(), self.rr);
            self.ii = a.im().mul_add(b.im(), self.ii);
            self.ir = a.im().mul_add(b.re(), self.ir);
            self.ri = a.re().mul_add(b.im(), self.ri);
        } else {
            self.rr += a.re() * b.re();
            self.ii += a.im() * b.im();
            self.ir += a.im() * b.re();
            self.ri += a.re() * b.im();
        }
    }

    #[inline]
    fn value<T: Scalar<Real = R>>(self) -> T {
        T::new(self.rr - self.ii, self.ir + self.ri)
    }

    #[inline]
    fn combine(self, other: Self) -> Self {
        Self {
            rr: self.rr + other.rr,
            ii: self.ii + other.ii,
            ir: self.ir + other.ir,
            ri: self.ri + other.ri,
        }
    }
}

/// A small complex matrix product, including a vector on the right.
///
/// # Safety
/// The two unconjugated operands must be readable for m by n and n by p
/// elements. The m by p output must have distinct writable elements and
/// must not overlap either input. All strides count elements.
pub(super) unsafe fn product<T: Scalar>(
    a: Operand<T>,
    b: Operand<T>,
    c: *mut T,
    rs: isize,
    cs: isize,
    m: isize,
    n: isize,
    p: isize,
) {
    debug_assert!(T::COMPLEX && !a.conj && !b.conj);
    // Accelerate preserves the floating-point status of its caller.
    // A flagged operation before this product must remain visible.
    let before = fpstatus::get();
    let row_gemv = p == 1 && a.cs == 1;
    let single = size_of::<T::Real>() == 4;
    for i in 0..m {
        for j in 0..p {
            let term = |k: isize| {
                // SAFETY: i, k and j index the two input rectangles.
                unsafe {
                    let x = a.ptr.offset(i * a.rs + k * a.cs).read();
                    let y = b.ptr.offset(k * b.rs + j * b.cs).read();
                    // GEMV scales the right vector by the complex
                    // coefficient 1+0i before the reduction. With an
                    // infinite component this creates a NaN in the other.
                    (x, if p == 1 { T::one() * y } else { y })
                }
            };
            let mut sum = Parts::default();
            let result = if row_gemv && single && n >= 4 {
                // Pairs of terms accumulate separately. Reserve one or
                // two unfused terms, with the last always in lane one.
                let mut odd = Parts::default();
                let end = (n - 1) & !1;
                for k in (0..end).step_by(2) {
                    let (x, y) = term(k);
                    sum.accumulate(x, y, true);
                    let (x, y) = term(k + 1);
                    odd.accumulate(x, y, true);
                }
                if end < n - 1 {
                    let (x, y) = term(end);
                    sum.accumulate(x, y, false);
                }
                let (x, y) = term(n - 1);
                odd.accumulate(x, y, false);
                // A short row or an unpaired output row reduces the
                // lanes before combining the real and imaginary parts.
                if n == 4 || (m % 2 == 1 && i == m - 1) {
                    sum.combine(odd).value()
                } else {
                    sum.value::<T>() + odd.value::<T>()
                }
            } else {
                // In row-major GEMV, double precision finishes with an
                // unfused product. Short single-precision rows never fuse.
                for k in 0..n {
                    let (x, y) = term(k);
                    sum.accumulate(x, y, !row_gemv || (!single && k < n - 1));
                }
                sum.value()
            };
            // SAFETY: the caller guarantees a distinct element at (i, j).
            unsafe { c.offset(i * rs + j * cs).write(result) };
        }
    }
    fpstatus::restore(before);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{c64, c128};

    fn rows<T: Scalar>(row: &[T], vector: &[T], column_major: bool) -> [T; 3] {
        assert_eq!(row.len(), vector.len());
        let n = row.len() as isize;
        let mut result = [T::default(); 5];
        let mut a = row.repeat(3);
        let (rs, cs) = if column_major {
            for (column, x) in a.as_chunks_mut::<3>().0.iter_mut().zip(row) {
                column.fill(*x);
            }
            (1, 3)
        } else {
            (n, 1)
        };
        // SAFETY: three complete input rows and a vector of length n,
        // with separate storage for outputs at indices 0, 2 and 4.
        unsafe {
            product(
                Operand::new(a.as_ptr(), rs, cs),
                Operand::new(vector.as_ptr(), 1, 0),
                result.as_mut_ptr(),
                2,
                0,
                3,
                n,
                1,
            );
        }
        assert_eq!([result[1], result[3]], [T::default(); 2]);
        [result[0], result[2], result[4]]
    }

    #[test]
    fn fused_columns_and_unfused_row_tails() {
        let e = 1.0 / 8192.0;
        let a = [c64::new(-1.0, 0.0), c64::new(1.0 + e, 0.0)];
        let x = [c64::one(), c64::new(1.0 - e, 0.0)];
        assert_eq!(rows(&a, &x, false), [c64::zero(); 3]);
        assert_eq!(rows(&a, &x, true), [c64::new(-e * e, 0.0); 3]);

        let e = 1.0 / 134217728.0;
        let a = [c128::new(-1.0, 0.0), c128::new(1.0 + e, 0.0), c128::zero()];
        let x = [c128::one(), c128::new(1.0 - e, 0.0), c128::one()];
        assert_eq!(rows(&a[..2], &x[..2], false), [c128::zero(); 3]);
        assert_eq!(rows(&a, &x, false), [c128::new(-e * e, 0.0); 3]);
    }

    #[test]
    fn paired_rows_and_last_singleton() {
        let large = 1073741824.0;
        let mut a = [c64::zero(); 6];
        a[0] = c64::new(large, large);
        a[1] = c64::one();
        let mut x = [c64::one(); 6];
        x[0].im = 1.0;
        let pair = c64::new(1.0, large + large);
        let last = c64::new(0.0, large + large);
        for n in 3..=6 {
            let expected = if n <= 4 {
                [last; 3]
            } else {
                [pair, pair, last]
            };
            assert_eq!(rows(&a[..n], &x[..n], false), expected);
        }
    }

    #[test]
    fn vector_scaling_and_exception_flags() {
        use crate::math::fpstatus::FpFlags;
        let x = [c64::new(f32::INFINITY, 1.0), c64::one()];
        let y = [c64::new(2.0, 3.0), c64::one()];
        let saved = fpstatus::take();
        fpstatus::raise(FpFlags::DIVIDE_BY_ZERO);
        let scaled = rows(&y, &x, false);
        let unscaled = rows(&x, &y, true);
        let raised = fpstatus::take();
        fpstatus::restore(saved);
        assert_eq!(raised, FpFlags::DIVIDE_BY_ZERO);
        for v in scaled {
            assert!(v.re.is_nan() && v.im.is_nan());
        }
        assert_eq!(unscaled, [c64::new(f32::INFINITY, f32::INFINITY); 3]);
    }

    #[test]
    fn hermitian_diagonal_cancels_with_strided_output() {
        let a = [
            c128::new(0.1, 0.7),
            c128::new(-0.4, 1.7),
            c128::new(2.3, 0.6),
            c128::new(0.9, -1.2),
        ];
        let b = a.map(|x| x.conj());
        let mut c = [c128::one(); 5];
        // SAFETY: A and conjugate(A) are 2 by 2. The transpose of B
        // uses the same storage. Output rows have a gap of one element.
        unsafe {
            product(
                Operand::new(a.as_ptr(), 2, 1),
                Operand::new(b.as_ptr(), 1, 2),
                c.as_mut_ptr(),
                3,
                1,
                2,
                2,
                2,
            );
        }
        assert_eq!((c[0].im, c[4].im), (0.0, 0.0));
        assert_eq!(c[1], c[3].conj());
        assert_eq!(c[2], c128::one());
    }
}
