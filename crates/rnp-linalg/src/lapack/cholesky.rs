//! Cholesky factorisation: `xPOTRF`, `xPOTRS`.
//!
//! The results follow the reference LAPACK. As for the LU factorisation, the
//! order of operations on small matrices is that of OpenBLAS
//! (`lapack/potf2/potf2_L.c`).

use super::Error;
use super::lu::{fused, scale_column, strided_dot, subtract_columns};
use crate::blas::level2::{Diag, Op, Uplo};
use crate::blas::level3::{Side, herk_v, trsm_v, trsv_v};
use crate::blas::simd::{Kernel, Simd, SimdReal};
use crate::scalar::Scalar;
use crate::view::{Mat, disjoint};
use rnp_math::Float;

/// Matrices up to this order are factored without recursion.
const LEAF: usize = 32;

/// Computes the Cholesky factorisation of a Hermitian (or real symmetric)
/// positive definite matrix in place (`xPOTRF`): `A = L * L^H` if `uplo` is
/// [`Uplo::Lower`], `A = U^H * U` if it is [`Uplo::Upper`].
///
/// Only the named triangle is referenced and overwritten.
///
/// # Errors
/// [`Error::NotPositiveDefinite`] if a leading minor is not positive. A matrix
/// with NaN is not reported as such, but yields a factor with NaN, as with
/// OpenBLAS.
#[track_caller]
pub fn potrf<T: Scalar>(uplo: Uplo, a: Mat<'_, T>) -> Result<(), Error> {
    let n = a.rows();
    assert_eq!(a.cols(), n, "the matrix must be square");
    let info = match uplo {
        Uplo::Lower => lower(a),
        Uplo::Upper => {
            // U is the adjoint of the lower factor.
            let mut buf = vec![T::zero(); n * n];
            let l = Mat::packed(&mut buf, n, n);
            for j in 0..n {
                for i in 0..j + 1 {
                    l.set(j, i, a.at(i, j).conj());
                }
            }
            let info = lower(l);
            for j in 0..n {
                for i in 0..j + 1 {
                    a.set(i, j, l.at(j, i).conj());
                }
            }
            info
        }
    };
    info.map_or(Ok(()), |order| Err(Error::NotPositiveDefinite(order)))
}

/// Returns the order of the first minor that is not positive definite.
fn lower<T: Scalar>(a: Mat<'_, T>) -> Option<usize> {
    let n = a.rows();
    if n <= LEAF {
        // SAFETY: the view vouches for all elements.
        return unsafe { T::Real::dispatch(Potf2 { a }) };
    }
    let n1 = (n / 2).next_multiple_of(16);
    let n2 = n - n1;
    let (a11, a21, a22) = (
        a.sub(0, 0, n1, n1),
        a.sub(n1, 0, n2, n1),
        a.sub(n1, n1, n2, n2),
    );
    if let Some(order) = lower(a11) {
        return Some(order);
    }
    trsm_v(Side::Right, Uplo::Lower, Op::C, Diag::NonUnit, a11, a21);
    herk_v(Uplo::Lower, Op::N, -T::Real::ONE, a21, T::Real::ONE, a22);
    lower(a22).map(|order| n1 + order)
}

/// Unblocked factorisation of the lower triangle, column by column.
struct Potf2<'a, T> {
    a: Mat<'a, T>,
}

impl<T: Scalar> Kernel<T::Real> for Potf2<'_, T> {
    type Out = Option<usize>;

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) -> Option<usize> {
        let (n, ld) = (self.a.rows(), self.a.ld());
        let a = self.a.as_ptr();
        // SAFETY: rows and columns stay below `n`.
        unsafe {
            for j in 0..n {
                let row = |k: usize| *a.add(j + k * ld);
                let own = a.add(j + j * ld);
                let sum = strided_dot::<S, T>(j, |k| (row(k).conj(), row(k))).re();
                let pivot = (*own).re() - sum;
                if pivot <= T::Real::ZERO {
                    *own = T::from_real(pivot);
                    return Some(j + 1);
                }
                let pivot = pivot.sqrt();
                *own = T::from_real(pivot);

                let len = n - j - 1;
                let groups = len / 4 * 4;
                let (left, below) = (a.add(j + 1), own.add(1));
                let x = |k: usize| row(k).conj();
                subtract_columns::<S, T>(groups * T::PARTS, j, left, ld, x, false, below);
                for i in groups..len {
                    let mut sum = T::zero();
                    for k in 0..j {
                        sum = fused::<S, T>(*left.add(i + k * ld), x(k), sum);
                    }
                    *below.add(i) -= sum;
                }
                let f = T::from_real(T::Real::ONE / pivot);
                scale_column::<S, T>(len * T::PARTS, f, below);
            }
        }
        None
    }
}

/// Solves `A * X = B` with the factor [`potrf`] computed, overwriting `B`
/// (`xPOTRS`).
#[track_caller]
pub fn potrs<T: Scalar>(uplo: Uplo, a: Mat<'_, T>, b: Mat<'_, T>) {
    let n = a.rows();
    assert!(a.cols() == n && b.rows() == n, "shape mismatch");
    assert!(disjoint(a, b), "the matrices overlap");
    let ops = if uplo == Uplo::Lower {
        [Op::N, Op::C]
    } else {
        [Op::C, Op::N]
    };
    for op in ops {
        if b.cols() == 1 {
            trsv_v(uplo, op, Diag::NonUnit, a, b.col(0));
        } else {
            trsm_v(Side::Left, uplo, op, Diag::NonUnit, a, b);
        }
    }
}
