//! Eigenvalues and eigenvectors of real symmetric and complex Hermitian matrices:
//! `xSYEVD`, `xHEEVD`.

use super::Error;
use super::gesdd::copy_real;
use super::householder::ormqr;
use super::rotations::{lascl, scale_fully};
use super::stedc::{SMLSIZ, stedc};
use super::steqr::{steqr, sterf};
use super::tridiag::hetrd;
use crate::blas::level1::swap_v;
use crate::blas::level2::{Op, Uplo};
use crate::blas::level3::Side;
use crate::scalar::{Real, Scalar};
use crate::view::Mat;
use rnp_math::Float;

/// Computes all eigenvalues of a real symmetric or complex Hermitian matrix, in
/// ascending order, and optionally its eigenvectors (`xSYEVD`, `xHEEVD`).
///
/// Only the `uplo` triangle of `a` is referenced, and imaginary parts on the
/// diagonal are ignored. If `vectors` is set, orthonormal eigenvectors replace
/// `a`, one per column; otherwise the contents of `a` are lost. On failure `w` and
/// `a` hold no useful values.
///
/// # Panics
/// Unless `a` is square and `w` has one element per row.
#[track_caller]
pub fn heevd<T: Scalar>(
    vectors: bool,
    uplo: Uplo,
    a: Mat<'_, T>,
    w: &mut [T::Real],
) -> Result<(), Error> {
    let n = a.rows();
    assert!(a.cols() == n && w.len() == n, "shape mismatch");
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        w[0] = a.at(0, 0).re();
        if vectors {
            a.set(0, 0, T::one());
        }
        return Ok(());
    }
    let upper = uplo == Uplo::Upper;
    if upper {
        // Number rows and columns backwards, see `hetrd`.
        for j in 0..n {
            for i in j + 1..n {
                a.set(i, j, a.at(n - 1 - i, n - 1 - j));
            }
        }
        for j in 0..n / 2 {
            let (x, y) = (a.at(j, j), a.at(n - 1 - j, n - 1 - j));
            a.set(j, j, y);
            a.set(n - 1 - j, n - 1 - j, x);
        }
    }

    // Bring the norm into a range where squares neither overflow nor underflow.
    let small = T::Real::SAFE_MIN / T::Real::PREC;
    let (rmin, rmax) = (small.sqrt(), (T::Real::ONE / small).sqrt());
    let norm = lower_max_abs(a);
    let mut sigma = None;
    if norm > T::Real::ZERO && norm < rmin {
        sigma = Some(rmin / norm);
    } else if norm > rmax {
        sigma = Some(rmax / norm);
    }
    if let Some(sigma) = sigma {
        lascl(T::Real::ONE, sigma, |mul| {
            for j in 0..n {
                scale_fully(a.col_at(j, j, n - j), mul);
            }
        });
    }

    let mut e = vec![T::Real::ZERO; n - 1];
    let mut tau = vec![T::zero(); n - 1];
    hetrd(a, w, &mut e, &mut tau);
    if upper {
        w.reverse();
        e.reverse();
    }
    let row = |i: usize| if upper { n - 1 - i } else { i };
    if vectors {
        let mut z = vec![T::zero(); n * n];
        let z = Mat::packed(&mut z, n, n);
        tridiagonal_vectors(w, &mut e, z)?;
        // Make room for the eigenvectors in `a`.
        let mut v = vec![T::zero(); (n - 1) * (n - 1)];
        let v = Mat::packed(&mut v, n - 1, n - 1);
        for j in 0..n - 1 {
            v.col_at(j, j, n - 1 - j)
                .copy_from(a.col_at(j + 1, j, n - 1 - j));
        }
        for j in 0..n {
            for i in 0..n {
                a.set(i, j, z.at(row(i), j));
            }
        }
        ormqr(Side::Left, Op::N, v, &tau, a.sub(1, 0, n - 1, n));
        if upper {
            for i in 0..n / 2 {
                swap_v(a.row(i), a.row(n - 1 - i));
            }
        }
    } else {
        sterf(w, &mut e)?;
    }
    if let Some(sigma) = sigma {
        for x in w {
            *x *= T::Real::ONE / sigma;
        }
    }
    Ok(())
}

/// [`stedc`] with vectors that may be complex (`xSTEDC` with `COMPZ = 'I'`).
fn tridiagonal_vectors<T: Scalar>(
    d: &mut [T::Real],
    e: &mut [T::Real],
    z: Mat<'_, T>,
) -> Result<(), Error> {
    let n = d.len();
    if n <= SMLSIZ {
        // Small matrices are handled with complex rotations. These change the signs of the
        // imaginary parts, which are all zero.
        z.fill(T::zero(), T::one());
        return steqr(d, e, z);
    }
    let mut real = vec![T::Real::ZERO; n * n];
    let real = Mat::packed(&mut real, n, n);
    stedc(d, e, real)?;
    copy_real(real, z);
    Ok(())
}

/// Largest magnitude in the lower triangle, NaN if there is any (`xLANHE` with
/// `NORM = 'M'`).
fn lower_max_abs<T: Scalar>(a: Mat<'_, T>) -> T::Real {
    let mut norm = T::Real::ZERO;
    for j in 0..a.cols() {
        for i in j..a.rows() {
            let x = if i == j {
                Float::abs(a.at(i, i).re())
            } else {
                a.at(i, j).modulus()
            };
            if norm < x || x.is_nan() {
                norm = x;
            }
        }
    }
    norm
}
