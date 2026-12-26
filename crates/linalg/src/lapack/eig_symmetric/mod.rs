//! Eigenvalues and eigenvectors of symmetric and Hermitian matrices
//! (`f2c_{s,d,c,z}_lapack.c`: `?syevd`/`?heevd`).
//!
//! [`syevd`] is what `numpy.linalg.eigh` and `eigvalsh` call. It reduces the matrix to
//! tridiagonal form ([`sytrd`]), finds the eigenvalues of that by QL iteration ([`sterf`])
//! or, if eigenvectors are wanted, by divide and conquer ([`stedc`]) with QL iteration
//! ([`steqr`]) for parts of up to 25 rows, and transforms the vectors back ([`ormtr`]).
//!
//! Everything is generic over the scalar type; the real functions serve as the Hermitian ones,
//! too. The conventions are those of [`lapack`](super).

mod accumulate;
mod divide;
mod ql;
mod secular;
mod tridiagonal;

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Side, Trans, Uplo};

pub use accumulate::lacrm;
pub use divide::stedc;
pub use ql::{steqr, sterf};
pub use secular::{laed4, laed5, laed6};
pub use tridiagonal::{latrd, ormtr, sytd2, sytrd};

use super::util::{Kind, Norm, lanhe, lascl, prec, safmin};

/// What to do with eigenvectors of a tridiagonal matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compz {
    /// Compute eigenvalues only (`'N'`).
    None,
    /// Multiply a given matrix by the eigenvectors from the right (`'V'`).
    Vectors,
    /// Return the eigenvectors (`'I'`).
    Identity,
}

/// A matrix of a real type as one of its real type, which is the same.
fn as_real<T: BlasScalar>(a: Mat<T>) -> Mat<T::Real> {
    debug_assert!(!T::IS_COMPLEX);
    Mat::new(a.ptr().cast(), a.rows(), a.cols(), a.rs(), a.cs())
}

/// Eigenvalues in increasing order of the `n` by `n` symmetric or Hermitian matrix `a`, which
/// is stored by columns.
///
/// Only the triangle `uplo` is read, and of the diagonal only the real parts. With
/// `want_vectors`, `a` is overwritten with orthonormal eigenvectors: column `j` belongs to
/// eigenvalue `j`. Otherwise the triangle is destroyed.
///
/// The error is LAPACK's `info`, which is not zero if the algorithm has not converged; `a` is of
/// no use then. This happens for matrices with NaN, but not for all of them: the others give NaN,
/// as in NumPy.
///
/// Panics if `a` does not have `n * n` elements.
///
/// ```
/// use rustynumpy_linalg::lapack::eig_symmetric::syevd;
/// use rustynumpy_math::blas::Uplo;
///
/// let mut a = [2.0, 1.0, f64::NAN, 2.0]; // the upper triangle is not used
/// let w = syevd(2, &mut a, Uplo::Lower, true).unwrap();
/// assert!((w[0] - 1.0).abs() < 1e-15 && (w[1] - 3.0).abs() < 1e-15);
/// assert!((a[0] + a[1]).abs() < 1e-15 && (a[2] - a[3]).abs() < 1e-15);
/// ```
pub fn syevd<T: BlasScalar>(
    n: usize,
    a: &mut [T],
    uplo: Uplo,
    want_vectors: bool,
) -> Result<Vec<T::Real>, usize> {
    assert_eq!(n.checked_mul(n), Some(a.len()), "syevd: size of the matrix");
    let mut w = vec![T::Real::ZERO; n];
    // SAFETY: the view covers the slice.
    let info = unsafe { syevd_view(Mat::from_slice(a, n, n, n), uplo, want_vectors, &mut w) };
    if info == 0 { Ok(w) } else { Err(info) }
}

/// [`syevd`] on a view. `w` receives the eigenvalues, and the result is `info`.
pub unsafe fn syevd_view<T: BlasScalar>(
    a: Mat<T>,
    uplo: Uplo,
    want_vectors: bool,
    w: &mut [T::Real],
) -> usize {
    let n = a.order();
    assert_eq!(w.len(), n, "syevd: number of eigenvalues");
    if n == 0 {
        return 0;
    }
    if n == 1 {
        w[0] = a.at(0, 0).real();
        if want_vectors {
            a.set(0, 0, T::ONE);
        }
        return 0;
    }

    if T::IS_COMPLEX {
        // The imaginary parts of the diagonal may be anything; scaling would spread a NaN.
        for i in 0..n {
            a.set(i, i, T::from_real(a.at(i, i).real()));
        }
    }

    // Scale the matrix so that squares of its elements neither overflow nor underflow.
    let one = T::Real::ONE;
    let smlnum = safmin::<T::Real>() / prec();
    let (rmin, rmax) = (smlnum.sqrt(), (one / smlnum).sqrt());
    let norm = lanhe(Norm::Max, uplo, a);
    let scale = if norm > T::Real::ZERO && norm < rmin {
        Some(rmin / norm)
    } else if norm > rmax {
        Some(rmax / norm)
    } else {
        None
    };
    if let Some(sigma) = scale {
        let kind = if uplo == Uplo::Lower { Kind::Lower } else { Kind::Upper };
        lascl(kind, one, sigma, a);
    }

    let mut e = vec![T::Real::ZERO; n - 1];
    let mut tau = vec![T::ZERO; n - 1];
    sytrd(uplo, a, w, &mut e, &mut tau);
    let info;
    if want_vectors {
        let mut vectors = vec![T::ZERO; n * n];
        let z = Mat::from_slice(&mut vectors, n, n, n);
        info = stedc(Compz::Identity, w, &mut e, z);
        ormtr(Side::Left, uplo, Trans::No, a, &tau, z);
        a.copy_from(z);
    } else {
        info = sterf(w, &mut e);
    }
    if let Some(sigma) = scale {
        w.iter_mut().for_each(|w| *w *= one / sigma);
    }
    info
}
