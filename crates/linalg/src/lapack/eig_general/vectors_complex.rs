//! Eigenvectors of complex matrices (`f2c_{c,z}_lapack.c`: parts of `?trevc` and `?geev`).

use rustynumpy_math::blas::{BlasScalar, Diag, Mat, RealScalar, Trans, Uplo, Vector};

use super::{divide_real, latrs};
use crate::lapack::util::{prec, safmin};

/// Solve `(t - lambda) * y = scale * x` (or with the adjoint matrix) for a triangular matrix `t`,
/// perturbing eigenvalues that are too close to `lambda`. Returns `scale`.
unsafe fn solve_shifted<T: BlasScalar>(
    trans: Trans,
    t: Mat<T>,
    lambda: T,
    n: usize,
    x: Vector<T>,
    norms: &mut [T::Real],
) -> T::Real {
    let ulp = prec::<T::Real>();
    let smlnum = safmin::<T::Real>() * (T::Real::from_usize(n) / ulp);
    let smin = RealScalar::max(ulp * lambda.abs1(), smlnum);
    let diagonal = t.diag();
    let saved = diagonal.to_vec();
    for (k, &v) in saved.iter().enumerate() {
        let shifted = v - lambda;
        diagonal.set(k, if shifted.abs1() < smin { T::from_real(smin) } else { shifted });
    }
    let scale = latrs(Uplo::Upper, trans, Diag::NonUnit, t, x, norms, true);
    for (k, &v) in saved.iter().enumerate() {
        diagonal.set(k, v);
    }
    scale
}

/// [`super::EigScalar::solve_right`]
pub(super) unsafe fn solve_right<T: BlasScalar>(
    t: Mat<T>,
    ki: usize,
    norms: &mut [T::Real],
    x: Mat<T>,
) {
    let x = x.col(0);
    for k in 0..ki {
        x.set(k, -t.at(k, ki));
    }
    let (before, lambda) = (t.sub(0, 0, ki, ki), t.at(ki, ki));
    let scale = solve_shifted(Trans::No, before, lambda, t.order(), x.sub(0, ki), &mut norms[..ki]);
    x.set(ki, T::from_real(scale));
}

/// [`super::EigScalar::solve_left`]
pub(super) unsafe fn solve_left<T: BlasScalar>(
    t: Mat<T>,
    ki: usize,
    norms: &mut [T::Real],
    x: Mat<T>,
) {
    let (n, x, next) = (t.order(), x.col(0), ki + 1);
    for k in next..n {
        x.set(k, -t.at(ki, k).conj());
    }
    let (after, lambda) = (t.from(next, next), t.at(ki, ki));
    let scale = solve_shifted(Trans::ConjTrans, after, lambda, n, x.from(next), &mut norms[next..]);
    x.set(ki, T::from_real(scale));
}

/// [`super::EigScalar::normalize`]
pub(super) unsafe fn normalize<T: BlasScalar>(v: Mat<T>) {
    let mut sizes = vec![T::Real::ZERO; v.rows()];
    for i in 0..v.cols() {
        let x = v.col(i);
        x.scal_real(T::Real::ONE / x.nrm2());
        for (k, size) in sizes.iter_mut().enumerate() {
            *size = x.at(k).abs_sqr();
        }
        let k = Vector::from_slice(&mut sizes).iamax();
        x.scal(divide_real(x.at(k).conj(), sizes[k].sqrt()));
        x.set(k, T::from_real(x.at(k).real()));
    }
}
