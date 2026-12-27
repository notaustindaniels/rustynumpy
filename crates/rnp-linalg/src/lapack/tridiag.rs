//! Reduction of a Hermitian matrix to real symmetric tridiagonal form:
//! `xSYTRD`/`xHETRD`, `xLATRD`, `xSYTD2`/`xHETD2`.
//!
//! Only the variant for the lower triangle is written out. Counting rows and
//! columns backwards turns it into the one for the upper triangle, which starts
//! from the last column.

use super::householder::{NB, larfg};
use crate::blas::gemv::gemv_v;
use crate::blas::level1::{axpy_v, dotc, scal_v};
use crate::blas::level2::{Op, hemv, her2_sub};
use crate::blas::level3::her2k_sub;
use crate::scalar::Scalar;
use crate::view::{Mat, Vct};
use rnp_math::Float;

/// Reduces a Hermitian matrix `A`, given by its lower triangle, to tridiagonal
/// form `T = Q^H * A * Q` (`xHETRD` with `UPLO = 'L'`).
///
/// `d` receives the diagonal of `T` and `e` the one below it. `Q` is the product
/// of `n - 1` reflections, which are stored below the subdiagonal of `A` and in
/// `tau`. The strict upper triangle is not referenced.
pub(crate) fn hetrd<T: Scalar>(a: Mat<'_, T>, d: &mut [T::Real], e: &mut [T::Real], tau: &mut [T]) {
    let n = a.rows();
    assert!(a.cols() == n && d.len() == n && e.len() + 1 >= n && tau.len() + 1 >= n);
    let mut i = 0;
    if n > NB {
        let mut buf = vec![T::zero(); n * NB];
        while n - i > NB {
            let m = n - i;
            let w = Mat::packed(&mut buf[..m * NB], m, NB);
            let part = a.sub(i, i, m, m);
            latrd(part, &mut e[i..], &mut tau[i..], w);
            let rest = m - NB;
            let v = part.sub(NB, 0, rest, NB);
            her2k_sub(v, w.sub(NB, 0, rest, NB), part.sub(NB, NB, rest, rest));
            for j in i..i + NB {
                a.set(j + 1, j, T::from_real(e[j]));
                d[j] = a.at(j, j).re();
            }
            i += NB;
        }
    }
    let m = n - i;
    hetd2(a.sub(i, i, m, m), &mut d[i..], &mut e[i..], &mut tau[i..]);
}

/// Reduces the first `w.cols()` columns of `A` and returns in `W` what is needed
/// to update the rest, `A -= V * W^H + W * V^H` (`xLATRD`).
pub(crate) fn latrd<T: Scalar>(a: Mat<'_, T>, e: &mut [T::Real], tau: &mut [T], w: Mat<'_, T>) {
    let n = a.rows();
    let (zero, one) = (T::zero(), T::one());
    let mut row = [T::zero(); NB];
    for i in 0..w.cols() {
        // Bring column i up to date.
        let column = a.col_at(i, i, n - i);
        let real_diagonal = || a.set(i, i, T::from_real(a.at(i, i).re()));
        real_diagonal();
        for (left, right) in [(a, w), (w, a)] {
            for (l, x) in row[..i].iter_mut().enumerate() {
                *x = right.at(i, l).conj();
            }
            let row = Vct::new(&mut row[..i]);
            gemv_v(Op::N, -one, left.sub(i, 0, n - i, i), row, one, column);
        }
        real_diagonal();
        if i + 1 == n {
            break;
        }
        let m = n - i - 1;
        let (beta, t) = larfg(a.at(i + 1, i), a.col_at(i + 2, i, m - 1));
        e[i] = beta;
        tau[i] = t;
        a.set(i + 1, i, one);
        let v = a.col_at(i + 1, i, m);
        let wi = w.col_at(i + 1, i, m);
        hemv(one, a.sub(i + 1, i + 1, m, m), v, wi);
        let coef = w.col_at(0, i, i);
        let (below_a, below_w) = (a.sub(i + 1, 0, m, i), w.sub(i + 1, 0, m, i));
        gemv_v(Op::C, one, below_w, v, zero, coef);
        gemv_v(Op::N, -one, below_a, coef, one, wi);
        gemv_v(Op::C, one, below_a, v, zero, coef);
        gemv_v(Op::N, -one, below_w, coef, one, wi);
        scal_v(t, wi);
        finish_update(t, v, wi);
    }
}

/// Turns `w = tau * A * v` into the vector with which the reflection `I - tau * v * v^H`
/// changes `A` by `-(v * w^H + w * v^H)`.
fn finish_update<T: Scalar>(tau: T, v: Vct<'_, T>, w: Vct<'_, T>) {
    let alpha = -tau.mul_real(T::Real::HALF) * dotc(w, v);
    axpy_v(alpha, v, w);
}

/// The unblocked reduction (`xHETD2`).
pub(crate) fn hetd2<T: Scalar>(a: Mat<'_, T>, d: &mut [T::Real], e: &mut [T::Real], tau: &mut [T]) {
    let n = a.rows();
    if n == 0 {
        return;
    }
    let (zero, one) = (T::zero(), T::one());
    let mut long = Vec::new();
    let mut short = [zero; 2 * NB];
    let buf: &mut [T] = if n <= short.len() {
        &mut short
    } else {
        long.resize(n, zero);
        &mut long
    };
    for i in 0..n - 1 {
        let m = n - i - 1;
        let (beta, t) = larfg(a.at(i + 1, i), a.col_at(i + 2, i, m - 1));
        e[i] = beta;
        tau[i] = t;
        if t != zero {
            a.set(i + 1, i, one);
            let v = a.col_at(i + 1, i, m);
            let rest = a.sub(i + 1, i + 1, m, m);
            let w = Vct::new(&mut buf[..m]);
            hemv(t, rest, v, w);
            finish_update(t, v, w);
            her2_sub(v, w, rest);
        }
        a.set(i + 1, i, T::from_real(beta));
        d[i] = a.at(i, i).re();
        // xHETD2 also writes the real diagonal back to A. A reflector
        // with zero tau leaves the next diagonal untouched by HER2.
        if T::COMPLEX {
            a.set(i, i, T::from_real(d[i]));
        }
    }
    d[n - 1] = a.at(n - 1, n - 1).re();
    if T::COMPLEX {
        a.set(n - 1, n - 1, T::from_real(d[n - 1]));
    }
}
