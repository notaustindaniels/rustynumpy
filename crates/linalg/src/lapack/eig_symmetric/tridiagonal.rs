//! Reduction of symmetric and Hermitian matrices to tridiagonal form
//! (`f2c_{s,d,c,z}_lapack.c`: `?sytd2`/`?hetd2`, `?latrd`, `?sytrd`/`?hetrd`,
//! `?ormtr`/`?unmtr`).
//!
//! The reduction is `Q^H * A * Q = T` with `Q` a product of `n - 1` reflectors. With
//! the lower triangle it eliminates the columns from the first to the last, and
//! `v(i)` is in column `i` below the subdiagonal; with the upper triangle from the last
//! to the first, and `v(i)` is in column `i + 1` above the superdiagonal. Both cases
//! share their code: they differ only in which rows and columns are left to do.

use std::ops::Range;

use rustynumpy_math::blas::{self, BlasScalar, Mat, Side, Trans, Uplo, Vector};

use crate::lapack::householder::{larfg, ormql, ormqr};
use crate::lapack::util::{block, real};

/// The block of `a` with these rows and columns.
fn part<T: Copy>(a: Mat<T>, rows: &Range<usize>, cols: &Range<usize>) -> Mat<T> {
    a.sub(rows.start, cols.start, rows.len(), cols.len())
}

/// Position of `alpha` in a vector that [`larfg`] shall reduce to its first
/// (`Lower`) or last element (`Upper`), and the other elements.
fn split_alpha<T: Copy>(uplo: Uplo, x: Vector<T>) -> (usize, Vector<T>) {
    match uplo {
        Uplo::Lower => (0, x.from(1)),
        Uplo::Upper => (x.len() - 1, x.sub(0, x.len() - 1)),
    }
}

/// Complete `y = A * v` to the vector `w` of the update
/// `H^H * A * H = A - v * w^H - w * v^H`: `w = tau * y - tau / 2 * (tau * y)^H * v * v`.
unsafe fn finish_update_vector<T: BlasScalar>(y: Vector<T>, tau: T, v: Vector<T>) {
    y.scal(tau);
    let alpha = tau.scale(real(-0.5)) * y.dotc(v);
    y.axpy(alpha, v);
}

/// Reduce the Hermitian (or real symmetric) matrix `a`, of which only the triangle
/// `uplo` is used, to tridiagonal form without blocks.
///
/// `d` receives the diagonal and `e` (`n - 1` elements) the other diagonal, which are
/// also left in `a`. The rest of the triangle holds the reflectors, with the factors
/// `tau` (`n - 1`). The elements of `e` are real for complex types, too.
pub unsafe fn sytd2<T: BlasScalar>(
    uplo: Uplo,
    a: Mat<T>,
    d: &mut [T::Real],
    e: &mut [T::Real],
    tau: &mut [T],
) {
    let n = a.order();
    assert!(d.len() == n && e.len() == n.max(1) - 1 && tau.len() == e.len(), "sytd2: lengths");
    if n == 0 {
        return;
    }
    let make_real = |i: usize| a.set(i, i, T::from_real(a.at(i, i).real()));
    let mut w = vec![T::ZERO; n];
    let mut step = |i: usize| {
        // Eliminate column `j`, with rows `rest` left.
        let (j, rest) = match uplo {
            Uplo::Lower => (i, i + 1..n),
            Uplo::Upper => (i + 1, 0..i + 1),
        };
        let v = a.col(j).sub(rest.start, rest.len());
        let (first, x) = split_alpha(uplo, v);
        let (beta, t) = larfg(v.at(first), x);
        e[i] = beta.real();
        let trailing = part(a, &rest, &rest);
        if t != T::ZERO {
            v.set(first, T::ONE);
            let w = Vector::from_slice(&mut w[..rest.len()]);
            w.hemv(uplo, T::ONE, trailing, v, T::ZERO);
            finish_update_vector(w, t, v);
            // In this order the rounding errors are those of OpenBLAS. For small matrices of
            // small integers they decide the signs of eigenvectors, because elements that would
            // be zero have the sign of a rounding error.
            trailing.her2(uplo, -T::ONE, w, v);
        } else {
            make_real(if uplo == Uplo::Lower { i + 1 } else { i });
        }
        v.set(first, beta);
        d[j] = a.at(j, j).real();
        tau[i] = t;
    };
    match uplo {
        Uplo::Lower => {
            make_real(0);
            (0..n - 1).for_each(&mut step);
            d[n - 1] = a.at(n - 1, n - 1).real();
        }
        Uplo::Upper => {
            make_real(n - 1);
            (0..n - 1).rev().for_each(&mut step);
            d[0] = a.at(0, 0).real();
        }
    }
}

/// Reduce the first (`Lower`) or last (`Upper`) `nb` columns of `a` to tridiagonal
/// form, where `nb` is the number of columns of `w`, and return in `w` what
/// [`sytrd`] needs for the update of the others:
/// `A = A - V * W^H - W * V^H`.
///
/// `e` and `tau` have `n - 1` elements, of which those of the reduced columns are
/// written. In place of `e`, `a` contains ones, because `V` does.
pub unsafe fn latrd<T: BlasScalar>(
    uplo: Uplo,
    a: Mat<T>,
    e: &mut [T::Real],
    tau: &mut [T],
    w: Mat<T>,
) {
    let (n, nb) = (a.order(), w.cols());
    assert!(w.rows() == n && nb <= n, "latrd: size of w");
    assert!(e.len() == n.max(1) - 1 && tau.len() == e.len(), "latrd: lengths");
    let (one, zero) = (T::ONE, T::ZERO);
    let mut products = vec![zero; nb];
    let mut step = |i: usize, iw: usize| {
        // The rows left after this step, the same with row `i`, and the columns done
        // before in `a` and `w`.
        let (rest, with_diagonal, done, done_w) = match uplo {
            Uplo::Lower => (i + 1..n, i..n, 0..i, 0..iw),
            Uplo::Upper => (0..i, 0..i + 1, i + 1..n, iw + 1..nb),
        };
        let make_real = || a.set(i, i, T::from_real(a.at(i, i).real()));
        if uplo == Uplo::Lower || !done.is_empty() {
            make_real();
        }
        if !done.is_empty() {
            // Update column i of A.
            let col = a.col(i).sub(with_diagonal.start, with_diagonal.len());
            let (v_row, w_row) =
                (a.row(i).sub(done.start, done.len()), w.row(i).sub(done_w.start, done_w.len()));
            subtract_product(col, part(a, &with_diagonal, &done), w_row);
            subtract_product(col, part(w, &with_diagonal, &done_w), v_row);
            make_real();
        }
        if rest.is_empty() {
            return;
        }
        let v = a.col(i).sub(rest.start, rest.len());
        let (first, x) = split_alpha(uplo, v);
        let (beta, t) = larfg(v.at(first), x);
        let k = if uplo == Uplo::Lower { i } else { i - 1 };
        e[k] = beta.real();
        tau[k] = t;
        v.set(first, one);
        // Column of W.
        let y = w.col(iw).sub(rest.start, rest.len());
        y.hemv(uplo, one, part(a, &rest, &rest), v, zero);
        if !done.is_empty() {
            let (v_done, w_done) = (part(a, &rest, &done), part(w, &rest, &done_w));
            let products = Vector::from_slice(&mut products[..done.len()]);
            products.gemv(one, w_done.h(), v, zero);
            y.gemv(-one, v_done, products, one);
            products.gemv(one, v_done.h(), v, zero);
            y.gemv(-one, w_done, products, one);
        }
        finish_update_vector(y, t, v);
    };
    match uplo {
        Uplo::Lower => (0..nb).for_each(|i| step(i, i)),
        Uplo::Upper => (0..nb).rev().for_each(|iw| step(n - nb + iw, iw)),
    }
}

/// `y = y - a * conj(x)`
unsafe fn subtract_product<T: BlasScalar>(y: Vector<T>, a: Mat<T>, x: Vector<T>) {
    blas::gemv_conj(
        false,
        a.rows(),
        a.cols(),
        -T::ONE,
        a.ptr(),
        a.rs(),
        a.cs(),
        true,
        x.ptr(),
        x.inc(),
        T::ONE,
        y.ptr(),
        y.inc(),
    )
}

/// Reduce the Hermitian (or real symmetric) matrix `a` to tridiagonal form; see
/// [`sytd2`] for arguments and results.
pub unsafe fn sytrd<T: BlasScalar>(
    uplo: Uplo,
    a: Mat<T>,
    d: &mut [T::Real],
    e: &mut [T::Real],
    tau: &mut [T],
) {
    let n = a.order();
    assert!(d.len() == n && e.len() == n.max(1) - 1 && tau.len() == e.len(), "sytrd: lengths");
    let (nb, nx) = (block::TRD, block::TRD_CROSSOVER);
    if n <= nb.max(nx) {
        return sytd2(uplo, a, d, e, tau);
    }
    let mut work = vec![T::ZERO; n * nb];
    // Columns left to the unblocked code.
    let kk = n - (n - nx).div_ceil(nb) * nb;
    for left in (kk + nb..=n).rev().step_by(nb) {
        // The part of the matrix that is not reduced yet, and its reduced columns,
        // seen from the start of that part.
        let start = if uplo == Uplo::Lower { n - left } else { 0 };
        let a = a.sub(start, start, left, left);
        let w = Mat::from_slice(&mut work, left, nb, left);
        let inner = start..start + left - 1;
        latrd(uplo, a, &mut e[inner.clone()], &mut tau[inner], w);
        let (rest, columns) = match uplo {
            Uplo::Lower => (nb..left, 0..nb),
            Uplo::Upper => (0..left - nb, left - nb..left),
        };
        let (v, w) = (part(a, &rest, &columns), part(w, &rest, &(0..nb)));
        part(a, &rest, &rest).her2k(uplo, Trans::No, -T::ONE, v, w, T::Real::ONE);
        // Put the elements of T where the ones of V were.
        for j in columns {
            let (i, k) = if uplo == Uplo::Lower { (j + 1, j) } else { (j - 1, j - 1) };
            a.set(i, j, T::from_real(e[start + k]));
            d[start + j] = a.at(j, j).real();
        }
    }
    let rest = if uplo == Uplo::Lower { n - kk..n } else { 0..kk };
    let inner = rest.start..rest.end - 1;
    sytd2(uplo, part(a, &rest, &rest), &mut d[rest], &mut e[inner.clone()], &mut tau[inner]);
}

/// Multiply `c` by the `Q` of [`sytrd`]: `Q * c`, `Q^H * c` (`Side::Left`), `c * Q` or
/// `c * Q^H`, where `Q^H * A * Q` is tridiagonal. `a`, `tau` and `uplo` are those of
/// [`sytrd`].
pub unsafe fn ormtr<T: BlasScalar>(
    side: Side,
    uplo: Uplo,
    trans: Trans,
    a: Mat<T>,
    tau: &[T],
    c: Mat<T>,
) {
    let nq = a.order();
    let (m, n) = (c.rows(), c.cols());
    assert_eq!(nq, if side == Side::Left { m } else { n }, "ormtr: sizes do not fit together");
    if nq <= 1 {
        return;
    }
    let tau = &tau[..nq - 1];
    match uplo {
        // Q = H(n-2) * .. * H(0), which leaves the last row alone.
        Uplo::Upper => {
            let c = if side == Side::Left { c.sub(0, 0, m - 1, n) } else { c.sub(0, 0, m, n - 1) };
            ormql(side, trans, a.sub(0, 1, nq - 1, nq - 1), tau, c)
        }
        // Q = H(0) * .. * H(n-2), which leaves the first row alone.
        Uplo::Lower => {
            let c = if side == Side::Left { c.from(1, 0) } else { c.from(0, 1) };
            ormqr(side, trans, a.sub(1, 0, nq - 1, nq - 1), tau, c)
        }
    }
}
