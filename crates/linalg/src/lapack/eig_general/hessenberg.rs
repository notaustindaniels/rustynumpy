//! Reduction to Hessenberg form (`f2c_{s,d,c,z}_lapack.c`: `?gehd2`, `?lahr2`,
//! `?gehrd`, `?orghr`/`?unghr`, `?ormhr`/`?unmhr`).
//!
//! `ilo..ihi` is the range [`super::gebal`] returns; outside of it the matrix is upper
//! triangular already. There are `ihi - ilo - 1` reflectors: `Q = H(ilo) * .. *
//! H(ihi - 2)`, where the vector of `H(i)` is zero up to row `i`, 1 in row `i + 1`,
//! and below that stored in column `i`. `tau[i]` belongs to `H(i)`, and `tau` has
//! `n - 1` elements, zeros for the other columns.

use rustynumpy_math::blas::{BlasScalar, Diag, Mat, Side, Trans, Uplo};

use crate::lapack::householder::{Direct, StoreV, larf, larfb, larfg, orgqr, ormqr};
use crate::lapack::util::block;

fn check<T: Copy>(a: Mat<T>, ilo: usize, ihi: usize, tau: usize) {
    let n = a.order();
    assert!(ihi <= n && (ilo < ihi || n == 0), "no such rows: {ilo}..{ihi} of {n}");
    assert_eq!(tau, n.saturating_sub(1), "length of tau");
}

/// Reduce the rows and columns `ilo..ihi` of `a` to upper Hessenberg form
/// `Q^H * a * Q` without blocks.
///
/// The first `ilo` elements of `tau` and those from `ihi - 1` on are left as they are.
pub unsafe fn gehd2<T: BlasScalar>(
    a: Mat<T>,
    ilo: usize,
    ihi: usize,
    tau: &mut [T],
    work: &mut Vec<T>,
) {
    check(a, ilo, ihi, tau.len());
    for i in ilo..ihi.saturating_sub(1) {
        let len = ihi - i - 1;
        let x = a.col(i).sub(i + 1, len);
        let (beta, t) = larfg(x.at(0), x.from(1));
        tau[i] = t;
        x.set(0, T::ONE);
        larf(Side::Right, x, t, a.sub(0, i + 1, ihi, len), work);
        larf(Side::Left, x, t.conj(), a.from(i + 1, i + 1).sub(0, 0, len, a.cols() - i - 1), work);
        x.set(0, beta);
    }
}

/// Reduce the first `nb = tau.len()` columns of the `n` by `n - k + 1` matrix `a` so
/// that they are zero below row `k + i` in column `i`, where the reflectors are left.
///
/// Column 0 is where the reduction starts and `k >= 1` the first row the reflectors
/// change. The triangular factor `t` of the block reflector `H = I - V * T * V^H` and
/// `y = a * V * T` serve to update the rest of the matrix; `y` is `n` by `nb`. The
/// columns `1..nb` of `a` are only updated from row `k` on.
pub unsafe fn lahr2<T: BlasScalar>(k: usize, a: Mat<T>, tau: &mut [T], t: Mat<T>, y: Mat<T>) {
    let (n, nb) = (a.rows(), tau.len());
    let (zero, one) = (T::ZERO, T::ONE);
    if n <= 1 {
        return;
    }
    // The part the reflectors change.
    let (b, y2) = (a.from(k, 0), y.from(k, 0));
    let v = b.sub(0, 0, n - k, nb);
    let mut ei = zero;
    for i in 0..nb {
        let x = b.col(i);
        if i > 0 {
            // Column i of a - y * V^H.
            let row = v.row(i - 1).sub(0, i);
            row.conjugate();
            x.gemv(-one, y2.sub(0, 0, n - k, i), row, one);
            row.conjugate();
            // Apply (I - V * T^H * V^H) from the left; the last column of T is the
            // work space.
            let (v1, v2) = (v.sub(0, 0, i, i), v.sub(i, 0, n - k - i, i));
            let (x1, x2) = (x.sub(0, i), x.from(i));
            let w = t.col(nb - 1).sub(0, i);
            w.copy_from(x1);
            w.trmv(Uplo::Lower, Trans::ConjTrans, Diag::Unit, v1);
            w.gemv(one, v2.h(), x2, one);
            w.trmv(Uplo::Upper, Trans::ConjTrans, Diag::NonUnit, t.sub(0, 0, i, i));
            x2.gemv(-one, v2, w, one);
            w.trmv(Uplo::Lower, Trans::No, Diag::Unit, v1);
            x1.axpy(-one, w);
            b.set(i - 1, i - 1, ei);
        }
        let x = x.from(i);
        let (beta, taui) = larfg(x.at(0), x.from(1));
        (tau[i], ei) = (taui, beta);
        x.set(0, one);
        // Column i of y and t.
        let (yi, ti) = (y2.col(i), t.col(i).sub(0, i));
        yi.gemv(one, b.sub(0, i + 1, n - k, n - k - i), x, zero);
        ti.gemv(one, v.sub(i, 0, n - k - i, i).h(), x, zero);
        yi.gemv(-one, y2.sub(0, 0, n - k, i), ti, one);
        yi.scal(taui);
        ti.scal(-taui);
        ti.trmv(Uplo::Upper, Trans::No, Diag::NonUnit, t.sub(0, 0, i, i));
        t.set(i, i, taui);
    }
    b.set(nb - 1, nb - 1, ei);
    // The rows above.
    let y1 = y.sub(0, 0, k, nb);
    y1.copy_from(a.sub(0, 1, k, nb));
    y1.trmm(Side::Right, Uplo::Lower, Trans::No, Diag::Unit, one, v.sub(0, 0, nb, nb));
    if n > k + nb {
        let rest = n - k - nb;
        y1.gemm(one, a.sub(0, nb + 1, k, rest), v.sub(nb, 0, rest, nb), one);
    }
    y1.trmm(Side::Right, Uplo::Upper, Trans::No, Diag::NonUnit, one, t.sub(0, 0, nb, nb));
}

/// Reduce the rows and columns `ilo..ihi` of `a` to upper Hessenberg form
/// `Q^H * a * Q`.
pub unsafe fn gehrd<T: BlasScalar>(a: Mat<T>, ilo: usize, ihi: usize, tau: &mut [T]) {
    check(a, ilo, ihi, tau.len());
    let n = a.order();
    let (nb, nx) = (block::HRD, block::HRD_CROSSOVER);
    let one = T::ONE;
    tau[..ilo.min(n.saturating_sub(1))].fill(T::ZERO);
    if n > 0 {
        tau[ihi.max(1) - 1..].fill(T::ZERO);
    }
    let mut work = Vec::new();
    let mut i = ilo;
    if ihi - ilo > nx {
        let mut t = vec![T::ZERO; nb * nb];
        let mut y = vec![T::ZERO; n * nb];
        while i + 1 + nx < ihi {
            let ib = nb.min(ihi - i - 1);
            let t = Mat::from_slice(&mut t, ib, ib, nb);
            let y = Mat::from_slice(&mut y, ihi, ib, n);
            lahr2(i + 1, a.sub(0, i, ihi, ihi - i), &mut tau[i..i + ib], t, y);
            // From the right: a[..ihi, i + ib..ihi] -= y * V2^H.
            let v = a.sub(i + 1, i, ihi - i - 1, ib);
            let (corner, rest) = ((i + ib, i + ib - 1), ihi - i - ib);
            let ei = a.at(corner.0, corner.1);
            a.set(corner.0, corner.1, one);
            a.sub(0, i + ib, ihi, rest).gemm(-one, y, v.sub(ib - 1, 0, rest, ib).h(), one);
            a.set(corner.0, corner.1, ei);
            // The rows above in the panel itself.
            let top = y.sub(0, 0, i + 1, ib - 1);
            let v1 = v.sub(0, 0, ib - 1, ib - 1);
            top.trmm(Side::Right, Uplo::Lower, Trans::ConjTrans, Diag::Unit, one, v1);
            for j in 0..ib - 1 {
                a.col(i + j + 1).sub(0, i + 1).axpy(-one, top.col(j));
            }
            // From the left.
            let c = a.sub(i + 1, i + ib, ihi - i - 1, n - i - ib);
            let (direct, storev) = (Direct::Forward, StoreV::Columnwise);
            larfb(Side::Left, Trans::ConjTrans, direct, storev, v, t, c, &mut work);
            i += ib;
        }
    }
    gehd2(a, i, ihi, tau, &mut work);
}

/// Overwrite `a`, which holds the reflectors of [`gehrd`] below its subdiagonal,
/// with the `n` by `n` matrix `Q`. The upper triangle is not read.
pub unsafe fn orghr<T: BlasScalar>(a: Mat<T>, ilo: usize, ihi: usize, tau: &[T]) {
    check(a, ilo, ihi, tau.len());
    let n = a.order();
    if n == 0 {
        return;
    }
    // Move the vectors to the right by one column.
    for j in (ilo + 1..ihi).rev() {
        a.col(j).sub(0, j).fill(T::ZERO);
        for i in j + 1..ihi {
            a.set(i, j, a.at(i, j - 1));
        }
        a.col(j).from(ihi).fill(T::ZERO);
    }
    for j in (0..=ilo).chain(ihi..n) {
        a.col(j).fill(T::ZERO);
        a.set(j, j, T::ONE);
    }
    let k = ihi - ilo - 1;
    if k > 0 {
        orgqr(a.sub(ilo + 1, ilo + 1, k, k), &tau[ilo..ilo + k]);
    }
}

/// Multiply `c` by the `Q` of [`gehrd`]: `Q * c`, `Q^H * c` (`Side::Left`), `c * Q` or
/// `c * Q^H`. `a` holds the reflectors.
pub unsafe fn ormhr<T: BlasScalar>(
    side: Side,
    trans: Trans,
    ilo: usize,
    ihi: usize,
    a: Mat<T>,
    tau: &[T],
    c: Mat<T>,
) {
    check(a, ilo, ihi, tau.len());
    let k = ihi.saturating_sub(ilo + 1);
    if c.is_empty() || k == 0 {
        return;
    }
    let c = match side {
        Side::Left => c.sub(ilo + 1, 0, k, c.cols()),
        Side::Right => c.sub(0, ilo + 1, c.rows(), k),
    };
    ormqr(side, trans, a.sub(ilo + 1, ilo, k, k), &tau[ilo..ilo + k], c);
}
