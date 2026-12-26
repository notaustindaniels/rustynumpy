//! Reordering of Schur forms (`f2c_{s,d,c,z}_lapack.c`: `?laexc`, `?trexc`).

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Side, Vector};

use super::small::{lanv2, lasy2};
use crate::lapack::householder::{larfg, larfx};
use crate::lapack::util::{Norm, lange, lartg, prec, real, rot, safmin};

/// Exchange neighbouring diagonal blocks of the orders `n1` and `n2`, 0, 1 or 2, which
/// start at `j1`, in a real Schur form `t`, and multiply `q` by the transformation from the
/// right.
///
/// Returns 1 without changing anything if the eigenvalues are so close that the
/// result would be too inaccurate, otherwise 0. Blocks of order 2 have the form of
/// [`lanv2`] before and afterwards.
pub unsafe fn laexc<R: RealScalar>(
    t: Mat<R>,
    q: Option<Mat<R>>,
    j1: usize,
    n1: usize,
    n2: usize,
) -> usize {
    let n = t.order();
    if n1 == 0 || n2 == 0 || j1 + n1 >= n {
        return 0;
    }
    let (j2, j3, j4) = (j1 + 1, j1 + 2, j1 + 3);
    if n1 == 1 && n2 == 1 {
        let (t11, t22) = (t.at(j1, j1), t.at(j2, j2));
        let (cs, sn, _) = lartg(t.at(j1, j2), t22 - t11);
        rotate(t, q, j1, cs, sn);
        t.set(j1, j1, t22);
        t.set(j2, j2, t11);
        return 0;
    }
    let (zero, one) = (R::ZERO, R::ONE);
    // Try it on a copy first.
    let nd = n1 + n2;
    let mut d = [zero; 16];
    let d = Mat::from_slice(&mut d, 4, 4, 4);
    d.sub(0, 0, nd, nd).copy_from(t.sub(j1, j1, nd, nd));
    let dnorm = lange(Norm::Max, d.sub(0, 0, nd, nd));
    let eps = prec::<R>();
    let threshold = RealScalar::max(real::<R>(10.0) * eps * dnorm, safmin::<R>() / eps);
    // Solve T11 * X - X * T22 = scale * T12.
    let block = |i: usize, j: usize, rows: usize, cols: usize| {
        let mut out = [[zero; 2]; 2];
        for (p, row) in out.iter_mut().enumerate().take(rows) {
            for (r, v) in row.iter_mut().enumerate().take(cols) {
                *v = d.at(i + p, j + r);
            }
        }
        out
    };
    let (x, scale, ..) =
        lasy2(n1, n2, block(0, 0, n1, n1), block(n1, n1, n2, n2), block(0, n1, n1, n2));
    let mut work = Vec::new();
    // Apply a reflector to three rows and columns of a matrix and to columns of `q`.
    let apply = |m: Mat<R>, j: usize, u: Vector<R>, tau: R, work: &mut Vec<R>| {
        larfx(Side::Left, u, tau, m.sub(j, 0, 3, m.cols()), work);
        larfx(Side::Right, u, tau, m.sub(0, j, m.rows(), 3), work);
    };
    let apply_t = |j: usize, u: Vector<R>, tau: R, work: &mut Vec<R>| {
        // The rows below the blocks and the columns before them are zero.
        larfx(Side::Left, u, tau, t.sub(j, j1, 3, n - j1), work);
        larfx(Side::Right, u, tau, t.sub(0, j, j1 + nd, 3), work);
        if let Some(q) = q {
            larfx(Side::Right, u, tau, q.sub(0, j, q.rows(), 3), work);
        }
    };
    let square = d.sub(0, 0, nd, nd);
    let too_large = |values: &[R]| values.iter().any(|v| v.abs() > threshold);
    if n1 == 1 {
        // The reflector has [scale, x11, x12] * H = [0, 0, *].
        let mut u = [scale, x[0][0], x[0][1]];
        let u = Vector::from_slice(&mut u);
        let (_, tau) = larfg(u.at(2), u.sub(0, 2));
        u.set(2, one);
        let t11 = t.at(j1, j1);
        apply(square, 0, u, tau, &mut work);
        if too_large(&[d.at(2, 0), d.at(2, 1), d.at(2, 2) - t11]) {
            return 1;
        }
        apply_t(j1, u, tau, &mut work);
        t.set(j3, j1, zero);
        t.set(j3, j2, zero);
        t.set(j3, j3, t11);
    } else if n2 == 1 {
        // The reflector has H * [-x11; -x21; scale] = [*; 0; 0].
        let mut u = [-x[0][0], -x[1][0], scale];
        let u = Vector::from_slice(&mut u);
        let (_, tau) = larfg(u.at(0), u.from(1));
        u.set(0, one);
        let t33 = t.at(j3, j3);
        apply(square, 0, u, tau, &mut work);
        if too_large(&[d.at(1, 0), d.at(2, 0), d.at(0, 0) - t33]) {
            return 1;
        }
        apply_t(j1, u, tau, &mut work);
        t.set(j1, j1, t33);
        t.set(j2, j1, zero);
        t.set(j3, j1, zero);
    } else {
        // H(2) * H(1) * [-X; scale * I] is upper triangular.
        let mut u1 = [-x[0][0], -x[1][0], scale];
        let u1 = Vector::from_slice(&mut u1);
        let (_, tau1) = larfg(u1.at(0), u1.from(1));
        u1.set(0, one);
        let temp = -tau1 * (x[0][1] + u1.at(1) * x[1][1]);
        let mut u2 = [-temp * u1.at(1) - x[1][1], -temp * u1.at(2), scale];
        let u2 = Vector::from_slice(&mut u2);
        let (_, tau2) = larfg(u2.at(0), u2.from(1));
        u2.set(0, one);
        apply(square, 0, u1, tau1, &mut work);
        apply(square, 1, u2, tau2, &mut work);
        if too_large(&[d.at(2, 0), d.at(2, 1), d.at(3, 0), d.at(3, 1)]) {
            return 1;
        }
        apply_t(j1, u1, tau1, &mut work);
        apply_t(j2, u2, tau2, &mut work);
        for (i, j) in [(j3, j1), (j3, j2), (j4, j1), (j4, j2)] {
            t.set(i, j, zero);
        }
    }
    if n2 == 2 {
        standardize(t, q, j1);
    }
    if n1 == 2 {
        standardize(t, q, j1 + n2);
    }
    0
}

/// Rotate the rows and columns `j` and `j + 1` of `t` outside of their diagonal block,
/// and the columns of `q`.
unsafe fn rotate<T: BlasScalar>(t: Mat<T>, q: Option<Mat<T>>, j: usize, cs: T::Real, sn: T) {
    rot(t.row(j).from(j + 2), t.row(j + 1).from(j + 2), cs, sn);
    rot(t.col(j).sub(0, j), t.col(j + 1).sub(0, j), cs, sn.conj());
    if let Some(q) = q {
        rot(q.col(j), q.col(j + 1), cs, sn.conj());
    }
}

/// Give the diagonal block of order 2 at `j` the form of [`lanv2`].
unsafe fn standardize<R: RealScalar>(t: Mat<R>, q: Option<Mat<R>>, j: usize) {
    let k = j + 1;
    let s = lanv2(t.at(j, j), t.at(j, k), t.at(k, j), t.at(k, k));
    t.set(j, j, s.t[0][0]);
    t.set(j, k, s.t[0][1]);
    t.set(k, j, s.t[1][0]);
    t.set(k, k, s.t[1][1]);
    rotate(t, q, j, s.cs, s.sn);
}

/// [`super::trexc`] for real types.
pub(super) unsafe fn trexc_real<R: RealScalar>(
    t: Mat<R>,
    q: Option<Mat<R>>,
    ifst: usize,
    ilst: usize,
) -> (usize, usize, usize) {
    let n = t.order();
    let (mut ifst, mut ilst) = (ifst, ilst);
    if n <= 1 {
        return (ifst, ilst, 0);
    }
    assert!(ifst < n && ilst < n, "trexc: no such rows");
    // Whether a block of order 2 begins at `i`.
    let pair = |i: usize| i + 1 < n && t.at(i + 1, i) != R::ZERO;
    if ifst > 0 && pair(ifst - 1) {
        ifst -= 1;
    }
    let nbf = if pair(ifst) { 2 } else { 1 };
    if ilst > 0 && pair(ilst - 1) {
        ilst -= 1;
    }
    let nbl = if pair(ilst) { 2 } else { 1 };
    if ifst == ilst {
        return (ifst, ilst, 0);
    }
    let mut here = ifst;
    // A block of order 2 may fall apart on the way; the two of order 1 are then
    // moved one after the other.
    let mut split = false;
    if ifst < ilst {
        if nbf == 2 && nbl == 1 {
            ilst -= 1;
        }
        if nbf == 1 && nbl == 2 {
            ilst += 1;
        }
        while here < ilst {
            if !split {
                let next = if pair(here + nbf) { 2 } else { 1 };
                if laexc(t, q, here, nbf, next) != 0 {
                    return (ifst, here, 1);
                }
                here += next;
                split = nbf == 2 && !pair(here);
                continue;
            }
            let next = if pair(here + 2) { 2 } else { 1 };
            if laexc(t, q, here + 1, 1, next) != 0 {
                return (ifst, here, 1);
            }
            if next == 1 {
                laexc(t, q, here, 1, 1);
                here += 1;
            } else if pair(here + 1) {
                if laexc(t, q, here, 1, 2) != 0 {
                    return (ifst, here, 1);
                }
                here += 2;
            } else {
                // The block of order 2 that was passed fell apart.
                laexc(t, q, here, 1, 1);
                laexc(t, q, here + 1, 1, 1);
                here += 2;
            }
        }
    } else {
        while here > ilst {
            let next = if here >= 2 && pair(here - 2) { 2 } else { 1 };
            if !split {
                if laexc(t, q, here - next, next, nbf) != 0 {
                    return (ifst, here, 1);
                }
                here -= next;
                split = nbf == 2 && !pair(here);
                continue;
            }
            if laexc(t, q, here - next, next, 1) != 0 {
                return (ifst, here, 1);
            }
            if next == 1 {
                laexc(t, q, here, 1, 1);
                here -= 1;
            } else if pair(here - 1) {
                if laexc(t, q, here - 1, 2, 1) != 0 {
                    return (ifst, here, 1);
                }
                here -= 2;
            } else {
                laexc(t, q, here, 1, 1);
                laexc(t, q, here - 1, 1, 1);
                here -= 2;
            }
        }
    }
    (ifst, here, 0)
}

/// [`super::trexc`] for complex types.
pub(super) unsafe fn trexc_complex<T: BlasScalar>(
    t: Mat<T>,
    q: Option<Mat<T>>,
    ifst: usize,
    ilst: usize,
) -> (usize, usize, usize) {
    let n = t.order();
    if n <= 1 || ifst == ilst {
        return (ifst, ilst, 0);
    }
    assert!(ifst < n && ilst < n, "trexc: no such rows");
    let exchange = |k: usize| {
        let (t11, t22) = (t.at(k, k), t.at(k + 1, k + 1));
        let (cs, sn, _) = lartg(t.at(k, k + 1), t22 - t11);
        rotate(t, q, k, cs, sn);
        t.set(k, k, t22);
        t.set(k + 1, k + 1, t11);
    };
    if ifst < ilst {
        (ifst..ilst).for_each(exchange);
    } else {
        (ilst..ifst).rev().for_each(exchange);
    }
    (ifst, ilst, 0)
}
