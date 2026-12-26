//! Eigenvectors of real matrices (`f2c_{s,d}_lapack.c`: parts of `?trevc` and `?geev`).

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Vector};

use super::small::laln2;
use crate::lapack::util::{lapy2, lartg, prec, safmin};

fn max<R: RealScalar>(a: R, b: R) -> R {
    RealScalar::max(a, b)
}

/// Order of the diagonal block that begins at `j`.
pub(super) unsafe fn block_order<R: RealScalar>(t: Mat<R>, j: usize) -> usize {
    if j + 1 < t.order() && t.at(j + 1, j) != R::ZERO { 2 } else { 1 }
}

/// What is needed to solve systems with `t - lambda`.
struct Shifted<R: RealScalar> {
    t: Mat<R>,
    wr: R,
    /// Zero for a real eigenvalue.
    wi: R,
    smin: R,
    bignum: R,
    complex: bool,
}

impl<R: RealScalar> Shifted<R> {
    /// For the eigenvalue at `ki`.
    unsafe fn new(t: Mat<R>, ki: usize, complex: bool) -> Self {
        let ulp = prec::<R>();
        let smlnum = safmin::<R>() * (R::from_usize(t.order()) / ulp);
        let wr = t.at(ki, ki);
        let wi = if complex {
            t.at(ki, ki + 1).abs().sqrt() * t.at(ki + 1, ki).abs().sqrt()
        } else {
            R::ZERO
        };
        let smin = max(ulp * (wr.abs() + wi.abs()), smlnum);
        Shifted { t, wr, wi, smin, bignum: (R::ONE - ulp) / smlnum, complex }
    }

    /// Solve with the block of the order `na` at `j` and the right-hand side in `x`:
    /// `(solution, scale, xnorm)`.
    unsafe fn solve(&self, trans: bool, j: usize, na: usize, x: Mat<R>) -> ([[R; 2]; 2], R, R) {
        let t = self.t.sub(j, j, na, na);
        let mut a = [R::ZERO; 4];
        a[0] = t.at(0, 0);
        if na == 2 {
            a = [t.at(0, 0), t.at(1, 0), t.at(0, 1), t.at(1, 1)];
        }
        let mut b = [[R::ZERO; 2]; 2];
        for (p, column) in b.iter_mut().enumerate().take(x.cols()) {
            for (i, v) in column.iter_mut().enumerate().take(na) {
                *v = x.at(j + i, p);
            }
        }
        // The transposed system belongs to the conjugate eigenvalue.
        let wi = if trans { -self.wi } else { self.wi };
        let s = laln2(trans && na == 2, na, self.complex, self.smin, a, b, self.wr, wi);
        (s.x, s.scale, s.xnorm)
    }
}

unsafe fn scale_all<R: RealScalar>(x: Mat<R>, by: R) {
    if by != R::ONE {
        for p in 0..x.cols() {
            x.col(p).scal(by);
        }
    }
}

/// [`super::EigScalar::solve_right`]
pub(super) unsafe fn solve_right<R: RealScalar>(t: Mat<R>, ki: usize, norms: &mut [R], x: Mat<R>) {
    let one = R::ONE;
    let complex = x.cols() == 2;
    let shifted = Shifted::new(t, ki, complex);
    // The part of the solution for the block itself, and the right-hand side.
    if complex {
        let (upper, lower) = (t.at(ki, ki + 1), t.at(ki + 1, ki));
        let (re, im) = if upper.abs() >= lower.abs() {
            (one, shifted.wi / upper)
        } else {
            (-shifted.wi / lower, one)
        };
        x.set(ki, 0, re);
        x.set(ki + 1, 1, im);
        for k in 0..ki {
            x.set(k, 0, -re * t.at(k, ki));
            x.set(k, 1, -im * t.at(k, ki + 1));
        }
    } else {
        x.set(ki, 0, one);
        for k in 0..ki {
            x.set(k, 0, -t.at(k, ki));
        }
    }
    let used = x.sub(0, 0, ki + x.cols(), x.cols());
    let mut end = ki;
    while end > 0 {
        let na = if end > 1 && t.at(end - 1, end - 2) != R::ZERO { 2 } else { 1 };
        let j = end - na;
        let (mut y, mut scale, xnorm) = shifted.solve(false, j, na, x);
        // Avoid overflow when the right-hand side is updated.
        if xnorm > one {
            let beta = norms[j..end].iter().fold(R::ZERO, |m, &v| max(m, v));
            if beta > shifted.bignum / xnorm {
                y = y.map(|c| c.map(|v| v / xnorm));
                scale /= xnorm;
            }
        }
        scale_all(used, scale);
        for (p, y) in y.iter().enumerate().take(x.cols()) {
            for (i, &v) in y.iter().enumerate().take(na) {
                x.set(j + i, p, v);
                x.col(p).sub(0, j).axpy(-v, t.col(j + i).sub(0, j));
            }
        }
        end = j;
    }
}

/// [`super::EigScalar::solve_left`]
pub(super) unsafe fn solve_left<R: RealScalar>(t: Mat<R>, ki: usize, norms: &mut [R], x: Mat<R>) {
    let one = R::ONE;
    let n = t.order();
    let complex = x.cols() == 2;
    let shifted = Shifted::new(t, ki, complex);
    let first = ki + x.cols();
    // The part of the solution for the block itself, and the right-hand side.
    if complex {
        let (upper, lower) = (t.at(ki, ki + 1), t.at(ki + 1, ki));
        let (re, im) = if upper.abs() >= lower.abs() {
            (shifted.wi / upper, one)
        } else {
            (one, -shifted.wi / lower)
        };
        x.set(ki, 0, re);
        x.set(ki + 1, 1, im);
        for k in first..n {
            x.set(k, 0, -re * t.at(ki, k));
            x.set(k, 1, -im * t.at(ki + 1, k));
        }
    } else {
        x.set(ki, 0, one);
        for k in first..n {
            x.set(k, 0, -t.at(ki, k));
        }
    }
    let used = x.from(ki, 0);
    // Bound of the solution so far.
    let mut vmax = one;
    let mut j = first;
    while j < n {
        let na = block_order(t, j);
        let beta = norms[j..j + na].iter().fold(R::ZERO, |m, &v| max(m, v));
        if beta > shifted.bignum / vmax {
            scale_all(used, one / vmax);
            vmax = one;
        }
        for i in j..j + na {
            for p in 0..x.cols() {
                let dot = t.col(i).sub(first, j - first).dotu(x.col(p).sub(first, j - first));
                x.set(i, p, x.at(i, p) - dot);
            }
        }
        let (y, scale, _) = shifted.solve(true, j, na, x);
        scale_all(used, scale);
        for (p, y) in y.iter().enumerate().take(x.cols()) {
            for (i, &v) in y.iter().enumerate().take(na) {
                x.set(j + i, p, v);
                vmax = max(v.abs(), vmax);
            }
        }
        j += na;
    }
}

/// [`super::EigScalar::normalize`]
pub(super) unsafe fn normalize<R: RealScalar, C: BlasScalar<Real = R>>(w: &[C], v: Mat<R>) {
    let mut sizes = vec![R::ZERO; v.rows()];
    let mut i = 0;
    while i < v.cols() {
        let x = v.col(i);
        if w[i].imag() == R::ZERO {
            x.scal(R::ONE / x.nrm2());
            i += 1;
            continue;
        }
        let y = v.col(i + 1);
        let factor = R::ONE / lapy2(x.nrm2(), y.nrm2());
        x.scal(factor);
        y.scal(factor);
        for (k, size) in sizes.iter_mut().enumerate() {
            *size = x.at(k) * x.at(k) + y.at(k) * y.at(k);
        }
        // Multiply by a number of modulus one, which rotates the two parts.
        let k = Vector::from_slice(&mut sizes).iamax();
        let (cs, sn, _) = lartg(x.at(k), y.at(k));
        x.rot(y, cs, sn);
        y.set(k, R::ZERO);
        i += 2;
    }
}
