//! Balancing and reduction to Hessenberg form, the first steps of the
//! nonsymmetric eigenvalue problem: `xGEBAL`, `xGEBAK`, `xGEHRD`, `xLAHR2`,
//! `xORGHR`/`xUNGHR`.

use super::householder::{NB, apply_block, larf, larfg, larfg_v, orgqr};
use crate::blas::gemv::gemv_v;
use crate::blas::level1::{axpy_v, iamax_v, nrm2_v, scal_real, scal_v, swap_v};
use crate::blas::level2::{Diag, Op, Uplo, trmv};
use crate::blas::level3::{Side, gemm_v, trmm_v};
use crate::scalar::{Real, Scalar, fmax, fmin, lit};
use crate::view::{Mat, Vct};
use rnp_math::Float;

/// What [`gebal`] did to a matrix.
pub(crate) struct Balance<R> {
    /// The matrix is upper triangular outside of rows and columns `lo..hi`.
    pub lo: usize,
    pub hi: usize,
    /// Scale factors of rows and columns `lo..hi`.
    pub(crate) scale: Vec<R>,
    /// For the others, the index each of them was exchanged with.
    pub(crate) swaps: Vec<usize>,
}

/// Balances a matrix: permutes it so that isolated eigenvalues come first or last,
/// then scales rows and columns by powers of two to make their norms similar
/// (`xGEBAL` with `JOB = 'B'`, in the version of LAPACK 3.12).
pub(crate) fn gebal<T: Scalar>(a: Mat<'_, T>) -> Balance<T::Real> {
    balance(a, true, true)
}

/// The permutation and scaling stages are separately selectable by xGEBAL.
pub(crate) fn balance<T: Scalar>(a: Mat<'_, T>, permute: bool, rescale: bool) -> Balance<T::Real> {
    let n = a.rows();
    let (zero, one, two) = (T::Real::ZERO, T::Real::ONE, T::Real::TWO);
    let mut swaps: Vec<usize> = (0..n).collect();
    let mut scale = vec![one; n];
    let (mut lo, mut hi) = (0, n);
    let zeros = |x: Vct<'_, T>, skip: usize| {
        (0..x.len()).all(|i| i == skip || (x.at(i).re() == zero && x.at(i).im() == zero))
    };
    // Exchanges index `i` with `j` in the active part.
    let exchange = |i: usize, j: usize, lo: usize, hi: usize| {
        if i != j {
            swap_v(a.col_at(0, i, hi), a.col_at(0, j, hi));
            swap_v(a.row_at(i, lo, n - lo), a.row_at(j, lo, n - lo));
        }
    };
    // Move rows that isolate an eigenvalue to the bottom.
    let mut again = permute && n > 0;
    while again {
        again = false;
        for i in (0..hi).rev() {
            if zeros(a.row_at(i, 0, hi), i) {
                swaps[hi - 1] = i;
                exchange(i, hi - 1, lo, hi);
                again = true;
                if hi == 1 {
                    return Balance {
                        lo: 0,
                        hi: 1,
                        scale,
                        swaps,
                    };
                }
                hi -= 1;
            }
        }
    }
    // Move columns that isolate an eigenvalue to the left.
    again = permute && n > 0;
    while again {
        again = false;
        // The range does not follow `lo`.
        let first = lo;
        for j in first..hi {
            if zeros(a.col_at(lo, j, hi - lo), j.wrapping_sub(lo)) {
                swaps[lo] = j;
                exchange(j, lo, lo, hi);
                again = true;
                lo += 1;
            }
        }
    }

    // Iterate until no row and column improves any more.
    let small1 = T::Real::SAFE_MIN / T::Real::PREC;
    let big1 = one / small1;
    let small2 = small1 * two;
    let big2 = one / small2;
    let max3 = |a, b, c| fmax(fmax(a, b), c);
    let min3 = |a, b, c| fmin(fmin(a, b), c);
    let mut again = rescale;
    while again {
        again = false;
        for i in lo..hi {
            let mut c = nrm2_v(a.col_at(lo, i, hi - lo));
            let mut r = nrm2_v(a.row_at(i, lo, hi - lo));
            let column = a.col_at(0, i, hi);
            let mut ca = column.at(iamax_v(column)).modulus();
            let row = a.row_at(i, lo, n - lo);
            let mut ra = row.at(iamax_v(row)).modulus();
            if c == zero || r == zero {
                continue;
            }
            if (c + ca + r + ra).is_nan() {
                return Balance {
                    lo,
                    hi,
                    scale,
                    swaps,
                };
            }
            let mut g = r / two;
            let mut f = one;
            let s = c + r;
            while c < g && max3(f, c, ca) < big2 && min3(r, g, ra) > small2 {
                f *= two;
                c *= two;
                ca *= two;
                r /= two;
                g /= two;
                ra /= two;
            }
            g = c / two;
            while g >= r && fmax(r, ra) < big2 && fmin(min3(f, c, g), ca) > small2 {
                f /= two;
                c /= two;
                g /= two;
                ca /= two;
                r *= two;
                ra *= two;
            }
            if c + r >= lit::<T::Real>(0.95) * s {
                continue;
            }
            if f < one && scale[i] < one && f * scale[i] <= small1 {
                continue;
            }
            if f > one && scale[i] > one && scale[i] >= big1 / f {
                continue;
            }
            scale[i] *= f;
            again = true;
            scal_real(one / f, row);
            scal_real(f, column);
        }
    }
    Balance {
        lo,
        hi,
        scale,
        swaps,
    }
}

impl<R: Real> Balance<R> {
    /// Transforms eigenvectors of the balanced matrix, the columns of `v`, to those
    /// of the original one (`xGEBAK` with `JOB = 'B'` and `SIDE = 'R'`).
    pub(crate) fn restore<T: Scalar<Real = R>>(&self, v: Mat<'_, T>) {
        if self.hi - self.lo > 1 {
            for j in 0..v.cols() {
                for i in self.lo..self.hi {
                    v.set(i, j, v.at(i, j).mul_real(self.scale[i]));
                }
            }
        }
        for i in (0..self.lo).rev().chain(self.hi..v.rows()) {
            let k = self.swaps[i];
            if k != i {
                swap_v(v.row(i), v.row(k));
            }
        }
    }
}

/// Order of the active part below which the unblocked algorithm is used.
pub(crate) const NX: usize = 96;

/// Reduces `A`, which is upper triangular outside of rows and columns `lo..hi`, to
/// upper Hessenberg form `H = Q^H * A * Q` (`xGEHRD`).
///
/// The vectors of the reflections that make up `Q` are left below the subdiagonal,
/// their factors in `tau[lo..hi - 1]`; the other elements of `tau`, which has one
/// for each column but the last, are set to zero.
pub(crate) fn gehrd<T: Scalar>(a: Mat<'_, T>, lo: usize, hi: usize, tau: &mut [T]) {
    let n = a.rows();
    assert!(a.cols() == n && hi <= n && tau.len() + 1 >= n);
    let (one, minus) = (T::one(), -T::one());
    tau.fill(T::zero());
    if hi < lo + 2 {
        return;
    }
    let mut i = lo;
    if hi - lo > NX {
        let mut buf = vec![T::zero(); (n + NB) * NB];
        let (y, t) = buf.split_at_mut(n * NB);
        let y = Mat::packed(&mut y[..hi * NB], hi, NB);
        let t = Mat::packed(t, NB, NB);
        while hi - i > NX {
            let below = hi - i - NB;
            lahr2(a.sub(0, i, hi, hi - i), i + 1, &mut tau[i..i + NB], t, y);
            // The update from the right, A -= Y * V^H.
            let corner = a.at(i + NB, i + NB - 1);
            a.set(i + NB, i + NB - 1, one);
            let v = a.sub(i + NB, i, below, NB);
            gemm_v(Op::N, Op::C, minus, y, v, one, a.sub(0, i + NB, hi, below));
            a.set(i + NB, i + NB - 1, corner);
            let top = y.sub(0, 0, i + 1, NB - 1);
            let v = a.sub(i + 1, i, NB - 1, NB - 1);
            trmm_v(Side::Right, Uplo::Lower, Op::C, Diag::Unit, v, top);
            for j in 0..NB - 1 {
                axpy_v(minus, top.col(j), a.col_at(0, i + 1 + j, i + 1));
            }
            // The update from the left.
            let v = a.sub(i + 1, i, hi - i - 1, NB);
            let rest = a.sub(i + 1, i + NB, hi - i - 1, n - i - NB);
            apply_block(Side::Left, Op::C, v, t, rest);
            i += NB;
        }
    }
    // The unblocked algorithm (xGEHD2).
    let mut work = vec![T::zero(); n];
    for i in i..hi - 1 {
        let below = hi - i - 1;
        let v = a.col_at(i + 1, i, below);
        tau[i] = larfg_v(v);
        larf(
            Side::Right,
            v,
            tau[i],
            a.sub(0, i + 1, hi, below),
            &mut work,
        );
        larf(
            Side::Left,
            v,
            tau[i].conj(),
            a.sub(i + 1, i + 1, below, n - i - 1),
            &mut work,
        );
    }
}

/// Reduces the first `y.cols()` columns of `A` so that elements below row `k` of the
/// first one, and so on, vanish, and returns the block reflector `T` and `Y = A * V *
/// T` (`xLAHR2`).
pub(crate) fn lahr2<T: Scalar>(
    a: Mat<'_, T>,
    k: usize,
    tau: &mut [T],
    t: Mat<'_, T>,
    y: Mat<'_, T>,
) {
    let (n, nb) = (a.rows(), y.cols());
    let (zero, one, minus) = (T::zero(), T::one(), -T::one());
    let mut w = [zero; NB];
    let w = Vct::new(&mut w);
    let mut beta = T::Real::ZERO;
    for j in 0..nb {
        if j > 0 {
            // Update column j: A -= Y * V^H.
            let column = a.col_at(k, j, n - k);
            let w = w.sub(0, j);
            for l in 0..j {
                w.set(l, a.at(k + j - 1, l).conj());
            }
            gemv_v(Op::N, minus, y.sub(k, 0, n - k, j), w, one, column);
            // Apply I - V * T^H * V^H from the left.
            let (v1, v2) = (a.sub(k, 0, j, j), a.sub(k + j, 0, n - k - j, j));
            let (b1, b2) = (column.sub(0, j), column.sub(j, n - k - j));
            w.copy_from(b1);
            trmv(Uplo::Lower, Op::C, Diag::Unit, v1, w);
            gemv_v(Op::C, one, v2, b2, one, w);
            trmv(Uplo::Upper, Op::C, Diag::NonUnit, t.sub(0, 0, j, j), w);
            gemv_v(Op::N, minus, v2, w, one, b2);
            trmv(Uplo::Lower, Op::N, Diag::Unit, v1, w);
            axpy_v(minus, w, b1);
            a.set(k + j - 1, j - 1, T::from_real(beta));
        }
        // Generate the reflection that annihilates the rest of the column.
        let v = a.col_at(k + j, j, n - k - j);
        (beta, tau[j]) = larfg(v.at(0), v.sub(1, v.len() - 1));
        v.set(0, one);
        // Column j of Y.
        let yj = y.col_at(k, j, n - k);
        gemv_v(Op::N, one, a.sub(k, j + 1, n - k, n - k - j), v, zero, yj);
        let tj = t.col_at(0, j, j);
        gemv_v(Op::C, one, a.sub(k + j, 0, n - k - j, j), v, zero, tj);
        gemv_v(Op::N, minus, y.sub(k, 0, n - k, j), tj, one, yj);
        scal_v(tau[j], yj);
        // Column j of T.
        scal_v(-tau[j], tj);
        trmv(Uplo::Upper, Op::N, Diag::NonUnit, t.sub(0, 0, j, j), tj);
        t.set(j, j, tau[j]);
    }
    a.set(k + nb - 1, nb - 1, T::from_real(beta));

    // The upper part of Y.
    let top = y.sub(0, 0, k, nb);
    top.copy_from(a.sub(0, 1, k, nb));
    trmm_v(
        Side::Right,
        Uplo::Lower,
        Op::N,
        Diag::Unit,
        a.sub(k, 0, nb, nb),
        top,
    );
    if n > k + nb {
        let rest = n - k - nb;
        gemm_v(
            Op::N,
            Op::N,
            one,
            a.sub(0, nb + 1, k, rest),
            a.sub(k + nb, 0, rest, nb),
            one,
            top,
        );
    }
    trmm_v(
        Side::Right,
        Uplo::Upper,
        Op::N,
        Diag::NonUnit,
        t.sub(0, 0, nb, nb),
        top,
    );
}

/// Stores in `q` the unitary matrix described by the result of [`gehrd`]
/// (`xORGHR`, `xUNGHR`).
pub(crate) fn orghr<T: Scalar>(a: Mat<'_, T>, lo: usize, hi: usize, tau: &[T], q: Mat<'_, T>) {
    q.fill(T::zero(), T::one());
    if hi >= lo + 2 {
        let order = hi - lo - 1;
        let part = q.sub(lo + 1, lo + 1, order, order);
        part.copy_from(a.sub(lo + 1, lo, order, order));
        orgqr(part, &tau[lo..hi - 1]);
    }
}
