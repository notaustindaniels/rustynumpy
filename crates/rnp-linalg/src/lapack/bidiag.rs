//! Reduction of a general matrix to real bidiagonal form: `xGEBRD`, `xLABRD`,
//! `xGEBD2`.
//!
//! Only matrices with at least as many rows as columns are handled. For the others
//! LAPACK reduces to lower bidiagonal form, which amounts to the same operations on
//! the adjoint matrix, reflection for reflection.

use super::householder::{NB, copy_transposed, larf, larfg, ormqr};
use crate::blas::gemv::gemv_v;
use crate::blas::level1::scal_v;
use crate::blas::level2::Op;
use crate::blas::level3::{Side, gemm_v};
use crate::scalar::Scalar;
use crate::view::{Mat, Vct};

/// Order below which the unblocked algorithm is used.
pub(crate) const NX: usize = 48;

/// The factors of the reflections that reduced a matrix to bidiagonal form.
pub(crate) struct Reflections<T> {
    /// For those from the left.
    pub tauq: Vec<T>,
    /// For those from the right.
    pub taup: Vec<T>,
}

/// Reduces `A`, which must not have more columns than rows, to upper bidiagonal
/// form `B = Q^H * A * P` (`xGEBRD`).
///
/// `d` receives the diagonal of `B` and `e` the one above it, both real. The
/// vectors of the reflections that make up `Q` are left below the diagonal of `A`,
/// the conjugated ones of `P` to the right of the superdiagonal.
pub(crate) fn gebrd<T: Scalar>(
    a: Mat<'_, T>,
    d: &mut [T::Real],
    e: &mut [T::Real],
) -> Reflections<T> {
    let (m, n) = (a.rows(), a.cols());
    assert!(m >= n && d.len() == n && e.len() + 1 >= n);
    let mut tauq = vec![T::zero(); n];
    let mut taup = vec![T::zero(); n];
    let mut row = vec![T::zero(); 2 * n];
    let mut i = 0;
    if n > NX {
        let mut buf = vec![T::zero(); (m + n) * NB];
        let (x, y) = buf.split_at_mut(m * NB);
        while n - i > NX {
            let (m, n) = (m - i, n - i);
            let (x, y) = (
                Mat::packed(&mut x[..m * NB], m, NB),
                Mat::packed(&mut y[..n * NB], n, NB),
            );
            let part = a.sub(i, i, m, n);
            labrd(
                part,
                &mut d[i..],
                &mut e[i..],
                &mut tauq[i..],
                &mut taup[i..],
                x,
                y,
                &mut row,
            );
            let (below, right) = (m - NB, n - NB);
            let rest = part.sub(NB, NB, below, right);
            let (one, minus) = (T::one(), -T::one());
            let v = part.sub(NB, 0, below, NB);
            gemm_v(Op::N, Op::C, minus, v, y.sub(NB, 0, right, NB), one, rest);
            let u = part.sub(0, NB, NB, right);
            gemm_v(Op::N, Op::N, minus, x.sub(NB, 0, below, NB), u, one, rest);
            for j in 0..NB {
                part.set(j, j, T::from_real(d[i + j]));
                part.set(j, j + 1, T::from_real(e[i + j]));
            }
            i += NB;
        }
    }
    let part = a.sub(i, i, m - i, n - i);
    gebd2(
        part,
        &mut d[i..],
        &mut e[i..],
        &mut tauq[i..],
        &mut taup[i..],
        &mut row,
    );
    Reflections { tauq, taup }
}

/// Copies the conjugated elements of `src`.
fn copy_conj<T: Scalar>(src: Vct<'_, T>, dst: Vct<'_, T>) {
    for i in 0..dst.len() {
        dst.set(i, src.at(i).conj());
    }
}

/// Reduces the first `x.cols()` rows and columns and returns in `X` and `Y` what is
/// needed to update the rest, `A -= V * Y^H + X * U^H` (`xLABRD`). `U^H` has
/// explicit ones on return.
fn labrd<T: Scalar>(
    a: Mat<'_, T>,
    d: &mut [T::Real],
    e: &mut [T::Real],
    tauq: &mut [T],
    taup: &mut [T],
    x: Mat<'_, T>,
    y: Mat<'_, T>,
    row: &mut [T],
) {
    let (m, n) = (a.rows(), a.cols());
    let (zero, one, minus) = (T::zero(), T::one(), -T::one());
    let (p, coef) = row.split_at_mut(n);
    let (p, coef) = (Vct::new(p), Vct::new(coef));
    for i in 0..x.cols() {
        // Bring column i up to date.
        let column = a.col_at(i, i, m - i);
        let c = coef.sub(0, i);
        copy_conj(y.row(i), c);
        gemv_v(Op::N, minus, a.sub(i, 0, m - i, i), c, one, column);
        gemv_v(
            Op::N,
            minus,
            x.sub(i, 0, m - i, i),
            a.col_at(0, i, i),
            one,
            column,
        );
        // The reflection from the left.
        (d[i], tauq[i]) = larfg(a.at(i, i), a.col_at(i + 1, i, m - i - 1));
        if i + 1 == n {
            continue;
        }
        a.set(i, i, one);
        let right = n - i - 1;
        let yi = y.col_at(i + 1, i, right);
        gemv_v(Op::C, one, a.sub(i, i + 1, m - i, right), column, zero, yi);
        gemv_v(Op::C, one, a.sub(i, 0, m - i, i), column, zero, c);
        gemv_v(Op::N, minus, y.sub(i + 1, 0, right, i), c, one, yi);
        gemv_v(Op::C, one, x.sub(i, 0, m - i, i), column, zero, c);
        gemv_v(Op::C, minus, a.sub(0, i + 1, i, right), c, one, yi);
        scal_v(tauq[i], yi);
        // Bring row i up to date, as a conjugated copy.
        let p = p.sub(0, right);
        copy_conj(a.row_at(i, i + 1, right), p);
        let c = coef.sub(0, i + 1);
        copy_conj(a.row(i), c);
        gemv_v(Op::N, minus, y.sub(i + 1, 0, right, i + 1), c, one, p);
        let c = coef.sub(0, i);
        copy_conj(x.row(i), c);
        gemv_v(Op::C, minus, a.sub(0, i + 1, i, right), c, one, p);
        // The reflection from the right.
        (e[i], taup[i]) = larfg(p.at(0), p.sub(1, right - 1));
        p.set(0, one);
        let below = m - i - 1;
        let xi = x.col_at(i + 1, i, below);
        gemv_v(Op::N, one, a.sub(i + 1, i + 1, below, right), p, zero, xi);
        let c = coef.sub(0, i + 1);
        gemv_v(Op::C, one, y.sub(i + 1, 0, right, i + 1), p, zero, c);
        gemv_v(Op::N, minus, a.sub(i + 1, 0, below, i + 1), c, one, xi);
        let c = coef.sub(0, i);
        gemv_v(Op::N, one, a.sub(0, i + 1, i, right), p, zero, c);
        gemv_v(Op::N, minus, x.sub(i + 1, 0, below, i), c, one, xi);
        scal_v(taup[i], xi);
        copy_conj(p, a.row_at(i, i + 1, right));
    }
}

/// The unblocked reduction (`xGEBD2`).
fn gebd2<T: Scalar>(
    a: Mat<'_, T>,
    d: &mut [T::Real],
    e: &mut [T::Real],
    tauq: &mut [T],
    taup: &mut [T],
    row: &mut [T],
) {
    let (m, n) = (a.rows(), a.cols());
    let zero = T::zero();
    let mut long = Vec::new();
    let mut short = [zero; 2 * NX];
    let work: &mut [T] = if m <= short.len() {
        &mut short
    } else {
        long.resize(m, zero);
        &mut long
    };
    let p = Vct::new(row);
    for i in 0..n {
        let column = a.col_at(i, i, m - i);
        (d[i], tauq[i]) = larfg(a.at(i, i), a.col_at(i + 1, i, m - i - 1));
        let right = n - i - 1;
        larf(
            Side::Left,
            column,
            tauq[i].conj(),
            a.sub(i, i + 1, m - i, right),
            work,
        );
        a.set(i, i, T::from_real(d[i]));
        if right == 0 {
            continue;
        }
        let p = p.sub(0, right);
        let row = a.row_at(i, i + 1, right);
        copy_conj(row, p);
        (e[i], taup[i]) = larfg(p.at(0), p.sub(1, right - 1));
        let below = m - i - 1;
        larf(
            Side::Right,
            p,
            taup[i],
            a.sub(i + 1, i + 1, below, right),
            work,
        );
        p.set(0, T::from_real(e[i]));
        copy_conj(p, row);
    }
}

impl<T: Scalar> Reflections<T> {
    /// Multiplies `C` by `Q` or, with [`Op::C`], by its adjoint. `a` is the matrix
    /// as [`gebrd`] left it (`xORMBR` with `VECT = 'Q'`).
    pub(crate) fn apply_q(&self, op: Op, a: Mat<'_, T>, c: Mat<'_, T>) {
        ormqr(Side::Left, op, a, &self.tauq, c);
    }

    /// The same for `P` (`xORMBR` with `VECT = 'P'`), or for its conjugate if `conj` is set.
    pub(crate) fn apply_p(&self, op: Op, conj: bool, a: Mat<'_, T>, c: Mat<'_, T>) {
        let n = a.cols();
        if n <= 1 {
            return;
        }
        let mut buf = vec![T::zero(); (n - 1) * (n - 1)];
        let v = Mat::packed(&mut buf, n - 1, n - 1);
        // The vectors are stored as conjugated rows.
        copy_transposed(a.sub(0, 1, n - 1, n - 1), !conj, v);
        let taup = self.taup[..n - 1].iter().map(|tau| tau.conj_if(conj));
        let taup: Vec<T> = taup.collect();
        ormqr(Side::Left, op, v, &taup, c.sub(1, 0, n - 1, c.cols()));
    }
}
