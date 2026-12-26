//! Householder reflections and the QR factorisation: `xLARFG`, `xLARFT`,
//! `xLARFB`, `xGEQRF`, `xORGQR`/`xUNGQR`, `xORMQR`/`xUNMQR`.
//!
//! Conventions are those of the reference LAPACK: a reflection is
//! `H = I - tau * v * v^H` with `v[0] = 1`, it maps the leading vector to
//! `beta * e1` with `beta` real and of the opposite sign of the leading element,
//! and `Q = H(1) * H(2) * ... * H(k)`. This fixes the signs of `Q` and `R`.
//!
//! Panels of large matrices are factored recursively as in `xGEQRT3`, which performs the
//! same reflections as `xGEQR2` but spends its time in matrix products.
//!
//! There are no separate `xGELQF` and friends: the LQ factorisation of `A` is
//! the QR factorisation of `A^H`, reflection for reflection.

use crate::blas::gemv::gemv_v;
use crate::blas::level1::{axpy_v, nrm2_v, scal_real, scal_v};
use crate::blas::level2::{Diag, Op, Uplo, ger, trmv};
use crate::blas::level3::{Side, gemm_v, trmm_v};
use crate::blas::scratch::Stack;
use crate::scalar::{Real, Scalar, sign};
use crate::view::{Mat, Vct, disjoint};
use rnp_math::Float;

/// Reflections that are combined into one block.
pub(crate) const NB: usize = 32;

/// Generates a reflection `H` with `H^H * [alpha; x] = [beta; 0]` (`xLARFG`).
/// Returns `(beta, tau)` and overwrites `x` with the tail of `v`.
pub(crate) fn larfg<T: Scalar>(alpha: T, x: Vct<'_, T>) -> (T::Real, T) {
    let zero = T::Real::ZERO;
    let mut alpha = alpha;
    let mut xnorm = nrm2_v(x);
    if xnorm == zero && alpha.im() == zero {
        return (alpha.re(), T::zero());
    }
    let norm = |alpha: T, xnorm: T::Real| -sign(lapy3(alpha.re(), alpha.im(), xnorm), alpha.re());
    let mut beta = norm(alpha, xnorm);
    let small = T::Real::SAFE_MIN / T::Real::EPS;
    let mut rescaled = 0;
    if Float::abs(beta) < small {
        // xnorm and beta may be inaccurate; scale up and recompute them.
        let up = T::Real::ONE / small;
        while Float::abs(beta) < small && rescaled < 20 {
            rescaled += 1;
            scal_real(up, x);
            beta *= up;
            alpha = alpha.mul_real(up);
        }
        xnorm = nrm2_v(x);
        beta = norm(alpha, xnorm);
    }
    let tau = T::new((beta - alpha.re()) / beta, -alpha.im() / beta);
    let scale = if T::COMPLEX {
        ladiv(T::one(), alpha - T::from_real(beta))
    } else {
        T::from_real(T::Real::ONE / (alpha.re() - beta))
    };
    scal_v(scale, x);
    for _ in 0..rescaled {
        beta *= small;
    }
    (beta, tau)
}

/// Generates the reflection for a vector in place: `beta` replaces its first element, and
/// the tail of `v` the others. Returns `tau`.
pub(crate) fn larfg_v<T: Scalar>(x: Vct<'_, T>) -> T {
    let (beta, tau) = larfg(x.at(0), x.sub(1, x.len() - 1));
    if tau != T::zero() {
        // Without a reflection, even the sign of an imaginary part of zero stays.
        x.set(0, T::from_real(beta));
    }
    tau
}

/// `sqrt(x^2 + y^2)` without undue overflow (`xLAPY2`).
pub(crate) fn lapy2<R: Real>(x: R, y: R) -> R {
    if y.has_nan() {
        return y;
    }
    if x.has_nan() {
        return x;
    }
    let (x, y) = (Float::abs(x), Float::abs(y));
    let (w, z) = if x > y { (x, y) } else { (y, x) };
    if z == R::ZERO || w > R::MAX {
        return w;
    }
    w * (R::ONE + (z / w) * (z / w)).sqrt()
}

/// `sqrt(x^2 + y^2 + z^2)` without undue overflow (`xLAPY3`).
pub(crate) fn lapy3<R: Real>(x: R, y: R, z: R) -> R {
    let (x, y, z) = (Float::abs(x), Float::abs(y), Float::abs(z));
    let w = Float::max(x, Float::max(y, z));
    if x.has_nan() || y.has_nan() || z.has_nan() {
        return x + y + z;
    }
    if w == R::ZERO || w > R::MAX {
        return x + y + z;
    }
    let square = |v: R| (v / w) * (v / w);
    w * (square(x) + square(y) + square(z)).sqrt()
}

/// Robust complex division (`xLADIV`), Baudin and Smith's algorithm.
pub(crate) fn ladiv<T: Scalar>(x: T, y: T) -> T {
    if !T::COMPLEX {
        return x / y;
    }
    let (p, q) = ladiv_parts(x.re(), x.im(), y.re(), y.im());
    T::new(p, q)
}

/// `(a + i*b) / (c + i*d)` in real arithmetic (`DLADIV`).
pub(crate) fn ladiv_parts<R: Real>(a: R, b: R, c: R, d: R) -> (R, R) {
    let (mut a, mut b, mut c, mut d) = (a, b, c, d);
    let mut ab = Float::max(Float::abs(a), Float::abs(b));
    let mut cd = Float::max(Float::abs(c), Float::abs(d));
    let mut s = R::ONE;
    let (two, half) = (R::TWO, R::HALF);
    let (ov, un, eps) = (R::MAX, R::SAFE_MIN, R::EPS);
    let be = two / (eps * eps);
    if ab >= half * ov {
        a *= half;
        b *= half;
        s *= two;
    }
    if cd >= half * ov {
        c *= half;
        d *= half;
        s *= half;
    }
    if ab <= un * two / eps {
        a *= be;
        b *= be;
        s /= be;
    }
    if cd <= un * two / eps {
        c *= be;
        d *= be;
        s *= be;
    }
    ab = Float::abs(d);
    cd = Float::abs(c);
    let (p, q) = if ab <= cd {
        ladiv1(a, b, c, d)
    } else {
        let (p, q) = ladiv1(b, a, d, c);
        (p, -q)
    };
    (p * s, q * s)
}

fn ladiv1<R: Real>(a: R, b: R, c: R, d: R) -> (R, R) {
    let r = d / c;
    let t = R::ONE / (c + d * r);
    let part = |a: R, b: R| {
        if r != R::ZERO {
            let br = b * r;
            if br != R::ZERO {
                (a + br) * t
            } else {
                a * t + (b * t) * r
            }
        } else {
            (a + d * (b / c)) * t
        }
    };
    (part(a, b), part(b, -a))
}

/// Multiplies `C` by the reflection `H = I - tau * v * v^H` from the given side
/// (`xLARF1F`). The first element of `v` is taken for one, whatever is stored there.
/// `work` needs room for the other dimension of `C`.
///
/// Zeros at the end of `v` and zero rows or columns at the end of `C` are skipped.
/// Besides saving time, this keeps zero parts of a matrix clean when there is NaN
/// in `v`.
pub(crate) fn larf<T: Scalar>(side: Side, v: Vct<'_, T>, tau: T, c: Mat<'_, T>, work: &mut [T]) {
    let (zero, one) = (T::zero(), T::one());
    if tau == zero {
        return;
    }
    let mut len = v.len();
    while len > 1 && v.at(len - 1) == zero {
        len -= 1;
    }
    let tail = v.sub(1, len - 1);
    let nonzero = |x: Vct<'_, T>| (0..x.len()).any(|i| x.at(i) != zero);
    match side {
        Side::Left => {
            let mut cols = c.cols();
            while cols > 0 && !nonzero(c.col_at(0, cols - 1, len)) {
                cols -= 1;
            }
            let first = c.row_at(0, 0, cols);
            if len == 1 {
                return scal_v(one - tau, first);
            }
            let rest = c.sub(1, 0, len - 1, cols);
            let w = Vct::new(&mut work[..cols]);
            gemv_v(Op::C, one, rest, tail, zero, w);
            for j in 0..cols {
                w.set(j, w.at(j) + first.at(j).conj());
                first.set(j, first.at(j) - tau * w.at(j).conj());
            }
            ger(-tau, tail, w, true, rest);
        }
        Side::Right => {
            let mut rows = c.rows();
            while rows > 0 && !nonzero(c.row_at(rows - 1, 0, len)) {
                rows -= 1;
            }
            let first = c.col_at(0, 0, rows);
            if len == 1 {
                return scal_v(one - tau, first);
            }
            let rest = c.sub(0, 1, rows, len - 1);
            let w = Vct::new(&mut work[..rows]);
            gemv_v(Op::N, one, rest, tail, zero, w);
            axpy_v(one, first, w);
            axpy_v(-tau, w, first);
            ger(-tau, w, tail, true, rest);
        }
    }
}

/// QR factorisation of a panel with at least as many rows as columns. `R` and the
/// tails of the reflections replace `A`; `T` (upper triangular, with the factors
/// `tau` on its diagonal) describes their product `I - V * T * V^H`.
fn panel<T: Scalar>(a: Mat<'_, T>, t: Mat<'_, T>) {
    let (m, n) = (a.rows(), a.cols());
    if n > 8 {
        let n1 = (n / 2).next_multiple_of(8).min(n - 1);
        let n2 = n - n1;
        let (left, right) = (a.sub(0, 0, m, n1), a.sub(0, n1, m, n2));
        let (t11, t22) = (t.sub(0, 0, n1, n1), t.sub(n1, n1, n2, n2));
        panel(left, t11);
        apply_block(Side::Left, Op::C, left, t11, right);
        let lower = right.sub(n1, 0, m - n1, n2);
        panel(lower, t22);
        // T12 = -T11 * (V1^H * V2) * T22.
        let t12 = t.sub(0, n1, n1, n2);
        couple(left.sub(n1, 0, m - n1, n1), lower, t12);
        trmm_v(Side::Left, Uplo::Upper, Op::N, Diag::NonUnit, t11, t12);
        trmm_v(Side::Right, Uplo::Upper, Op::N, Diag::NonUnit, t22, t12);
        for j in 0..n2 {
            scal_v(-T::one(), t12.col(j));
        }
        return;
    }
    let mut buf = [T::zero(); 8];
    for i in 0..n {
        let below = m - i - 1;
        let v = a.col_at(i + 1, i, below);
        let (beta, tau) = larfg(a.at(i, i), v);
        if i + 1 < n {
            let rest = a.sub(i + 1, i + 1, below, n - i - 1);
            // w = A^H * v, with v[0] = 1.
            let w = Vct::new(&mut buf[..n - i - 1]);
            for j in 0..w.len() {
                w.set(j, a.at(i, i + 1 + j).conj());
            }
            gemv_v(Op::C, T::one(), rest, v, T::one(), w);
            for j in 0..w.len() {
                let f = tau.conj() * w.at(j).conj();
                a.set(i, i + 1 + j, a.at(i, i + 1 + j) - f);
            }
            ger(-tau.conj(), v, w, true, rest);
        }
        a.set(i, i, T::from_real(beta));
        if i > 0 {
            let column = t.col_at(0, i, i);
            for l in 0..i {
                column.set(l, a.at(i, l).conj());
            }
            gemv_v(
                Op::C,
                T::one(),
                a.sub(i + 1, 0, below, i),
                v,
                T::one(),
                column,
            );
            scal_v(-tau, column);
            trmv(Uplo::Upper, Op::N, Diag::NonUnit, t.sub(0, 0, i, i), column);
        }
        t.set(i, i, tau);
    }
}

/// `out = V1^H * V2` for the rows both have, where `v2` is unit lower trapezoidal
/// and `v1` is dense there.
fn couple<T: Scalar>(v1: Mat<'_, T>, v2: Mat<'_, T>, out: Mat<'_, T>) {
    let (n1, n2) = (v1.cols(), v2.cols());
    for j in 0..n2 {
        for i in 0..n1 {
            out.set(i, j, v1.at(j, i).conj());
        }
    }
    let top = v2.sub(0, 0, n2, n2);
    trmm_v(Side::Right, Uplo::Lower, Op::N, Diag::Unit, top, out);
    let rest = v1.rows() - n2;
    let (b1, b2) = (v1.sub(n2, 0, rest, n1), v2.sub(n2, 0, rest, n2));
    gemm_v(Op::C, Op::N, T::one(), b1, b2, T::one(), out);
}

/// Forms the triangular factor `T` of the block reflector `I - V * T * V^H` from
/// the reflections stored in `v` and their factors (`xLARFT`, forward and
/// columnwise).
pub(crate) fn larft<T: Scalar>(v: Mat<'_, T>, tau: &[T], t: Mat<'_, T>) {
    let (m, k) = (v.rows(), v.cols());
    debug_assert!(m >= k && tau.len() == k);
    if k <= 1 {
        if k == 1 {
            t.set(0, 0, tau[0]);
        }
        return;
    }
    if k <= 8 {
        for i in 0..k {
            let column = t.col_at(0, i, i);
            for l in 0..i {
                column.set(l, v.at(i, l).conj());
            }
            let below = m - i - 1;
            let tail = v.col_at(i + 1, i, below);
            gemv_v(
                Op::C,
                T::one(),
                v.sub(i + 1, 0, below, i),
                tail,
                T::one(),
                column,
            );
            scal_v(-tau[i], column);
            trmv(Uplo::Upper, Op::N, Diag::NonUnit, t.sub(0, 0, i, i), column);
            t.set(i, i, tau[i]);
        }
        return;
    }
    let k1 = (k / 2).next_multiple_of(8).min(k - 1);
    let k2 = k - k1;
    let (v1, v2) = (v.sub(0, 0, m, k1), v.sub(k1, k1, m - k1, k2));
    let (t11, t12, t22) = (
        t.sub(0, 0, k1, k1),
        t.sub(0, k1, k1, k2),
        t.sub(k1, k1, k2, k2),
    );
    larft(v1, &tau[..k1], t11);
    larft(v2, &tau[k1..], t22);
    couple(v1.sub(k1, 0, m - k1, k1), v2, t12);
    trmm_v(Side::Left, Uplo::Upper, Op::N, Diag::NonUnit, t11, t12);
    trmm_v(Side::Right, Uplo::Upper, Op::N, Diag::NonUnit, t22, t12);
    for j in 0..k2 {
        scal_v(-T::one(), t12.col(j));
    }
}

/// Multiplies `C` by the block reflector `H = I - V * T * V^H` or, with
/// [`Op::C`], by its adjoint (`xLARFB`). `v` is unit lower trapezoidal; its upper
/// triangle is not referenced.
pub(crate) fn apply_block<T: Scalar>(
    side: Side,
    op: Op,
    v: Mat<'_, T>,
    t: Mat<'_, T>,
    c: Mat<'_, T>,
) {
    let (m, k) = (v.rows(), v.cols());
    let (rows, cols) = (c.rows(), c.cols());
    if rows == 0 || cols == 0 || k == 0 {
        return;
    }
    let (v1, v2) = (v.sub(0, 0, k, k), v.sub(k, 0, m - k, k));
    let (one, minus) = (T::one(), -T::one());
    match side {
        Side::Left => {
            debug_assert_eq!(rows, m);
            // W = V^H * C, W = op(T) * W, C -= V * W.
            let mut buf = vec![T::zero(); k * cols];
            let w = Mat::packed(&mut buf, k, cols);
            let (c1, c2) = (c.sub(0, 0, k, cols), c.sub(k, 0, m - k, cols));
            w.copy_from(c1);
            trmm_v(Side::Left, Uplo::Lower, Op::C, Diag::Unit, v1, w);
            gemm_v(Op::C, Op::N, one, v2, c2, one, w);
            trmm_v(Side::Left, Uplo::Upper, op, Diag::NonUnit, t, w);
            gemm_v(Op::N, Op::N, minus, v2, w, one, c2);
            trmm_v(Side::Left, Uplo::Lower, Op::N, Diag::Unit, v1, w);
            subtract(c1, w);
        }
        Side::Right => {
            debug_assert_eq!(cols, m);
            // W = C * V, W = W * op(T), C -= W * V^H.
            let mut buf = vec![T::zero(); rows * k];
            let w = Mat::packed(&mut buf, rows, k);
            let (c1, c2) = (c.sub(0, 0, rows, k), c.sub(0, k, rows, m - k));
            w.copy_from(c1);
            trmm_v(Side::Right, Uplo::Lower, Op::N, Diag::Unit, v1, w);
            gemm_v(Op::N, Op::N, one, c2, v2, one, w);
            trmm_v(Side::Right, Uplo::Upper, op, Diag::NonUnit, t, w);
            gemm_v(Op::N, Op::C, minus, w, v2, one, c2);
            trmm_v(Side::Right, Uplo::Lower, Op::C, Diag::Unit, v1, w);
            subtract(c1, w);
        }
    }
}

/// `A -= B`.
fn subtract<T: Scalar>(a: Mat<'_, T>, b: Mat<'_, T>) {
    for j in 0..a.cols() {
        axpy_v(-T::one(), b.col(j), a.col(j));
    }
}

/// QR factorisation with one reflection after the other (`xGEQR2`).
///
/// NaN in one column stays out of the others then, as far as they do not depend on it. A
/// block of reflections would spread it.
fn geqr2<T: Scalar>(a: Mat<'_, T>, tau: &mut [T]) {
    let (m, n) = (a.rows(), a.cols());
    if tau.is_empty() {
        // Without rows, there can be more columns than fit into the memory.
        return;
    }
    let mut work = vec![T::zero(); n];
    for (i, tau) in tau.iter_mut().enumerate() {
        let v = a.col_at(i, i, m - i);
        *tau = larfg_v(v);
        let rest = a.sub(i, i + 1, m - i, n - i - 1);
        larf(Side::Left, v, tau.conj(), rest, &mut work);
    }
}

/// Computes the QR factorisation `A = Q * R` in place (`xGEQRF`).
///
/// `R` replaces the upper triangle. The part below holds the vectors of the
/// reflections that make up `Q`, whose factors are stored in `tau` (one for each
/// diagonal element).
#[track_caller]
pub fn geqrf<T: Scalar>(a: Mat<'_, T>, tau: &mut [T]) {
    let (m, n) = (a.rows(), a.cols());
    let k = m.min(n);
    assert_eq!(tau.len(), k, "one factor per reflection is needed");
    if k <= NB {
        return geqr2(a, tau);
    }
    let mut buf = Stack::<T, { NB * NB }>::new();
    let mut i = 0;
    while i < k {
        let ib = NB.min(k - i);
        let t = Mat::packed(buf.filled(ib * ib, T::zero()), ib, ib);
        let block = a.sub(i, i, m - i, ib);
        panel(block, t);
        for l in 0..ib {
            tau[i + l] = t.at(l, l);
        }
        apply_block(
            Side::Left,
            Op::C,
            block,
            t,
            a.sub(i, i + ib, m - i, n - i - ib),
        );
        i += ib;
    }
}

/// Forms `Q` by applying one reflection after the other to columns of the identity
/// (`xORG2R`). Those without a reflection must be initialized.
fn org2r<T: Scalar>(a: Mat<'_, T>, tau: &[T]) {
    let (m, n) = (a.rows(), a.cols());
    let mut work = vec![T::zero(); n];
    for (i, &tau) in tau.iter().enumerate().rev() {
        let v = a.col_at(i, i, m - i);
        let rest = a.sub(i, i + 1, m - i, n - i - 1);
        larf(Side::Left, v, tau, rest, &mut work);
        scal_v(-tau, v.sub(1, m - i - 1));
        v.set(0, T::one() - tau);
        a.col_at(0, i, i).fill(T::zero());
    }
}

/// Overwrites `a`, whose first `tau.len()` columns hold reflections as left by
/// [`geqrf`], with the leading columns of `Q` (`xORGQR`, `xUNGQR`).
///
/// # Panics
/// Unless `tau.len() <= a.cols() <= a.rows()`.
#[track_caller]
pub fn orgqr<T: Scalar>(a: Mat<'_, T>, tau: &[T]) {
    let (m, n, k) = (a.rows(), a.cols(), tau.len());
    assert!(k <= n && n <= m, "Q has at least as many rows as columns");
    let (zero, one) = (T::zero(), T::one());
    // Columns without a reflection start as those of the identity.
    a.sub(0, k, m, n - k).fill(zero, zero);
    for j in k..n {
        a.set(j, j, one);
    }
    if k <= NB {
        return org2r(a, tau);
    }
    let mut tbuf = Stack::<T, { NB * NB }>::new();
    let mut wbuf = Stack::<T, { NB * NB }>::new();
    let mut end = k;
    while end > 0 {
        let i = (end - 1) / NB * NB;
        let ib = end - i;
        let t = Mat::packed(tbuf.filled(ib * ib, zero), ib, ib);
        let v = a.sub(i, i, m - i, ib);
        larft(v, &tau[i..end], t);
        apply_block(Side::Left, Op::N, v, t, a.sub(i, end, m - i, n - end));
        // The block itself becomes the first columns of I - V * T * V^H.
        let w = Mat::packed(wbuf.filled(ib * ib, zero), ib, ib);
        w.copy_from(t);
        let (v1, v2) = (v.sub(0, 0, ib, ib), v.sub(ib, 0, m - end, ib));
        trmm_v(Side::Right, Uplo::Lower, Op::C, Diag::Unit, v1, w);
        trmm_v(Side::Right, Uplo::Upper, Op::N, Diag::NonUnit, w, v2);
        for j in 0..ib {
            scal_v(-one, v2.col(j));
        }
        trmm_v(Side::Left, Uplo::Lower, Op::N, Diag::Unit, v1, w);
        for j in 0..ib {
            for l in 0..ib {
                let e = if l == j { one } else { zero };
                v1.set(l, j, e - w.at(l, j));
            }
            a.col_at(0, i + j, i).fill(zero);
        }
        end = i;
    }
}

/// Multiplies `C` by the unitary matrix `Q` described by [`geqrf`] or, with
/// [`Op::C`], by its adjoint, from the given side (`xORMQR`, `xUNMQR`). `v` has
/// one column per reflection.
#[track_caller]
pub fn ormqr<T: Scalar>(side: Side, op: Op, v: Mat<'_, T>, tau: &[T], c: Mat<'_, T>) {
    let (order, k) = (v.rows(), tau.len());
    let size = if side == Side::Left {
        c.rows()
    } else {
        c.cols()
    };
    assert!(
        v.cols() == k && k <= order && size == order,
        "shape mismatch"
    );
    assert!(disjoint(v, c), "the matrices overlap");
    let op = if op == Op::N { Op::N } else { Op::C };
    let forward = (side == Side::Left) == (op == Op::C);
    if k <= NB {
        // One reflection after the other (`xORM2R`).
        let mut work = vec![T::zero(); c.rows().max(c.cols())];
        for l in 0..k {
            let i = if forward { l } else { k - 1 - l };
            let part = match side {
                Side::Left => c.sub(i, 0, order - i, c.cols()),
                Side::Right => c.sub(0, i, c.rows(), order - i),
            };
            let v = v.col_at(i, i, order - i);
            larf(side, v, tau[i].conj_if(op == Op::C), part, &mut work);
        }
        return;
    }
    let mut buf = Stack::<T, { NB * NB }>::new();
    let blocks = k.div_ceil(NB);
    for b in 0..blocks {
        let i = if forward { b } else { blocks - 1 - b } * NB;
        let ib = NB.min(k - i);
        let t = Mat::packed(buf.filled(ib * ib, T::zero()), ib, ib);
        let block = v.sub(i, i, order - i, ib);
        larft(block, &tau[i..i + ib], t);
        let part = match side {
            Side::Left => c.sub(i, 0, order - i, c.cols()),
            Side::Right => c.sub(0, i, c.rows(), order - i),
        };
        apply_block(side, op, block, t, part);
    }
}

/// `dst = src^T`, or `src^H` if `conj` is set.
#[track_caller]
pub(crate) fn copy_transposed<T: Scalar>(src: Mat<'_, T>, conj: bool, dst: Mat<'_, T>) {
    assert!(
        src.rows() == dst.cols() && src.cols() == dst.rows(),
        "shape mismatch"
    );
    // Small tiles keep both matrices in cache.
    const TILE: usize = 16;
    let (m, n) = (src.rows(), src.cols());
    for j0 in (0..n).step_by(TILE) {
        for i0 in (0..m).step_by(TILE) {
            for j in j0..(j0 + TILE).min(n) {
                for i in i0..(i0 + TILE).min(m) {
                    dst.set(j, i, src.at(i, j).conj_if(conj));
                }
            }
        }
    }
}
