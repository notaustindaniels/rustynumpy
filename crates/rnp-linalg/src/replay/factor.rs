//! LAPACK factorizations, including transposed and reversed presentations
//! of the same Householder operations used by the public Rust routines.

use super::*;
use crate::blas::level3::{herk_v, trsm_v};
use crate::lapack::{self, householder as hh};

/// Copy A, A^H, J A J, or J A^H J. J reverses the coordinate order.
pub(super) fn orient<T: Scalar>(src: Mat<'_, T>, dest: Mat<'_, T>, adjoint: bool, reverse: bool) {
    for j in 0..dest.cols() {
        for i in 0..dest.rows() {
            let (x, y) = if reverse {
                (dest.rows() - 1 - i, dest.cols() - 1 - j)
            } else {
                (i, j)
            };
            dest.set(
                i,
                j,
                if adjoint {
                    src.at(y, x).conj()
                } else {
                    src.at(x, y)
                },
            );
        }
    }
}

fn qr<T: Scalar>(factor: bool, adjoint: bool, reverse: bool, mat: Mat<'_, T>, tau: &mut [T]) {
    let (m, n) = if adjoint {
        (mat.cols(), mat.rows())
    } else {
        (mat.rows(), mat.cols())
    };
    let mut data = vec![T::zero(); m * n];
    let r = Mat::packed(&mut data, m, n);
    orient(mat, r, adjoint, reverse);
    if factor {
        hh::geqrf(r, tau);
        if reverse {
            tau.reverse();
        }
    } else {
        if reverse {
            tau.reverse();
        }
        hh::orgqr(r, tau);
        if reverse {
            tau.reverse();
        }
    }
    orient(r, mat, adjoint, reverse);
}

/// Reversing both axes also works for application from just one side.
/// The reversal of the other axis cancels when copying the result back.
fn apply_q<T: Scalar>(
    side: Side,
    op: Op,
    adjoint: bool,
    reverse: bool,
    mat: Mat<'_, T>,
    tau: &[T],
    out: Mat<'_, T>,
) {
    let (m, n) = (out.rows(), out.cols());
    let (q, k) = (if side == Side::Left { m } else { n }, tau.len());
    let mut data = vec![T::zero(); q * k];
    let v = Mat::packed(&mut data, q, k);
    orient(mat, v, adjoint, reverse);
    let mut temp = vec![T::zero(); m * n];
    let c = Mat::packed(&mut temp, m, n);
    orient(out, c, false, reverse);
    let mut factors = tau.to_vec();
    if reverse {
        factors.reverse();
    }
    let op = if (op == Op::N) ^ adjoint {
        Op::N
    } else {
        Op::C
    };
    hh::ormqr(side, op, v, &factors, c);
    orient(c, out, false, reverse);
}

fn block<T: Scalar>(
    adjoint: bool,
    reverse: bool,
    q: usize,
    mat: Mat<'_, T>,
    triangle: Mat<'_, T>,
    mut tau: Option<&mut [T]>,
    apply: Option<(Side, Op, Mat<'_, T>)>,
) {
    let k = triangle.rows();
    let mut data = vec![T::zero(); q * k];
    let v = Mat::packed(&mut data, q, k);
    orient(mat, v, adjoint, reverse);
    let mut temp = vec![T::zero(); k * k];
    let t = Mat::packed(&mut temp, k, k);
    orient(triangle, t, false, reverse);
    if let Some((side, op, out)) = apply {
        let (m, n) = (out.rows(), out.cols());
        let mut values = vec![T::zero(); m * n];
        let c = Mat::packed(&mut values, m, n);
        orient(out, c, false, reverse);
        hh::apply_block(side, op, v, t, c);
        orient(c, out, false, reverse);
    } else {
        let factors = tau.take().unwrap();
        if reverse {
            factors.reverse();
        }
        hh::larft(v, factors, t);
        if reverse {
            factors.reverse();
        }
        orient(t, triangle, false, reverse);
    }
}

fn triangular<T: Scalar>(
    uplo: Uplo,
    diag: Diag,
    mat: Mat<'_, T>,
    invert: bool,
    product: bool,
) -> i64 {
    let n = mat.rows();
    let mut buffer = vec![T::zero(); n * n];
    let triangle = Mat::packed(&mut buffer, n, n);
    let inside = |i, j| if uplo == Uplo::Upper { i <= j } else { i >= j };
    if invert {
        if diag == Diag::NonUnit
            && let Some(i) = (0..n).find(|&i| mat.at(i, i) == T::zero())
        {
            return (i + 1) as i64;
        }
        triangle.fill(T::zero(), T::one());
        trsm_v(Side::Left, uplo, Op::N, diag, mat, triangle);
    } else {
        for j in 0..n {
            for i in 0..n {
                if inside(i, j) {
                    triangle.set(i, j, mat.at(i, j));
                }
            }
        }
    }
    if product {
        let op = if uplo == Uplo::Upper { Op::N } else { Op::C };
        herk_v(uplo, op, T::Real::ONE, triangle, T::Real::ZERO, mat);
    } else {
        for j in 0..n {
            for i in 0..n {
                if inside(i, j) && (i != j || diag == Diag::NonUnit) {
                    mat.set(i, j, triangle.at(i, j));
                }
            }
        }
    }
    0
}

fn reflector<T: Scalar>(side: Side, v: Vct<'_, T>, tau: T, c: Mat<'_, T>, work: &mut [T]) {
    use crate::blas::{gemv::gemv_v, level2::ger};
    if tau == T::zero() {
        return;
    }
    let (one, zero) = (T::one(), T::zero());
    match side {
        Side::Left => {
            let w = Vct::new(&mut work[..c.cols()]);
            gemv_v(Op::C, one, c, v, zero, w);
            ger(-tau, v, w, true, c);
        }
        Side::Right => {
            let w = Vct::new(&mut work[..c.rows()]);
            gemv_v(Op::N, one, c, v, zero, w);
            ger(-tau, w, v, true, c);
        }
    }
}

pub(super) fn apply<T: Native + Scalar<Real: Native>>(name: &str, a: &Args) -> Option<f64> {
    let n = |i| a.n(i);
    let buf = |i| a.buf::<T>(i);
    let done = |i| a.set(i, 0_i64);
    match name {
        "geqrf" | "gelqf" | "geqlf" => {
            let (m, k) = (n(0), n(1));
            qr(
                true,
                name == "gelqf",
                name == "geqlf",
                buf(2).mat(m, k, n(3)),
                &mut buf(4)[..m.min(k)],
            );
            done(7);
        }
        "orgqr" | "ungqr" | "orglq" | "unglq" | "orgql" | "ungql" => {
            qr(
                false,
                name.ends_with("lq"),
                name.ends_with("ql"),
                buf(3).mat(n(0), n(1), n(4)),
                &mut buf(5)[..n(2)],
            );
            done(8);
        }
        "ormqr" | "unmqr" | "ormlq" | "unmlq" | "ormql" | "unmql" => {
            let (side, m, p, k) = (a.side(0), n(2), n(3), n(4));
            let q = if side == Side::Left { m } else { p };
            let lq = name.ends_with("lq");
            let mut raw = buf(5);
            let mat = if lq {
                raw.mat(k, q, n(6))
            } else {
                raw.mat(q, k, n(6))
            };
            apply_q(
                side,
                a.op(1),
                lq,
                name.ends_with("ql"),
                mat,
                &buf(7)[..k],
                buf(8).mat(m, p, n(9)),
            );
            done(12);
        }
        "larfg" => {
            let (beta, tau) = hh::larfg(a.get::<T>(1), buf(2).vector(n(0).saturating_sub(1), n(3)));
            a.set(1, T::from_real(beta));
            a.set(4, tau);
        }
        "larf" | "larfx" => {
            let (side, m, p) = (a.side(0), n(1), n(2));
            let len = if side == Side::Left { m } else { p };
            let (inc, pos) = if name == "larf" { (n(4), 5) } else { (1, 4) };
            // The port's QR-specific LARF assumes v[0] = 1. The general
            // routine also accepts unnormalized v. Use the full product.
            reflector(
                side,
                buf(3).vector(len, inc),
                a.get(pos),
                buf(pos + 1).mat(m, p, n(pos + 2)),
                &mut buf(pos + 3),
            );
        }
        "larft" => {
            let (row, rev, q, k) = (a.flag(1) == b'R', a.flag(0) == b'B', n(2), n(3));
            let mut raw = buf(4);
            let v = if row {
                raw.mat(k, q, n(5))
            } else {
                raw.mat(q, k, n(5))
            };
            block(
                row,
                rev,
                q,
                v,
                buf(7).mat(k, k, n(8)),
                Some(&mut buf(6)[..k]),
                None,
            );
        }
        "larfb" => {
            let (side, op, row, rev) = (a.side(0), a.op(1), a.flag(3) == b'R', a.flag(2) == b'B');
            let (m, p, k) = (n(4), n(5), n(6));
            let q = if side == Side::Left { m } else { p };
            let mut raw = buf(7);
            let v = if row {
                raw.mat(k, q, n(8))
            } else {
                raw.mat(q, k, n(8))
            };
            block(
                row,
                rev,
                q,
                v,
                buf(9).mat(k, k, n(10)),
                None,
                Some((side, op, buf(11).mat(m, p, n(12)))),
            );
        }
        "getrf" => {
            let (m, k) = (n(0), n(1));
            let mut pivots = vec![0; m.min(k)];
            let zero = lapack::getrf(buf(2).mat(m, k, n(3)), &mut pivots);
            for (out, p) in a.buf::<i64>(4).iter_mut().zip(pivots) {
                *out = (p + 1) as i64;
            }
            a.set(5, zero.map_or(0, |i| (i + 1) as i64));
        }
        "getrs" => {
            let pivots: Vec<_> = a.buf::<i64>(5)[..n(1)]
                .iter()
                .map(|&x| (x - 1) as usize)
                .collect();
            lapack::getrs(
                a.op(0),
                buf(3).mat(n(1), n(1), n(4)),
                &pivots,
                buf(6).mat(n(1), n(2), n(7)),
            );
            done(8);
        }
        "potrf" => {
            a.info(4, lapack::potrf(a.uplo(0), buf(2).mat(n(1), n(1), n(3))));
        }
        "potrs" => {
            lapack::potrs(
                a.uplo(0),
                buf(3).mat(n(1), n(1), n(4)),
                buf(5).mat(n(1), n(2), n(6)),
            );
            done(7);
        }
        "potri" | "lauum" => {
            let info = triangular(
                a.uplo(0),
                Diag::NonUnit,
                buf(2).mat(n(1), n(1), n(3)),
                name == "potri",
                true,
            );
            a.set(4, info);
        }
        "trtri" => {
            let info = triangular(
                a.uplo(0),
                a.diag(1),
                buf(3).mat(n(2), n(2), n(4)),
                true,
                false,
            );
            a.set(5, info);
        }
        "trtrs" => {
            trsm_v(
                Side::Left,
                a.uplo(0),
                a.op(1),
                a.diag(2),
                buf(5).mat(n(3), n(3), n(6)),
                buf(7).mat(n(3), n(4), n(8)),
            );
            done(9);
        }
        _ => return None,
    }
    Some(0.0)
}
