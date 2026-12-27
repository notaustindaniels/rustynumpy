//! SVD and least-squares drivers, with the Fortran layout of right
//! singular vectors, bidiagonal reductions and their two Householder bases.

use super::*;
use crate::lapack::{self, SvdVectors, bdsdc, bdsqr, bidiag, householder::ormqr, lasq};
use factor::orient;

fn bidiagonal<R: crate::Real + Native>(a: &Args, divide: bool) -> Result<(), lapack::Error> {
    let lower = a.uplo(0) == Uplo::Lower;
    let buf = |i| a.buf::<R>(i);
    if divide {
        let n = a.n(2);
        let mut data = vec![R::ZERO; n * n];
        let v = Mat::packed(&mut data, n, n);
        bdsdc::bdsdc(
            lower,
            &mut buf(3)[..n],
            &mut buf(4),
            buf(5).mat(n, n, a.n(6)),
            v,
        )?;
        orient(v, buf(7).mat(n, n, a.n(8)), true, false);
    } else {
        let (n, nv, nu, nc) = (a.n(1), a.n(2), a.n(3), a.n(4));
        let (mut vt, mut u, mut c) = (buf(7), buf(9), buf(11));
        let (vt, u, c) = (
            vt.mat(n, nv, a.n(8)),
            u.mat(nu, n, a.n(10)),
            c.mat(n, nc, a.n(12)),
        );
        let mut values = vec![R::ZERO; n * nv];
        let v = Mat::packed(&mut values, nv, n);
        orient(vt, v, true, false);
        // The same sequence of plane rotations must be applied to both U
        // and C^T. Stacking their rows does that in a single QR iteration.
        let mut tmp = vec![R::ZERO; n * (nu + nc)];
        let stacked = Mat::packed(&mut tmp, nu + nc, n);
        let top = stacked.sub(0, 0, nu, n);
        let bottom = stacked.sub(nu, 0, nc, n);
        top.copy_from(u);
        orient(c, bottom, true, false);
        bdsqr::bdsqr(lower, &mut buf(5)[..n], &mut buf(6), v, stacked)?;
        u.copy_from(top);
        orient(bottom, c, true, false);
        orient(v, vt, true, false);
    }
    Ok(())
}

fn reduce<T: Native + Scalar<Real: Native>>(a: &Args) {
    let (m, n) = (a.n(0), a.n(1));
    let k = m.min(n);
    let mut raw = a.buf::<T>(2);
    let mat = raw.mat(m, n, a.n(3));
    let (mut d, mut e) = (a.buf::<T::Real>(4), a.buf::<T::Real>(5));
    let (mut q, mut p) = (a.buf::<T>(6), a.buf::<T>(7));
    let (factors, q, p) = if m >= n {
        (bidiag::gebrd(mat, &mut d[..k], &mut e), &mut q, &mut p)
    } else {
        let mut data = vec![T::zero(); m * n];
        let x = Mat::packed(&mut data, n, m);
        orient(mat, x, true, false);
        let result = bidiag::gebrd(x, &mut d[..k], &mut e);
        orient(x, mat, true, false);
        (result, &mut p, &mut q)
    };
    q[..k].copy_from_slice(&factors.tauq);
    p[..k].copy_from_slice(&factors.taup);
    a.set(10, 0_i64);
}

fn basis<T: Native + Scalar<Real: Native>>(a: &Args, generate: bool) {
    let q = a.flag(0) == b'Q';
    let (side, op, pos) = if generate {
        (Side::Left, if q { Op::N } else { Op::C }, 1)
    } else {
        (a.side(1), a.op(2), 3)
    };
    let (m, n, k) = (a.n(pos), a.n(pos + 1), a.n(pos + 2));
    let order = if side == Side::Left { m } else { n };
    let skip = usize::from(if q { order < k } else { order <= k });
    let active = order - skip;
    let count = active.min(k);
    let mut storage = vec![T::zero(); active * count];
    let v = Mat::packed(&mut storage, active, count);
    {
        let mut raw = a.buf::<T>(pos + 3);
        let ld = a.n(pos + 4);
        if q {
            let x = raw.mat(order, count, ld);
            orient(x.sub(skip, 0, active, count), v, false, false);
        } else {
            let x = raw.mat(count, order, ld);
            orient(x.sub(0, skip, count, active), v, true, false);
        }
    }
    let mut raw = a.buf::<T>(if generate { pos + 3 } else { pos + 6 });
    let dest = raw.mat(m, n, a.n(if generate { pos + 4 } else { pos + 7 }));
    if generate {
        dest.fill(T::zero(), T::one());
    }
    if count > 0 {
        let rest = if side == Side::Left {
            dest.sub(skip, 0, active, n)
        } else {
            dest.sub(0, skip, m, active)
        };
        ormqr(side, op, v, &a.buf::<T>(pos + 5)[..count], rest);
    }
    a.set(a.0.len() - 1, 0_i64);
}

pub(super) fn apply<T: Native + Scalar<Real: Native>>(name: &str, a: &Args) -> Option<f64> {
    let n = |i| a.n(i);
    let buf = |i| a.buf::<T>(i);
    let real = |i| a.buf::<T::Real>(i);
    let info = a.0.len() - 1;
    match name {
        "gesdd" => {
            let (m, p) = (n(1), n(2));
            let k = m.min(p);
            let job = match a.flag(0) {
                b'N' => SvdVectors::None,
                b'S' => SvdVectors::Thin,
                b'A' => SvdVectors::Full,
                _ => return None,
            };
            let full = job == SvdVectors::Full;
            a.info(
                info,
                lapack::gesdd(
                    job,
                    buf(3).mat(m, p, n(4)),
                    &mut real(5)[..k],
                    buf(6).mat(m, if full { m } else { k }, n(7)),
                    buf(8).mat(if full { p } else { k }, p, n(9)),
                ),
            );
        }
        "gelsd" => {
            let (m, p) = (n(0), n(1));
            let rank = lapack::gelsd(
                buf(3).mat(m, p, n(4)),
                buf(5).mat(m.max(p), n(2), n(6)),
                &mut real(7)[..m.min(p)],
                a.get(8),
            );
            if let Ok(r) = rank {
                a.set(9, r as i64);
            }
            a.info(info, rank.map(|_| ()));
        }
        "lasq1" => {
            let ok = lasq::lasq1(&mut real(1)[..n(0)], &mut real(2));
            a.set(info, if ok { 0_i64 } else { 2 });
        }
        "bdsdc" | "bdsqr" => a.info(info, bidiagonal::<T::Real>(a, name == "bdsdc")),
        "gebrd" => reduce::<T>(a),
        "ungbr" | "orgbr" => basis::<T>(a, true),
        "unmbr" | "ormbr" => basis::<T>(a, false),
        _ => return None,
    }
    Some(0.0)
}
