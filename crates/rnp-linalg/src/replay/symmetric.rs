//! Symmetric and Hermitian reduction, tridiagonal iteration, and
//! the secular equations shared with the singular value decomposition.
use super::*;
use crate::blas::level3::gemm_v;
use crate::lapack::{self, householder::ormqr, secular, stedc, steqr, tridiag};
use factor::orient;

fn iterate<T: Scalar>(
    routine: &str,
    mode: u8,
    d: &mut [T::Real],
    e: &mut [T::Real],
    z: Mat<'_, T>,
) -> Result<(), lapack::Error> {
    let n = d.len();
    if mode == b'N' {
        return if routine == "stedc" {
            steqr::sterf(d, e)
        } else {
            steqr::steqr::<T>(d, e, Mat::new(&mut [], 0, n, 0))
        };
    }
    if mode == b'I' {
        z.fill(T::zero(), T::one());
    }
    if routine == "steqr" || n <= stedc::SMLSIZ {
        return steqr::steqr(d, e, z);
    }
    let mut real = vec![T::Real::ZERO; n * n];
    let q = Mat::packed(&mut real, n, n);
    stedc::stedc(d, e, q)?;
    let mut values: Vec<_> = real.into_iter().map(T::from_real).collect();
    let v = Mat::packed(&mut values, n, n);
    if mode == b'V' {
        let mut data = vec![T::zero(); n * n];
        let w = Mat::packed(&mut data, n, n);
        gemm_v(Op::N, Op::N, T::one(), z, v, T::zero(), w);
        z.copy_from(w);
    } else {
        z.copy_from(v);
    }
    Ok(())
}

fn reduce<T: Native + Scalar<Real: Native>>(name: &str, a: &Args) {
    let (upper, n) = (a.uplo(0) == Uplo::Upper, a.n(1));
    let panel = name == "latrd";
    let base = if panel { 3 } else { 2 };
    let mut input = a.buf::<T>(base);
    let x = input.mat(n, n, a.n(base + 1));
    // Reversing both axes maps the upper triangle to the lower triangle
    // without conjugating its entries. Undo the permutation on all outputs.
    let mut storage = vec![T::zero(); n * n];
    let m = Mat::packed(&mut storage, n, n);
    orient(x, m, false, upper);
    let mut e = a.buf::<T::Real>(5);
    let mut tau = a.buf::<T>(6);
    let len = n.saturating_sub(1);
    if panel {
        let k = a.n(2);
        let mut temp = vec![T::zero(); n * k];
        let w = Mat::packed(&mut temp, n, k);
        assert!(k <= lapack::householder::NB && k <= n);
        tridiag::latrd(m, &mut e, &mut tau, w);
        // In xLATRD(U), the diagonal of the very last column never
        // goes through the panel update. Keep its original imaginary part.
        if upper && n != 0 && T::COMPLEX {
            m.set(0, 0, x.at(n - 1, n - 1));
        }
        orient(w, a.buf::<T>(7).mat(n, k, a.n(8)), false, upper);
    } else {
        let mut d = a.buf::<T::Real>(4);
        let kernel = if name.ends_with("td2") {
            tridiag::hetd2
        } else {
            tridiag::hetrd
        };
        kernel(m, &mut d[..n], &mut e[..len], &mut tau[..len]);
        if upper {
            d[..n].reverse();
        }
        a.set(a.0.len() - 1, 0_i64);
    }
    if upper {
        e[..len].reverse();
        tau[..len].reverse();
    }
    orient(m, x, false, upper);
}

fn apply_reduction<T: Native + Scalar<Real: Native>>(a: &Args) {
    let (side, upper, op, m, n) = (a.side(0), a.uplo(1) == Uplo::Upper, a.op(2), a.n(3), a.n(4));
    let q = if side == Side::Left { m } else { n };
    if q > 1 {
        let mut data = vec![T::zero(); q * q];
        let v = Mat::packed(&mut data, q, q);
        orient(a.buf::<T>(5).mat(q, q, a.n(6)), v, false, upper);
        let mut tau = a.buf::<T>(7)[..q - 1].to_vec();
        if upper {
            tau.reverse();
        }
        let mut out = a.buf::<T>(8);
        let dest = out.mat(m, n, a.n(9));
        let mut tmp = vec![T::zero(); m * n];
        let c = Mat::packed(&mut tmp, m, n);
        orient(dest, c, false, upper);
        let rest = if side == Side::Left {
            c.sub(1, 0, m - 1, n)
        } else {
            c.sub(0, 1, m, n - 1)
        };
        ormqr(side, op, v.sub(1, 0, q - 1, q - 1), &tau, rest);
        orient(c, dest, false, upper);
    }
    a.set(12, 0_i64);
}

fn root<R: Native + crate::Real>(name: &str, a: &Args) {
    let r = |i| a.get::<R>(i);
    let buf = |i| a.buf::<R>(i);
    let value = if name == "laed6" {
        let triple = |i| buf(i)[..3].try_into().unwrap();
        secular::laed6(a.n(0) == 2, a.n(1) != 0, r(2), triple(3), triple(4), r(5))
    } else {
        let (n, i) = (a.n(0), a.n(1) - 1);
        let (d, z, mut delta) = (buf(2), buf(3), buf(4));
        if name == "lasd4" {
            secular::lasd4(i, &d[..n], &z[..n], &mut delta[..n], r(5), &mut buf(7)[..n])
        } else {
            secular::laed4(i, &d[..n], &z[..n], &mut delta[..n], r(5))
        }
    };
    if let Some(x) = value {
        a.set(6, x);
    }
    a.set(a.0.len() - 1, i64::from(value.is_none()));
}

pub(super) fn apply<T: Native + Scalar<Real: Native>>(name: &str, a: &Args) -> Option<f64> {
    let buf = |i| a.buf::<T::Real>(i);
    match name {
        "sterf" => {
            let n = a.n(0);
            a.info(
                3,
                steqr::sterf(&mut buf(1)[..n], &mut buf(2)[..n.saturating_sub(1)]),
            );
        }
        "steqr" | "stedc" => {
            let n = a.n(1);
            a.info(
                a.0.len() - 1,
                iterate(
                    name,
                    a.flag(0),
                    &mut buf(2)[..n],
                    &mut buf(3)[..n.saturating_sub(1)],
                    a.buf::<T>(4).mat(n, n, a.n(5)),
                ),
            );
        }
        "laed4" | "laed6" | "lasd4" => root::<T::Real>(name, a),
        "hetrd" | "hetd2" | "sytrd" | "sytd2" | "latrd" => reduce::<T>(name, a),
        "unmtr" | "ormtr" => apply_reduction::<T>(a),
        _ => return None,
    }
    Some(0.0)
}
