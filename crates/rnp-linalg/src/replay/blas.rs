//! The generator uses Fortran BLAS names. Where NumPy needs only a subset
//! of a routine, compose the operation out of the same matrix kernels.

use super::*;
use crate::blas::{gemv::gemv_v, level1 as l1, level2 as l2, level3 as l3};

fn stored(uplo: Uplo, i: usize, j: usize) -> bool {
    if uplo == Uplo::Lower { i >= j } else { i <= j }
}

fn expand<T: Scalar>(uplo: Uplo, a: Mat<'_, T>, hermitian: bool) -> Vec<T> {
    let n = a.rows();
    let mut data = vec![T::zero(); n * n];
    let full = Mat::packed(&mut data, n, n);
    for j in 0..n {
        for i in 0..n {
            let x = if i == j && hermitian {
                T::from_real(a.at(i, i).re())
            } else if stored(uplo, i, j) {
                a.at(i, j)
            } else {
                a.at(j, i).conj_if(hermitian)
            };
            full.set(i, j, x);
        }
    }
    data
}

pub(super) fn apply<T: Native + Scalar<Real: Native>>(name: &str, a: &Args) -> Option<f64> {
    let n = |i| a.n(i);
    let t = |i| a.get::<T>(i);
    let real = |i| a.get::<T::Real>(i);
    let buf = |i| a.buf::<T>(i);
    let herm = name.starts_with("he");
    match name {
        "dot" | "dotc" | "dotu" => {
            let dot = if name == "dotc" { l1::dotc } else { l1::dotu };
            let z = dot(buf(1).vector(n(0), n(2)), buf(3).vector(n(0), n(4)));
            if T::COMPLEX {
                a.set(5, z);
            } else {
                return Some(z.re().to_f64());
            }
        }
        "axpy" => l1::axpy_v(t(1), buf(2).vector(n(0), n(3)), buf(4).vector(n(0), n(5))),
        "scal" => l1::scal_v(t(1), buf(2).vector(n(0), n(3))),
        "scal_real" => l1::scal_real(real(1), buf(2).vector(n(0), n(3))),
        "rot_real" => l1::rot_v(
            buf(1).vector(n(0), n(2)),
            buf(3).vector(n(0), n(4)),
            real(5),
            real(6),
        ),
        "iamax" => return Some((l1::iamax_v(buf(1).vector(n(0), n(2))) + 1) as f64),
        "asum" => {
            let mut x = buf(1);
            let v = x.vector(n(0), n(2));
            let sum = (0..v.len()).fold(T::Real::zero(), |s, i| s + v.at(i).abs1());
            return Some(sum.to_f64());
        }
        "nrm2" => return Some(l1::nrm2_v(buf(1).vector(n(0), n(2))).to_f64()),
        "gemm" => {
            let (m, k, q) = (n(2), n(4), n(3));
            let (x, y) = (a.op(0), a.op(1));
            l3::gemm_v(
                x,
                y,
                t(5),
                buf(6).op(x, m, k, n(7)),
                buf(8).op(y, k, q, n(9)),
                t(10),
                buf(11).mat(m, q, n(12)),
            );
        }
        "gemv" => {
            let (m, q) = (n(1), n(2));
            let (nx, ny) = if a.op(0) == Op::N { (q, m) } else { (m, q) };
            gemv_v(
                a.op(0),
                t(3),
                buf(4).mat(m, q, n(5)),
                buf(6).vector(nx, n(7)),
                t(8),
                buf(9).vector(ny, n(10)),
            );
        }
        "ger" | "gerc" | "geru" => {
            l2::ger(
                t(2),
                buf(3).vector(n(0), n(4)),
                buf(5).vector(n(1), n(6)),
                name == "gerc",
                buf(7).mat(n(0), n(1), n(8)),
            );
        }
        "symv" | "hemv" => {
            let m = n(1);
            let mut matrix = expand(a.uplo(0), buf(3).mat(m, m, n(4)), herm);
            gemv_v(
                Op::N,
                t(2),
                Mat::packed(&mut matrix, m, m),
                buf(5).vector(m, n(6)),
                t(7),
                buf(8).vector(m, n(9)),
            );
        }
        "symm" | "hemm" => {
            let (m, q) = (n(2), n(3));
            let left = a.side(0) == Side::Left;
            let order = if left { m } else { q };
            let mut matrix = expand(a.uplo(1), buf(5).mat(order, order, n(6)), herm);
            let x = Mat::packed(&mut matrix, order, order);
            let mut data = buf(7);
            let y = data.mat(m, q, n(8));
            let (x, y) = if left { (x, y) } else { (y, x) };
            l3::gemm_v(Op::N, Op::N, t(4), x, y, t(9), buf(10).mat(m, q, n(11)));
        }
        "her2" | "syr2" => {
            let m = n(1);
            let (mut x, mut y, mut out) = (buf(3), buf(5), buf(7));
            let (x, y, out) = (x.vector(m, n(4)), y.vector(m, n(6)), out.mat(m, m, n(8)));
            let alpha = t(2);
            for j in 0..m {
                for i in 0..m {
                    if stored(a.uplo(0), i, j) {
                        let v = out.at(i, j)
                            + x.at(i) * (alpha * y.at(j).conj_if(herm))
                            + y.at(i) * (alpha * x.at(j)).conj_if(herm);
                        out.set(
                            i,
                            j,
                            if herm && i == j {
                                T::from_real(v.re())
                            } else {
                                v
                            },
                        );
                    }
                }
            }
        }
        "herk" | "syrk" => {
            let (m, k, op) = (n(2), n(3), a.op(1));
            let mut data = buf(5);
            let x = data.op(op, m, k, n(6));
            if herm || !T::COMPLEX {
                l3::herk_v(a.uplo(0), op, real(4), x, real(7), buf(8).mat(m, m, n(9)));
            } else {
                let mut out = buf(8);
                let y = out.mat(m, m, n(9));
                // SAFETY: x and y are disjoint, bounds-checked views.
                unsafe {
                    l3::syrk(
                        a.uplo(0),
                        m,
                        k,
                        t(4),
                        l3::operand(op, x),
                        false,
                        t(7),
                        y.as_ptr(),
                        1,
                        y.ld() as isize,
                    )
                };
            }
        }
        "her2k" | "syr2k" => {
            let (m, k, op) = (n(2), n(3), a.op(1));
            let other = if op != Op::N {
                Op::N
            } else if herm {
                Op::C
            } else {
                Op::T
            };
            let (mut x, mut y, mut out) = (buf(5), buf(7), buf(10));
            let (x, y, out) = (
                x.op(op, m, k, n(6)),
                y.op(op, m, k, n(8)),
                out.mat(m, m, n(11)),
            );
            let beta = if herm { T::from_real(real(9)) } else { t(9) };
            let mut tmp = vec![T::zero(); m * m];
            let z = Mat::packed(&mut tmp, m, m);
            l3::gemm_v(op, other, t(4), x, y, T::zero(), z);
            l3::gemm_v(op, other, t(4).conj_if(herm), y, x, T::one(), z);
            for j in 0..m {
                for i in 0..m {
                    if stored(a.uplo(0), i, j) {
                        let v = z.at(i, j) + beta * out.at(i, j);
                        out.set(
                            i,
                            j,
                            if herm && i == j {
                                T::from_real(v.re())
                            } else {
                                v
                            },
                        );
                    }
                }
            }
        }
        "trsv" | "trmv" => {
            let f = if name == "trmv" { l2::trmv } else { l3::trsv_v };
            f(
                a.uplo(0),
                a.op(1),
                a.diag(2),
                buf(4).mat(n(3), n(3), n(5)),
                buf(6).vector(n(3), n(7)),
            );
        }
        "trmm" | "trsm" => {
            let (m, q) = (n(4), n(5));
            let order = if a.side(0) == Side::Left { m } else { q };
            let mut x = buf(7);
            let mut y = buf(9);
            let (x, y) = (x.mat(order, order, n(8)), y.mat(m, q, n(10)));
            let f = if name == "trmm" { l3::trmm } else { l3::trsm };
            // SAFETY: the two views are disjoint and span the requested matrices.
            unsafe {
                f(
                    a.side(0),
                    a.uplo(1),
                    a.op(2),
                    a.diag(3),
                    m,
                    q,
                    t(6),
                    x.as_ptr(),
                    x.ld(),
                    y.as_ptr(),
                    y.ld(),
                )
            };
        }
        _ => return None,
    }
    Some(0.0)
}
