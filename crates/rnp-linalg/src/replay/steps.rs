//! Small systems and the separate balancing, Hessenberg and Schur steps.
//! The original driver uses column-major ILP64 storage, sometimes with
//! extra rows in arrays of order one.

use super::*;
use crate::Real;
use crate::lapack::{hessenberg as hess, householder as hh, hqr, trevc};
use factor::orient;

fn small<R: Native + Real>(name: &str, a: &Args) {
    let n = |i| a.n(i);
    let buf = |i| a.buf::<R>(i);
    let val = |i| a.get::<R>(i);
    let mut perturbed = false;
    match name {
        "lanv2" => {
            let h = hqr::real::lanv2(val(0), val(1), val(2), val(3));
            let [w, v] = h.eigenvalues;
            for (i, x) in [h.a, h.b, h.c, h.d, w.re, w.im, v.re, v.im, h.cs, h.sn]
                .into_iter()
                .enumerate()
            {
                a.set(i, x);
            }
        }
        "laln2" => {
            let (m, k) = (n(1), n(2));
            assert!(m <= 2 && k <= 2);
            let mut data = buf(5);
            let mat = data.mat(m, m, n(6));
            if n(0) != 0 && m == 2 {
                let v = mat.at(0, 1);
                mat.set(0, 1, mat.at(1, 0));
                mat.set(1, 0, v);
            }
            let mut right = buf(9);
            let b = right.mat(m, k, n(10));
            let mut rhs = [[R::ZERO; 2]; 2];
            for (i, row) in rhs.iter_mut().enumerate().take(m) {
                for (j, x) in row.iter_mut().enumerate().take(k) {
                    *x = b.at(i, j);
                }
            }
            let (x, scale, norm) =
                trevc::laln2(mat, rhs, k == 2, val(3), val(11), val(12), &mut perturbed);
            let mut out = buf(13);
            let dst = out.mat(m, k, n(14));
            for (i, row) in x.iter().enumerate().take(m) {
                for (j, &v) in row.iter().enumerate().take(k) {
                    dst.set(i, j, v);
                }
            }
            if n(0) != 0 && m == 2 {
                let v = mat.at(0, 1);
                mat.set(0, 1, mat.at(1, 0));
                mat.set(1, 0, v);
            }
            a.set(15, scale);
            a.set(16, norm);
            a.set(17, i64::from(perturbed));
        }
        "lasy2" => {
            let (m, k) = (n(3), n(4));
            let (mut l, mut r, mut b, mut data) = (buf(5), buf(7), buf(9), buf(12));
            let (l, r, b, x) = (
                l.mat(m, m, n(6)),
                r.mat(k, k, n(8)),
                b.mat(m, k, n(10)),
                data.mat(m, k, n(13)),
            );
            let mut norm = R::ZERO;
            let scale = if m == 1 && k == 1 {
                let min = R::SAFE_MIN / R::PREC;
                let mut delta = l.at(0, 0) - r.at(0, 0);
                if Float::abs(delta) <= min {
                    perturbed = true;
                    delta = min;
                }
                let rhs = b.at(0, 0);
                let factor = if min * Float::abs(rhs) > Float::abs(delta) {
                    R::ONE / Float::abs(rhs)
                } else {
                    R::ONE
                };
                let v = (rhs * factor) / delta;
                norm = Float::abs(v);
                x.set(0, 0, v);
                factor
            } else {
                let (scale, values) = hqr::trexc::lasy2(l, r, b, &mut perturbed);
                for (i, row) in values.iter().enumerate().take(m) {
                    let mut sum = R::ZERO;
                    for (j, &v) in row.iter().enumerate().take(k) {
                        x.set(i, j, v);
                        sum += Float::abs(v);
                    }
                    norm = Float::max(norm, sum);
                }
                scale
            };
            a.set(11, scale);
            a.set(14, norm);
            a.set(15, i64::from(perturbed));
        }
        _ => unreachable!(),
    }
}

fn balance<T: Native + Scalar<Real: Native>>(a: &Args) {
    let job = a.flag(0);
    let n = a.n(1);
    let v = hess::balance(
        a.buf::<T>(2).mat(n, n, a.n(3)),
        matches!(job, b'B' | b'P'),
        matches!(job, b'B' | b'S'),
    );
    a.set(4, (v.lo + 1) as i64);
    a.set(5, v.hi as i64);
    let mut out = a.buf::<T::Real>(6);
    for i in 0..n {
        out[i] = if (v.lo..v.hi).contains(&i) {
            v.scale[i]
        } else {
            T::Real::from_usize(v.swaps[i] + 1)
        };
    }
    a.set(7, 0_i64);
}
fn restore<T: Native + Scalar<Real: Native>>(a: &Args) {
    let (job, side, n, lo, hi) = (a.flag(0), a.flag(1), a.n(2), a.n(3) - 1, a.n(4));
    let factors = a.buf::<T::Real>(5);
    let mut data = a.buf::<T>(7);
    let v = data.mat(n, a.n(6), a.n(8));
    let mut b = hess::Balance {
        lo,
        hi,
        scale: vec![T::Real::ONE; n],
        swaps: (0..n).collect(),
    };
    if matches!(job, b'B' | b'S') {
        for i in lo..hi {
            b.scale[i] = if side == b'R' {
                factors[i]
            } else {
                T::Real::ONE / factors[i]
            };
        }
    }
    if matches!(job, b'B' | b'P') {
        for i in (0..lo).chain(hi..n) {
            b.swaps[i] = factors[i].to_f64() as usize - 1;
        }
    }
    b.restore(v);
    a.set(9, 0_i64);
}

fn hessenberg<T: Native + Scalar<Real: Native>>(name: &str, a: &Args) {
    let n = |i| a.n(i);
    let buf = |i| a.buf::<T>(i);
    match name {
        "gehrd" | "gehd2" => hess::gehrd(buf(3).mat(n(0), n(0), n(4)), n(1) - 1, n(2), &mut buf(5)),
        "lahr2" => {
            let (q, k, nb) = (n(0), n(1), n(2));
            assert!(nb <= hh::NB);
            hess::lahr2(
                buf(3).mat(q, q - k + 1, n(4)),
                k,
                &mut buf(5),
                buf(6).mat(nb, nb, n(7)),
                buf(8).mat(q, nb, n(9)),
            );
            return;
        }
        "orghr" | "unghr" => {
            let q = n(0);
            let mut copy = buf(3).to_vec();
            hess::orghr(
                Mat::new(&mut copy, q, q, n(4)),
                n(1) - 1,
                n(2),
                &buf(5),
                buf(3).mat(q, q, n(4)),
            );
        }
        "ormhr" | "unmhr" => {
            let (side, m, k, lo, hi) = (a.side(0), n(2), n(3), n(4), n(5));
            let q = if side == Side::Left { m } else { k };
            if hi > lo {
                let r = hi - lo;
                let mut raw = buf(6);
                let v = raw.mat(q, q, n(7)).sub(lo, lo - 1, r, r);
                let mut out = buf(9);
                let c = out.mat(m, k, n(10));
                let part = if side == Side::Left {
                    c.sub(lo, 0, r, k)
                } else {
                    c.sub(0, lo, m, r)
                };
                hh::ormqr(side, a.op(1), v, &buf(8)[lo - 1..hi - 1], part);
            }
        }
        _ => unreachable!(),
    }
    a.set(a.0.len() - 1, 0_i64);
}

fn reordered<R: Native + Real>(a: &Args, single: bool) {
    let n = a.n(1);
    let (mut t, mut v) = (a.buf::<R>(2), a.buf::<R>(4));
    let (t, v) = (t.mat(n, n, a.n(3)), v.mat(n, n, a.n(5)));
    let start = a.n(6) - 1;
    let ok = if single {
        hqr::trexc::laexc(t, v, start, a.n(7), a.n(8))
    } else {
        let first = if start > 0 && t.at(start, start - 1) != R::ZERO {
            start - 1
        } else {
            start
        };
        let (last, ok) = hqr::trexc::trexc(t, v, start, a.n(7) - 1);
        a.set(6, (first + 1) as i64);
        a.set(7, (last + 1) as i64);
        ok
    };
    a.set(a.0.len() - 1, i64::from(!ok));
}

fn latrs<T: Native + Scalar<Real: Native>>(a: &Args) {
    let (uplo, op, diag, n) = (a.uplo(0), a.op(1), a.diag(2), a.n(4));
    let mut data = a.buf::<T>(5);
    let src = data.mat(n, n, a.n(6));
    let mut raw = vec![T::zero(); n * n];
    let upper = Mat::packed(&mut raw, n, n);
    let reverse = (uplo == Uplo::Lower) ^ (op != Op::N);
    let mut norm = a.buf::<T::Real>(9);
    for j in 0..n {
        let mut sum = T::Real::ZERO;
        for i in 0..n {
            if (uplo == Uplo::Lower && i < j) || (uplo == Uplo::Upper && i > j) {
                continue;
            }
            let v = if i == j && diag == Diag::Unit {
                T::one()
            } else {
                src.at(i, j)
            };
            if i != j {
                sum += v.abs1();
            }
            let (r, c) = if op == Op::N { (i, j) } else { (j, i) };
            let (r, c) = if reverse {
                (n - 1 - r, n - 1 - c)
            } else {
                (r, c)
            };
            upper.set(r, c, v.conj_if(op == Op::C));
        }
        norm[j] = sum;
    }
    let mut x = a.buf::<T>(7);
    let x = &mut x[..n];
    if reverse {
        x.reverse();
    }
    let scale = trevc::latrs(upper, Vct::new(x), &trevc::norms_above(upper));
    if reverse {
        x.reverse();
    }
    a.set(8, scale);
    a.set(10, 0_i64);
}

fn triangular<T: Native + Scalar>(a: &Args, kernel: fn(Mat<'_, T>, Mat<'_, T>)) {
    let (mode, side, n) = (a.flag(1), a.flag(0), a.n(3));
    let mut data = a.buf::<T>(4);
    let t = data.mat(n, n, a.n(5));
    let mut selected = a.buf::<i64>(2);
    let mut columns = Vec::new();
    let mut start = 0;
    while start < n {
        let pair = !T::COMPLEX && start + 1 < n && t.at(start + 1, start) != T::zero();
        let width = 1 + usize::from(pair);
        if mode != b'S' || selected[start] != 0 || (pair && selected[start + 1] != 0) {
            columns.push((start, width));
            if mode == b'S' && pair {
                selected[start] = 1;
                selected[start + 1] = 0;
            }
        }
        start += width;
    }
    for (left, pos) in [(true, 6), (false, 8)] {
        if side != b'B' && left != (side == b'L') {
            continue;
        }
        let mut out = a.buf::<T>(pos);
        let dest = out.mat(n, n, a.n(pos + 1));
        let mut matrix = vec![T::zero(); n * n];
        let mut tmp = vec![T::zero(); n * n];
        let (h, v) = (Mat::packed(&mut matrix, n, n), Mat::packed(&mut tmp, n, n));
        // J T^H J is again upper quasi-triangular. Start the back
        // transformation with Q J, undoing J on the resulting vectors.
        orient(t, h, left, left);
        for j in 0..n {
            let k = if left { n - j - 1 } else { j };
            if mode == b'B' {
                v.col(j).copy_from(dest.col(k));
            } else {
                v.set(k, j, T::one());
            }
        }
        kernel(h, v);
        let mut written = 0;
        for &(j, width) in &columns {
            let first = if left { n - j - width } else { j };
            for c in 0..width {
                for i in 0..n {
                    let x = v.at(i, first + c);
                    dest.set(i, written + c, if left && c == 1 { -x } else { x });
                }
            }
            written += width;
        }
        a.set(11, written as i64);
    }
    a.set(a.0.len() - 1, 0_i64);
}

pub(super) fn apply<T: Native + Scalar<Real: Native>>(name: &str, a: &Args) -> Option<f64> {
    let n = |i| a.n(i);
    let buf = |i| a.buf::<T>(i);
    match name {
        "iparmq" => {
            let (shifts, window) = hqr::recommended(n(5) - n(4) + 1);
            return Some(match n(0) {
                12 => hqr::NMIN,
                13 => window,
                14 => hqr::NIBBLE,
                15 => shifts,
                16 => {
                    if shifts >= 14 {
                        2
                    } else {
                        0
                    }
                }
                _ => return None,
            } as f64);
        }
        "lanv2" | "laln2" | "lasy2" => small::<T::Real>(name, a),
        "laqr1" => {
            let (s1, s2, pos) = if T::COMPLEX {
                (a.get(3), a.get(4), 5)
            } else {
                (
                    Complex::new(a.get(3), a.get(4)),
                    Complex::new(a.get(5), a.get(6)),
                    7,
                )
            };
            let mut raw = buf(1);
            let h = raw.mat(n(0), n(0), n(2));
            let column = match n(0) {
                2 => hqr::sweep::laqr1::<T, 2>(h, 0, s1, s2),
                3 => hqr::sweep::laqr1::<T, 3>(h, 0, s1, s2),
                _ => return None,
            };
            buf(pos)[..n(0)].copy_from_slice(&column[..n(0)]);
        }
        "gebal" => balance::<T>(a),
        "gebak" => restore::<T>(a),
        "lahr2" | "gehd2" | "gehrd" | "orghr" | "unghr" | "ormhr" | "unmhr" => {
            hessenberg::<T>(name, a)
        }
        "trexc" if T::COMPLEX => {
            let q = n(1);
            hqr::complex::trexc(
                buf(2).mat(q, q, n(3)),
                buf(4).mat(q, q, n(5)),
                n(6) - 1,
                n(7) - 1,
            );
            a.set(8, 0_i64);
        }
        "trexc" | "laexc" => reordered::<T::Real>(a, name == "laexc"),
        "latrs" => latrs::<T>(a),
        "trevc3" if T::COMPLEX => triangular::<T>(a, trevc::trevc_complex),
        "trevc3" => triangular::<T::Real>(a, trevc::trevc_real),
        _ => return None,
    }
    Some(0.0)
}
