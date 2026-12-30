//! Auxiliary LAPACK records. Keep the mutable pair returned by xLASSQ
//! as well as the norms, so the scaling decisions remain observable.

use super::*;
use crate::Real;
use crate::blas::level1::Blue;
use crate::lapack::{householder as hh, rotations as rot, stedc, steqr};

fn scalars<R: Real + Native>(name: &str, a: &Args) -> Option<f64> {
    let x = |i| a.get::<R>(i);
    let put = |i: usize, parts: &[R]| {
        for (j, &v) in parts.iter().enumerate() {
            a.set(i + j, v);
        }
    };
    match name {
        "lapy2" => return Some(hh::lapy2(x(0), x(1)).to_f64()),
        "lapy3" => return Some(hh::lapy3(x(0), x(1), x(2)).to_f64()),
        "las2" => {
            let (lo, hi) = rot::las2(x(0), x(1), x(2));
            put(3, &[lo, hi]);
        }
        "lasv2" => {
            let z = rot::lasv2(x(0), x(1), x(2));
            put(3, &[z.ssmin, z.ssmax, z.snr, z.csr, z.snl, z.csl]);
        }
        "lae2" => {
            let (lo, hi) = rot::lae2(x(0), x(1), x(2));
            put(3, &[lo, hi]);
        }
        "laev2" => {
            let (lo, hi, c, s) = rot::laev2(x(0), x(1), x(2));
            put(3, &[lo, hi, c, s]);
        }
        "lartg" => {
            let (c, s, r) = rot::lartg(x(0), x(1));
            put(2, &[c, s, r]);
        }
        "ladiv" => {
            let (p, q) = hh::ladiv_parts(x(0), x(1), x(2), x(3));
            put(4, &[p, q]);
        }
        "ilaenv" => {
            // The port chooses its own crossover sizes. Report those actual
            // thresholds, including when they differ from the wheel.
            let routine = a.0[1].borrow();
            return Some(match a.n(0) {
                1 => hh::NB,
                2 => 2, // one reflector alone is unblocked
                3 => match &routine[1..] {
                    b"GEHRD" => crate::lapack::hessenberg::NX,
                    b"GEBRD" => crate::lapack::bidiag::NX,
                    _ => hh::NB,
                },
                9 => stedc::SMLSIZ,
                _ => return None,
            } as f64);
        }
        "lamch" => {
            let double = R::MANTISSA_DIGITS == 53;
            return Some(match a.flag(0) {
                b'E' => R::EPS.to_f64(),
                b'P' => R::PREC.to_f64(),
                b'S' | b'U' => R::SAFE_MIN.to_f64(),
                b'B' => 2.0,
                b'O' => R::MAX.to_f64(),
                b'N' => R::MANTISSA_DIGITS as f64,
                b'M' => {
                    if double {
                        -1021.0
                    } else {
                        -125.0
                    }
                }
                b'L' => {
                    if double {
                        1024.0
                    } else {
                        128.0
                    }
                }
                b'R' => 1.0,
                _ => return None,
            });
        }
        "lasrt" => {
            steqr::sort(a.flag(0) == b'D', &mut a.buf::<R>(2)[..a.n(1)]);
            a.set(3, 0_i64);
        }
        "lamrg" => {
            let first = a.n(0);
            let count = first + a.n(1);
            let mut data = a.buf::<R>(2)[..count].to_vec();
            let flip = a.get::<i64>(3) < 0;
            if flip {
                data[..first].reverse();
            }
            let mut indices = vec![0; count];
            stedc::lamrg(first, &data, a.get::<i64>(4) < 0, &mut indices);
            for (slot, i) in a.buf::<i64>(5).iter_mut().zip(indices) {
                *slot = if flip && i < first { first - i } else { i + 1 } as i64;
            }
        }
        _ => return None,
    }
    Some(0.0)
}

fn squares<T: Scalar>(x: Vct<'_, T>, mut scale: T::Real, mut sum: T::Real) -> (T::Real, T::Real) {
    let (zero, one) = (T::Real::ZERO, T::Real::ONE);
    if scale.is_nan() || sum.is_nan() {
        return (scale, sum);
    }
    if sum == zero {
        scale = one;
    }
    if scale == zero {
        scale = one;
        sum = zero;
    }
    if x.is_empty() {
        return (scale, sum);
    }
    let b = Blue::<T::Real>::new();
    let (mut small, mut medium, mut big) = (zero, zero, zero);
    for i in 0..x.len() {
        let v = x.at(i);
        for part in &[v.re(), v.im()][..T::PARTS] {
            let y = Float::abs(*part);
            if y > b.big {
                let z = y * b.big_scale;
                big += z * z;
            } else if y < b.small {
                if big == zero {
                    let z = y * b.small_scale;
                    small += z * z;
                }
            } else {
                medium += y * y;
            }
        }
    }
    if sum > zero {
        let y = scale * sum.sqrt();
        if y > b.big {
            if scale > one {
                let q = scale * b.big_scale;
                big += q * (q * sum);
            } else {
                big += scale * (scale * (b.big_scale * (b.big_scale * sum)));
            }
        } else if y < b.small {
            if big == zero {
                if scale < one {
                    let q = scale * b.small_scale;
                    small += q * (q * sum);
                } else {
                    small += scale * (scale * (b.small_scale * (b.small_scale * sum)));
                }
            }
        } else {
            medium += scale * (scale * sum);
        }
    }
    if big > zero {
        big += (medium * b.big_scale) * b.big_scale;
        (one / b.big_scale, big)
    } else if small > zero {
        if medium > zero || medium.is_nan() {
            let (x, y) = (medium.sqrt(), small.sqrt() / b.small_scale);
            let (lo, hi) = if x < y { (x, y) } else { (y, x) };
            let q = lo / hi;
            (one, (hi * hi) * (one + q * q))
        } else {
            (one / b.small_scale, small)
        }
    } else {
        (one, medium)
    }
}

fn maximum<R: Real>(x: impl Iterator<Item = R>) -> R {
    x.fold(R::ZERO, |a, b| if b > a || b.is_nan() { b } else { a })
}

fn range(uplo: u8, m: usize, j: usize) -> std::ops::Range<usize> {
    match uplo {
        b'L' => j.min(m)..m,
        b'U' => 0..(j + 1).min(m),
        b'H' => 0..(j + 2).min(m),
        _ => 0..m,
    }
}

fn norm<T: Scalar>(kind: u8, uplo: u8, herm: bool, mat: Mat<'_, T>) -> T::Real {
    let (m, n) = (mat.rows(), mat.cols());
    let symmetric = uplo == b'U' || uplo == b'L';
    let (one, zero) = (T::Real::ONE, T::Real::ZERO);
    if kind == b'F' {
        let (mut scale, mut sum) = (zero, one);
        for j in 0..n {
            let r = match uplo {
                b'U' => 0..j,
                b'L' => j + 1..m,
                _ => 0..m,
            };
            if !r.is_empty() {
                (scale, sum) = squares(mat.col_at(r.start, j, r.len()), scale, sum);
            }
        }
        if symmetric {
            sum += sum;
            if herm {
                let mut d: Vec<_> = (0..m).map(|i| mat.at(i, i).re()).collect();
                (scale, sum) = squares(Vct::new(&mut d), scale, sum);
            } else {
                (scale, sum) = squares(mat.diag(), scale, sum);
            }
        }
        return scale * sum.sqrt();
    }
    let mut sums = vec![zero; if kind == b'O' { n } else { m }];
    for j in 0..n {
        for i in range(uplo, m, j) {
            let x = mat.at(i, j);
            let v = if i == j && herm {
                Float::abs(x.re())
            } else {
                x.modulus()
            };
            match kind {
                b'M' => {
                    if v > sums[i] || v.is_nan() {
                        sums[i] = v;
                    }
                }
                b'O' => sums[j] += v,
                _ => {
                    sums[i] += v;
                    if symmetric && i != j {
                        sums[j] += v;
                    }
                }
            }
        }
    }
    maximum(sums.into_iter())
}

fn lanst<R: Real>(kind: u8, d: &mut [R], e: &mut [R]) -> R {
    let abs = |v: &R| Float::abs(*v);
    match kind {
        b'M' => maximum(d.iter().chain(e.iter()).map(abs)),
        b'F' => {
            let (scale, sum) = squares(Vct::new(e), R::ZERO, R::ONE);
            let (scale, sum) = squares(Vct::new(d), scale, sum + sum);
            scale * sum.sqrt()
        }
        _ => maximum(d.iter().enumerate().map(|(i, v)| {
            let mut value = abs(v);
            if i > 0 {
                value += abs(&e[i - 1]);
            }
            if i < e.len() {
                value += abs(&e[i]);
            }
            value
        })),
    }
}

fn lasr<T: Scalar>(
    side: Side,
    pivot: u8,
    direct: u8,
    c: &[T::Real],
    s: &[T::Real],
    mat: Mat<'_, T>,
) {
    let left = side == Side::Left;
    let (m, n) = if left {
        (mat.rows(), mat.cols())
    } else {
        (mat.cols(), mat.rows())
    };
    let view = |i| if left { mat.row(i) } else { mat.col(i) };
    for pos in 0..m.saturating_sub(1) {
        let j = if direct == b'F' { pos } else { m - 2 - pos };
        let (c, s) = (c[j], s[j]);
        if c == T::Real::ONE && s == T::Real::ZERO {
            continue;
        }
        let (u, v) = match pivot {
            b'T' => (0, j + 1),
            b'B' => (j, m - 1),
            _ => (j, j + 1),
        };
        let (x, y) = (view(u), view(v));
        for k in 0..n {
            let (a, b) = (x.at(k), y.at(k));
            x.set(k, a.mul_real(c) + b.mul_real(s));
            y.set(k, b.mul_real(c) - a.mul_real(s));
        }
    }
}

pub(super) fn apply<T: Native + Scalar<Real: Native>>(name: &str, a: &Args) -> Option<f64> {
    let n = |i| a.n(i);
    let buf = |i| a.buf::<T>(i);
    let re = |i| a.get::<T::Real>(i);
    match name {
        "lartg" if T::COMPLEX => {
            let (c, s, r) = rot::lartg_complex(a.get::<T>(0), a.get::<T>(1));
            a.set(2, c);
            a.set(3, s);
            a.set(4, r);
        }
        "lange" => {
            return Some(norm(a.flag(0), b'A', false, buf(3).mat(n(1), n(2), n(4))).to_f64());
        }
        "lansy" | "lanhe" => {
            return Some(
                norm(
                    a.flag(0),
                    a.flag(1),
                    name == "lanhe",
                    buf(3).mat(n(2), n(2), n(4)),
                )
                .to_f64(),
            );
        }
        "lanst" => {
            return Some(
                lanst(
                    a.flag(0),
                    &mut a.buf::<T::Real>(2)[..n(1)],
                    &mut a.buf::<T::Real>(3)[..n(1).saturating_sub(1)],
                )
                .to_f64(),
            );
        }
        "lassq" => {
            let (scale, sum) = squares(buf(1).vector(n(0), n(2)), re(3), re(4));
            a.set(3, scale);
            a.set(4, sum);
        }
        "lascl" => {
            let (m, k) = (n(5), n(6));
            let mut data = buf(7);
            let mat = data.mat(m, k, n(8));
            rot::lascl(re(3), re(4), |mult| {
                for j in 0..k {
                    let r = range(a.flag(0), m, j);
                    if !r.is_empty() {
                        rot::scale_fully(mat.col_at(r.start, j, r.len()), mult);
                    }
                }
            });
            a.set(9, 0_i64);
        }
        "laset" | "lacpy" => {
            let (m, k) = (n(1), n(2));
            let src_value = if name == "laset" {
                a.get::<T>(3)
            } else {
                T::zero()
            };
            let mut src = buf(3);
            let src = (name == "lacpy").then(|| src.mat(m, k, n(4)));
            let mut data = buf(5);
            let mat = data.mat(m, k, n(6));
            for j in 0..k {
                for i in range(a.flag(0), m, j) {
                    let v = if let Some(source) = src {
                        source.at(i, j)
                    } else if i == j {
                        a.get(4)
                    } else {
                        src_value
                    };
                    mat.set(i, j, v);
                }
            }
        }
        "laswp" => {
            let (m, k) = (n(2), n(0));
            let mut data = buf(1);
            let mat = data.mat(m, k, m);
            let piv = a.buf::<i64>(5);
            let (start, end) = (n(3) - 1, n(4));
            for q in start..end {
                let i = if a.get::<i64>(6) > 0 {
                    q
                } else {
                    end - 1 - (q - start)
                };
                let p = (piv[i] - 1) as usize;
                for j in 0..k {
                    let x = mat.at(i, j);
                    mat.set(i, j, mat.at(p, j));
                    mat.set(p, j, x);
                }
            }
        }
        "ilalr" | "ilalc" => {
            let (m, k) = (n(0), n(1));
            let mut data = buf(2);
            let mat = data.mat(m, k, n(3));
            let mut last = 0;
            for j in 0..k {
                for i in 0..m {
                    if mat.at(i, j) != T::zero() {
                        last = last.max(if name == "ilalr" { i + 1 } else { j + 1 });
                    }
                }
            }
            return Some(last as f64);
        }
        "lasr" => lasr(
            a.side(0),
            a.flag(1),
            a.flag(2),
            &a.buf::<T::Real>(5),
            &a.buf::<T::Real>(6),
            buf(7).mat(n(3), n(4), n(8)),
        ),
        "rot" => {
            let (c, s) = (re(5), a.get::<T>(6));
            let (mut u, mut v) = (buf(1), buf(3));
            let (x, y) = (u.vector(n(0), n(2)), v.vector(n(0), n(4)));
            for i in 0..x.len() {
                let (l, r) = (x.at(i), y.at(i));
                x.set(i, l.mul_real(c) + r * s);
                y.set(i, r.mul_real(c) - l * s.conj());
            }
        }
        "lacgv" => {
            let mut data = buf(1);
            let x = data.vector(n(0), n(2));
            for i in 0..x.len() {
                x.set(i, x.at(i).conj());
            }
        }
        _ => return scalars::<T::Real>(name, a),
    }
    Some(0.0)
}
