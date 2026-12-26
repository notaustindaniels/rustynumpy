//! The parts of the QR algorithm that are special to real matrices
//! (`f2c_{s,d}_lapack.c`: `?lahqr`, `?laqr1` and parts of `?laqr0`, `?laqr3`, `?laqr5`).

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Vector};

use super::params::KEXSH;
use super::reflect::{left2, left3, right2, right3};
use super::reorder::trexc_real;
use super::small::lanv2;
use super::subdiagonal_is_small;
use crate::lapack::householder::larfg;
use crate::lapack::util::{eps, lapy2, prec, real, safmin};

/// [`super::lahqr`] for real types.
pub(super) unsafe fn lahqr<R: RealScalar, C: BlasScalar<Real = R>>(
    wantt: bool,
    h: Mat<R>,
    ilo: usize,
    ihi: usize,
    w: &mut [C],
    z: Option<Mat<R>>,
) -> usize {
    let n = h.order();
    let (zero, one) = (R::ZERO, R::ONE);
    if n == 0 {
        return 0;
    }
    if ilo + 1 == ihi {
        w[ilo] = C::from_real(h.at(ilo, ilo));
        return 0;
    }
    super::clear_below_subdiagonal(h, ilo, ihi);
    let nh = ihi - ilo;
    let ulp = prec::<R>();
    let smlnum = safmin::<R>() * (R::from_usize(nh) / ulp);
    let itmax = 30 * nh.max(10);
    // `end` is LAPACK's I: the eigenvalues from there on have converged.
    let mut end = ihi;
    while end > ilo {
        let i = end - 1;
        let mut l = ilo;
        let mut converged = false;
        for its in 0..=itmax {
            // Look for a small subdiagonal element.
            l = (l + 1..=i)
                .rev()
                .find(|&k| subdiagonal_is_small(h, k, ilo, ihi, smlnum))
                .unwrap_or(l);
            if l > ilo {
                h.set(l, l - 1, zero);
            }
            if l + 1 >= i {
                converged = true;
                break;
            }
            // The rows and columns to transform.
            let (i1, i2) = if wantt { (0, n) } else { (l, end) };
            let [rt1, rt2]: [C; 2] = shifts(h, l, i, its + 1);
            // Look for two consecutive small subdiagonal elements, at which the
            // iteration may start as well.
            let mut v;
            let mut m = i - 2;
            loop {
                v = first_column(h.sub(m, m, 3, 3), rt1, rt2);
                let s = v[0].abs() + v[1].abs() + v[2].abs();
                v = v.map(|v| v / s);
                if m == l {
                    break;
                }
                let around = h.at(m - 1, m - 1).abs() + h.at(m, m).abs() + h.at(m + 1, m + 1).abs();
                if h.at(m, m - 1).abs() * (v[1].abs() + v[2].abs()) <= ulp * v[0].abs() * around {
                    break;
                }
                m -= 1;
            }
            // The double-shift step: the first reflector creates a bulge, the others
            // chase it down.
            for k in m..i {
                let nr = (end - k).min(3);
                if k > m {
                    for (p, v) in v.iter_mut().enumerate().take(nr) {
                        *v = h.at(k + p, k - 1);
                    }
                }
                let (beta, t1) = if nr == 3 {
                    reflector(&mut v)
                } else {
                    larfg(v[0], Vector::from_slice(&mut v[1..2]))
                };
                if k > m {
                    h.set(k, k - 1, beta);
                    h.set(k + 1, k - 1, zero);
                    if nr == 3 {
                        h.set(k + 2, k - 1, zero);
                    }
                } else if m > l {
                    // Not just -h, in case v[1] and v[2] underflow.
                    h.set(k, k - 1, h.at(k, k - 1) * (one - t1));
                }
                let rows = (k + 4).min(end) - i1;
                let columns = |a: Mat<R>| a.sub(0, k, a.rows(), nr);
                let (left, right) = (h.sub(k, k, nr, i2 - k), h.sub(i1, k, rows, nr));
                if nr == 3 {
                    left3(left, t1, v[1], v[2]);
                    right3(right, t1, v[1], v[2]);
                    if let Some(z) = z {
                        right3(columns(z), t1, v[1], v[2]);
                    }
                } else {
                    left2(left, t1, v[1]);
                    right2(right, t1, v[1]);
                    if let Some(z) = z {
                        right2(columns(z), t1, v[1]);
                    }
                }
            }
        }
        if !converged {
            return end;
        }
        if l == i {
            w[i] = C::from_real(h.at(i, i));
        } else {
            let k = i - 1;
            let s = lanv2(h.at(k, k), h.at(k, i), h.at(i, k), h.at(i, i));
            for (p, row) in s.t.iter().enumerate() {
                for (q, &v) in row.iter().enumerate() {
                    h.set(k + p, k + q, v);
                }
            }
            w[k] = C::from_parts(s.rt1.0, s.rt1.1);
            w[i] = C::from_parts(s.rt2.0, s.rt2.1);
            if wantt {
                h.row(k).from(end).rot(h.row(i).from(end), s.cs, s.sn);
                h.col(k).sub(0, k).rot(h.col(i).sub(0, k), s.cs, s.sn);
            }
            if let Some(z) = z {
                z.col(k).rot(z.col(i), s.cs, s.sn);
            }
        }
        end = l;
    }
    0
}

/// [`larfg`] for three numbers, with a norm as accurate as the one of OpenBLAS, which uses
/// extended precision.
///
/// After the last step a subdiagonal element is either negligible or just not, and one more
/// step changes the signs of Schur vectors, and so of eigenvectors. With the same rounding
/// errors as LAPACK the signs are the same, too.
unsafe fn reflector<R: RealScalar>(v: &mut [R; 3]) -> (R, R) {
    if let Some(norm) = accurate_norm(v[1], v[2]) {
        let beta = -lapy2(v[0], norm).copysign(v[0]);
        // Otherwise a very small vector has to be scaled.
        if beta.abs() >= safmin::<R>() / eps() {
            let tau = (beta - v[0]) / beta;
            let factor = R::ONE / (v[0] - beta);
            (v[1], v[2]) = (v[1] * factor, v[2] * factor);
            return (beta, tau);
        }
    }
    larfg(v[0], Vector::from_slice(&mut v[1..]))
}

/// `sqrt(x^2 + y^2)` with an error of hardly more than half a unit in the last place, or
/// nothing if the squares are not in a safe range.
fn accurate_norm<R: RealScalar>(x: R, y: R) -> Option<R> {
    let (x, y) = (x.to_f64(), y.to_f64());
    let (p, q) = (x * x, y * y);
    let sum = p + q;
    if !(1e-200..1e200).contains(&sum) {
        return None;
    }
    if size_of::<R>() == 4 {
        // The squares are exact.
        return Some(R::from_f64_real(sum.sqrt()));
    }
    // The rounding error of a square, by splitting the number into halves.
    let error = |x: f64, square: f64| {
        let c = x * 134_217_729.0;
        let high = c - (c - x);
        let low = x - high;
        ((high * high - square) + 2.0 * high * low) + low * low
    };
    let (large, small) = if p >= q { (p, q) } else { (q, p) };
    let rest = (small - (sum - large)) + error(x, p) + error(y, q);
    let root = sum.sqrt();
    let square = root * root;
    let correction = ((sum - square) - error(root, square) + rest) / (2.0 * root);
    Some(R::from_f64_real(root + correction))
}

/// The first column of `(h - rt1) * (h - rt2)`, scaled, for a Hessenberg matrix `h`.
unsafe fn first_column<R: RealScalar, C: BlasScalar<Real = R>>(
    h: Mat<R>,
    rt1: C,
    rt2: C,
) -> [R; 3] {
    let (rt1r, rt1i, rt2r, rt2i) = (rt1.real(), rt1.imag(), rt2.real(), rt2.imag());
    let (h11, h21) = (h.at(0, 0), h.at(1, 0));
    let s = (h11 - rt2r).abs() + rt2i.abs() + h21.abs();
    let h21s = h21 / s;
    [
        h21s * h.at(0, 1) + (h11 - rt1r) * ((h11 - rt2r) / s) - rt1i * (rt2i / s),
        h21s * (h11 + h.at(1, 1) - rt1r - rt2r),
        h21s * h.at(2, 1),
    ]
}

/// The two shifts for the `its`th step on the rows `l..=i`.
unsafe fn shifts<R: RealScalar, C: BlasScalar<Real = R>>(
    h: Mat<R>,
    l: usize,
    i: usize,
    its: usize,
) -> [C; 2] {
    // The rows of a 2 by 2 matrix.
    let exceptional = |s: R, corner: R| {
        let diag = real::<R>(0.75) * s + corner;
        [diag, real::<R>(-0.4375) * s, s, diag]
    };
    let m = if its.is_multiple_of(2 * KEXSH) {
        let s = h.at(i, i - 1).abs() + h.at(i - 1, i - 2).abs();
        exceptional(s, h.at(i, i))
    } else if its.is_multiple_of(KEXSH) {
        let s = h.at(l + 1, l).abs() + h.at(l + 2, l + 1).abs();
        exceptional(s, h.at(l, l))
    } else {
        [h.at(i - 1, i - 1), h.at(i - 1, i), h.at(i, i - 1), h.at(i, i)]
    };
    let s = m[0].abs() + m[1].abs() + m[2].abs() + m[3].abs();
    if s == R::ZERO {
        return [C::ZERO; 2];
    }
    let [h11, h12, h21, h22] = m.map(|v| v / s);
    let tr = (h11 + h22) / real(2.0);
    let det = (h11 - tr) * (h22 - tr) - h12 * h21;
    let rtdisc = det.abs().sqrt();
    if det >= R::ZERO {
        return [C::from_parts(tr * s, rtdisc * s), C::from_parts(tr * s, -(rtdisc * s))];
    }
    // Of two real shifts only the better one is used.
    let (rt1, rt2) = (tr + rtdisc, tr - rtdisc);
    let rt = if (rt1 - h22).abs() <= (rt2 - h22).abs() { rt1 } else { rt2 };
    [C::from_real(rt * s); 2]
}

/// [`super::laqr1`] for real types.
pub(super) unsafe fn laqr1<R: RealScalar, C: BlasScalar<Real = R>>(
    h: Mat<R>,
    s1: C,
    s2: C,
    v: &mut [R],
) {
    let n = h.order();
    let (sr1, si1, sr2, si2) = (s1.real(), s1.imag(), s2.real(), s2.imag());
    let h11 = h.at(0, 0);
    let mut s = (h11 - sr2).abs() + si2.abs() + h.at(1, 0).abs();
    if n == 3 {
        s += h.at(2, 0).abs();
    }
    if s == R::ZERO {
        return v[..n].fill(R::ZERO);
    }
    let h21s = h.at(1, 0) / s;
    let (re, im) = ((h11 - sr1) * ((h11 - sr2) / s), si1 * (si2 / s));
    let second = h21s * (h11 + h.at(1, 1) - sr1 - sr2);
    if n == 2 {
        v[0] = h21s * h.at(0, 1) + re - im;
        v[1] = second;
    } else {
        let h31s = h.at(2, 0) / s;
        v[0] = re - im + h.at(0, 1) * h21s + h.at(0, 2) * h31s;
        v[1] = second + h.at(1, 2) * h31s;
        v[2] = h31s * (h11 + h.at(2, 2) - sr1 - sr2) + h21s * h.at(2, 1);
    }
}

/// [`super::EigScalar::pair_shifts`]
pub(super) fn pair_shifts<C: BlasScalar>(s: &mut [C], from_end: bool) {
    let is_pair = |a: C, b: C| a.imag() == -b.imag();
    if from_end {
        for i in (2..s.len()).rev().step_by(2) {
            if !is_pair(s[i], s[i - 1]) {
                s[i - 2..=i].rotate_right(1);
            }
        }
    } else {
        for i in (0..s.len().saturating_sub(2)).step_by(2) {
            if !is_pair(s[i], s[i + 1]) {
                s[i..i + 3].rotate_left(1);
            }
        }
    }
}

/// [`super::EigScalar::exceptional_shifts`]
pub(super) unsafe fn exceptional_shifts<R: RealScalar, C: BlasScalar<Real = R>>(
    h: Mat<R>,
    ktop: usize,
    ks: usize,
    kbot: usize,
    w: &mut [C],
) {
    let first = (ks + 1).max(ktop + 2);
    for i in (first..kbot).rev().step_by(2) {
        let ss = h.at(i, i - 1).abs() + h.at(i - 1, i - 2).abs();
        let aa = real::<R>(0.75) * ss + h.at(i, i);
        [w[i - 1], w[i]] = eigenvalues(aa, ss, real::<R>(-0.4375) * ss, aa);
    }
    if ks == ktop {
        w[ks + 1] = C::from_real(h.at(ks + 1, ks + 1));
        w[ks] = w[ks + 1];
    }
}

fn eigenvalues<R: RealScalar, C: BlasScalar<Real = R>>(a: R, b: R, c: R, d: R) -> [C; 2] {
    let s = lanv2(a, b, c, d);
    [C::from_parts(s.rt1.0, s.rt1.1), C::from_parts(s.rt2.0, s.rt2.1)]
}

/// [`super::EigScalar::pair_eigenvalues`]
pub(super) unsafe fn pair_eigenvalues<R: RealScalar, C: BlasScalar<Real = R>>(h: Mat<R>) -> [C; 2] {
    eigenvalues(h.at(0, 0), h.at(0, 1), h.at(1, 0), h.at(1, 1))
}

/// [`super::EigScalar::deflate`]
pub(super) unsafe fn deflate<R: RealScalar, C: BlasScalar<Real = R>>(
    t: Mat<R>,
    v: Mat<R>,
    spike: R,
    infqr: usize,
    smlnum: R,
    w: &mut [C],
) -> usize {
    let (zero, ulp) = (R::ZERO, prec::<R>());
    let jw = t.order();
    // The modulus of the eigenvalues of the pair in rows `i` and `i + 1`.
    let pair_size =
        |i: usize| t.at(i, i).abs() + t.at(i + 1, i).abs().sqrt() * t.at(i, i + 1).abs().sqrt();
    let is_pair = |i: usize| t.at(i + 1, i) != zero;
    let mut ns = jw;
    // Eigenvalues that do not deflate are moved to this place.
    let mut ilst = infqr;
    while ilst < ns {
        let pair = ns > 1 && is_pair(ns - 2);
        let (mut size, tip) = if pair {
            let tip =
                RealScalar::max((spike * v.at(0, ns - 1)).abs(), (spike * v.at(0, ns - 2)).abs());
            // The two elements on the diagonal are equal.
            (pair_size(ns - 2), tip)
        } else {
            (t.at(ns - 1, ns - 1).abs(), (spike * v.at(0, ns - 1)).abs())
        };
        if size == zero {
            size = spike.abs();
        }
        let order = 1 + usize::from(pair);
        if tip <= RealScalar::max(smlnum, ulp * size) {
            ns -= order;
        } else {
            // If a pair cannot be moved the whole way, it is left where it is.
            ilst = trexc_real(t, Some(v), ns - 1, ilst).1 + order;
        }
    }
    if ns < jw {
        sort(t, v, infqr, ns, &pair_size);
    }
    let mut i = jw;
    while i > infqr {
        if i == infqr + 1 || !is_pair(i - 2) {
            w[i - 1] = C::from_real(t.at(i - 1, i - 1));
            i -= 1;
        } else {
            [w[i - 2], w[i - 1]] = pair_eigenvalues(t.sub(i - 2, i - 2, 2, 2));
            i -= 2;
        }
    }
    ns
}

/// Bubble sort of the diagonal blocks in the rows `infqr..ns`, large ones first, which
/// makes the results for graded matrices more accurate.
unsafe fn sort<R: RealScalar>(
    t: Mat<R>,
    v: Mat<R>,
    infqr: usize,
    ns: usize,
    pair_size: &impl Fn(usize) -> R,
) {
    let is_pair = |i: usize| t.at(i + 1, i) != R::ZERO;
    // Where the blocks that are in their final place start.
    let mut kend = ns;
    let mut sorted = false;
    while !sorted {
        sorted = true;
        let mut i = infqr;
        let end = kend;
        let mut k = if i + 1 >= ns || !is_pair(i) { i + 1 } else { i + 2 };
        while k < end {
            let evi = if k == i + 1 { t.at(i, i).abs() } else { pair_size(i) };
            let evk = if k + 1 == end || !is_pair(k) { t.at(k, k).abs() } else { pair_size(k) };
            if evi >= evk {
                i = k;
            } else {
                sorted = false;
                let (_, ilst, info) = trexc_real(t, Some(v), i, k);
                i = if info == 0 { ilst } else { k };
            }
            k = if i + 1 >= end || !is_pair(i) { i + 1 } else { i + 2 };
        }
        kend = i;
    }
}
