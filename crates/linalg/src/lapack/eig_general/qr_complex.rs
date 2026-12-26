//! The parts of the QR algorithm that are special to complex matrices
//! (`f2c_{c,z}_lapack.c`: `?lahqr`, `?laqr1` and parts of `?laqr0`, `?laqr3`).

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Vector};

use super::params::KEXSH;
use super::reflect::{left2_real, right2_real};
use super::reorder::trexc_complex;
use super::{EigScalar, divide_real, subdiagonal_is_small, times_real};
use crate::lapack::householder::larfg;
use crate::lapack::util::{ladiv, prec, real, safmin};

/// [`super::lahqr`] for complex types.
pub(super) unsafe fn lahqr<T: EigScalar<Complex = T>>(
    wantt: bool,
    h: Mat<T>,
    ilo: usize,
    ihi: usize,
    w: &mut [T],
    z: Option<Mat<T>>,
) -> usize {
    let n = h.order();
    let rzero = T::Real::ZERO;
    if n == 0 {
        return 0;
    }
    if ilo + 1 == ihi {
        w[ilo] = h.at(ilo, ilo);
        return 0;
    }
    super::clear_below_subdiagonal(h, ilo, ihi);
    // Make the elements below the diagonal real.
    let (jlo, jhi) = if wantt { (0, n) } else { (ilo, ihi) };
    for i in ilo + 1..ihi {
        let sub = h.at(i, i - 1);
        if sub.imag() == rzero {
            continue;
        }
        // Normalised twice, because of underflow in the modulus.
        let sc = divide_real(sub, sub.abs1());
        let sc = divide_real(sc.conj(), sc.abs());
        h.set(i, i - 1, T::from_real(sub.abs()));
        h.row(i).sub(i, jhi - i).scal(sc);
        h.col(i).sub(jlo, jhi.min(i + 2) - jlo).scal(sc.conj());
        if let Some(z) = z {
            z.col(i).scal(sc.conj());
        }
    }
    let nh = ihi - ilo;
    let ulp = prec::<T::Real>();
    let smlnum = safmin::<T::Real>() * (T::Real::from_usize(nh) / ulp);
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
                h.set(l, l - 1, T::ZERO);
            }
            if l >= i {
                converged = true;
                break;
            }
            // The rows and columns to transform.
            let (i1, i2) = if wantt { (0, n) } else { (l, end) };
            let t = shift(h, l, i, its + 1);
            // Look for two consecutive small subdiagonal elements, at which the
            // iteration may start as well.
            let mut v;
            let mut m = i - 1;
            loop {
                let (h11, h22) = (h.at(m, m), h.at(m + 1, m + 1));
                let h21 = h.at(m + 1, m).real();
                let h11s = h11 - t;
                let s = h11s.abs1() + h21.abs();
                let (h11s, h21) = (divide_real(h11s, s), h21 / s);
                v = [h11s, T::from_real(h21)];
                if m == l {
                    break;
                }
                let h10 = h.at(m, m - 1).real();
                if h10.abs() * h21.abs() <= ulp * (h11s.abs1() * (h11.abs1() + h22.abs1())) {
                    break;
                }
                m -= 1;
            }
            // The single-shift step: the first reflector creates a bulge, the others
            // chase it down.
            for k in m..i {
                if k > m {
                    v = [h.at(k, k - 1), h.at(k + 1, k - 1)];
                }
                let (beta, t1) = larfg(v[0], Vector::from_slice(&mut v[1..]));
                if k > m {
                    h.set(k, k - 1, beta);
                    h.set(k + 1, k - 1, T::ZERO);
                }
                let v2 = v[1];
                // Real, because the second element of the vector was.
                let t2 = (t1 * v2).real();
                left2_real(h.sub(k, k, 2, i2 - k), t1, t2, v2);
                right2_real(h.sub(i1, k, (k + 3).min(end) - i1, 2), t1, t2, v2);
                if let Some(z) = z {
                    right2_real(z.sub(0, k, z.rows(), 2), t1, t2, v2);
                }
                if k == m && m > l {
                    // The iteration did not start at `l`: scale to keep h(m, m - 1) real.
                    let temp = T::ONE - t1;
                    let temp = divide_real(temp, temp.abs());
                    h.set(m + 1, m, h.at(m + 1, m) * temp.conj());
                    if m + 2 <= i {
                        h.set(m + 2, m + 1, h.at(m + 2, m + 1) * temp);
                    }
                    for j in (m..=i).filter(|&j| j != m + 1) {
                        h.row(j).sub(j + 1, i2 - j - 1).scal(temp);
                        h.col(j).sub(i1, j - i1).scal(temp.conj());
                        if let Some(z) = z {
                            z.col(j).scal(temp.conj());
                        }
                    }
                }
            }
            // Make h(i, i - 1) real.
            let temp = h.at(i, i - 1);
            if temp.imag() != rzero {
                let rtemp = temp.abs();
                h.set(i, i - 1, T::from_real(rtemp));
                let temp = divide_real(temp, rtemp);
                h.row(i).sub(i + 1, i2 - i - 1).scal(temp.conj());
                h.col(i).sub(i1, i - i1).scal(temp);
                if let Some(z) = z {
                    z.col(i).scal(temp);
                }
            }
        }
        if !converged {
            return end;
        }
        w[i] = h.at(i, i);
        end = l;
    }
    0
}

/// The shift for the `its`th step on the rows `l..=i`.
unsafe fn shift<T: EigScalar>(h: Mat<T>, l: usize, i: usize, its: usize) -> T {
    let exceptional =
        |sub: T, corner: T| T::from_real(real::<T::Real>(0.75) * sub.real().abs()) + corner;
    if its.is_multiple_of(2 * KEXSH) {
        return exceptional(h.at(i, i - 1), h.at(i, i));
    }
    if its.is_multiple_of(KEXSH) {
        return exceptional(h.at(l + 1, l), h.at(l, l));
    }
    // Wilkinson's shift.
    let t = h.at(i, i);
    let u = h.at(i - 1, i).root() * h.at(i, i - 1).root();
    let s = u.abs1();
    if s == T::Real::ZERO {
        return t;
    }
    let x = times_real(h.at(i - 1, i - 1) - t, real(0.5));
    let sx = x.abs1();
    let s = RealScalar::max(s, sx);
    let (xs, us) = (divide_real(x, s), divide_real(u, s));
    let mut y = times_real((xs * xs + us * us).root(), s);
    if sx > T::Real::ZERO {
        let x = divide_real(x, sx);
        if x.real() * y.real() + x.imag() * y.imag() < T::Real::ZERO {
            y = -y;
        }
    }
    t - u * ladiv(u, x + y)
}

/// [`super::laqr1`] for complex types.
pub(super) unsafe fn laqr1<T: BlasScalar>(h: Mat<T>, s1: T, s2: T, v: &mut [T]) {
    let n = h.order();
    let h11 = h.at(0, 0);
    let mut s = (h11 - s2).abs1() + h.at(1, 0).abs1();
    if n == 3 {
        s += h.at(2, 0).abs1();
    }
    if s == T::Real::ZERO {
        return v[..n].fill(T::ZERO);
    }
    let h21s = divide_real(h.at(1, 0), s);
    let first = (h11 - s1) * divide_real(h11 - s2, s);
    let second = h21s * (h11 + h.at(1, 1) - s1 - s2);
    if n == 2 {
        v[0] = h21s * h.at(0, 1) + first;
        v[1] = second;
    } else {
        let h31s = divide_real(h.at(2, 0), s);
        v[0] = first + h.at(0, 1) * h21s + h.at(0, 2) * h31s;
        v[1] = second + h.at(1, 2) * h31s;
        v[2] = h31s * (h11 + h.at(2, 2) - s1 - s2) + h21s * h.at(2, 1);
    }
}

/// [`super::EigScalar::pair_shifts`]
pub(super) fn pair_shifts<T>(_: &mut [T], _: bool) {
    // Any two shifts go together.
}

/// [`super::EigScalar::exceptional_shifts`]
pub(super) unsafe fn exceptional_shifts<T: BlasScalar>(
    h: Mat<T>,
    _: usize,
    ks: usize,
    kbot: usize,
    w: &mut [T],
) {
    for i in (ks + 1..kbot).rev().step_by(2) {
        let step = h.at(i, i - 1).abs1() * real(0.75);
        w[i] = h.at(i, i) + T::from_real(step);
        w[i - 1] = w[i];
    }
}

/// [`super::EigScalar::pair_eigenvalues`]
pub(super) unsafe fn pair_eigenvalues<T: EigScalar>(h: Mat<T>) -> [T; 2] {
    let (aa, bb, cc, dd) = (h.at(0, 0), h.at(0, 1), h.at(1, 0), h.at(1, 1));
    // Scaled because of overflow and underflow.
    let s = aa.abs1() + cc.abs1() + bb.abs1() + dd.abs1();
    if s == T::Real::ZERO {
        return [T::ZERO; 2];
    }
    let [aa, bb, cc, dd] = [aa, bb, cc, dd].map(|v| divide_real(v, s));
    let tr2 = divide_real(aa + dd, real(2.0));
    let det = (aa - tr2) * (dd - tr2) - bb * cc;
    let rtdisc = (-det).root();
    [times_real(tr2 + rtdisc, s), times_real(tr2 - rtdisc, s)]
}

/// [`super::EigScalar::deflate`]
pub(super) unsafe fn deflate<T: BlasScalar>(
    t: Mat<T>,
    v: Mat<T>,
    spike: T,
    infqr: usize,
    smlnum: T::Real,
    w: &mut [T],
) -> usize {
    let ulp = prec::<T::Real>();
    let jw = t.order();
    let mut ns = jw;
    // Eigenvalues that do not deflate are moved to this place.
    let mut ilst = infqr;
    for _ in infqr..jw {
        let mut size = t.at(ns - 1, ns - 1).abs1();
        if size == T::Real::ZERO {
            size = spike.abs1();
        }
        let tip = spike.abs1() * v.at(0, ns - 1).abs1();
        if tip <= RealScalar::max(smlnum, ulp * size) {
            ns -= 1;
        } else {
            trexc_complex(t, Some(v), ns - 1, ilst);
            ilst += 1;
        }
    }
    if ns < jw {
        // Large ones first: this makes the results for graded matrices more accurate.
        for i in infqr..ns {
            let mut first = i;
            for j in i + 1..ns {
                if t.at(j, j).abs1() > t.at(first, first).abs1() {
                    first = j;
                }
            }
            trexc_complex(t, Some(v), first, i);
        }
    }
    for (i, w) in w.iter_mut().enumerate().take(jw).skip(infqr) {
        *w = t.at(i, i);
    }
    ns
}
