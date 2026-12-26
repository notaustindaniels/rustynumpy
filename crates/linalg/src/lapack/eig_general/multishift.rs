//! The multishift QR algorithm with aggressive early deflation
//! (`f2c_{s,d,c,z}_lapack.c`: `?laqr0`, `?laqr2`, `?laqr3`, `?laqr4`, `?laqr5`).
//!
//! The variants of LAPACK that differ only in how the eigenvalues of small windows are
//! computed are one function each: `?laqr4` is `?laqr0`, and `?laqr2` is `?laqr3`,
//! without recursion.

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Side, Trans, Vector};

use super::params::{KEXNW, KEXSH_SWEEPS, NIBBLE, NMIN, NTINY, shift_count, window_order};
use super::reflect::{left2, left3, right2, right3};
use super::{EigScalar, coupling, gehrd, lahqr, laqr1, ormhr};
use crate::lapack::householder::{larf, larfg};
use crate::lapack::util::{prec, safmin};

/// Work space that [`laqr0`] and what it calls keep from one iteration to the next.
struct Work<T> {
    t: Vec<T>,
    v: Vec<T>,
    u: Vec<T>,
    copy: Vec<T>,
    tau: Vec<T>,
    rest: Vec<T>,
}

impl<T> Default for Work<T> {
    fn default() -> Self {
        let [t, v, u, copy, tau, rest] = std::array::from_fn(|_| Vec::new());
        Work { t, v, u, copy, tau, rest }
    }
}

/// A matrix of zeros.
fn zeros<T: BlasScalar>(buffer: &mut Vec<T>, m: usize, n: usize) -> Mat<T> {
    buffer.clear();
    buffer.resize(m * n, T::ZERO);
    Mat::from_slice(buffer, m, n, m)
}

/// `a = a * b` (`Side::Right`) or `a = b^H * a` (`Side::Left`) for a square `b`.
unsafe fn multiply<T: BlasScalar>(side: Side, a: Mat<T>, b: Mat<T>, copy: &mut Vec<T>) {
    if a.is_empty() {
        return;
    }
    let c = zeros(copy, a.rows(), a.cols());
    match side {
        Side::Left => c.gemm(T::ONE, b.h(), a, T::ZERO),
        Side::Right => c.gemm(T::ONE, a, b, T::ZERO),
    }
    a.copy_from(c);
}

/// [`super::lahqr`] for large matrices: many shifts at once, and eigenvalues are also
/// looked for in a window at the end of the active block before each sweep.
///
/// `recursive` tells to use this algorithm for large windows, too.
pub unsafe fn laqr0<T: EigScalar>(
    wantt: bool,
    h: Mat<T>,
    ilo: usize,
    ihi: usize,
    w: &mut [T::Complex],
    z: Option<Mat<T>>,
    recursive: bool,
) -> usize {
    let n = h.order();
    if n == 0 {
        return 0;
    }
    if n <= NTINY {
        return lahqr(wantt, h, ilo, ihi, w, z);
    }
    let mut work = Work::default();
    let nh = ihi - ilo;
    let nwmax = (n - 1) / 3;
    let nwr = window_order(nh).min(nh).min(nwmax);
    // The bulges of LAPACK 3.10 are packed so tightly that a sweep has room for more of them
    // than the one in `lapack_lite`, which allows only (n + 6) / 9 shifts.
    let nsmax = (n - 3) / 6;
    let nsmax = nsmax - nsmax % 2;
    let nsr = shift_count(nh).min((n - 3) / 6).min(nh - 1);
    let nsr = (nsr - nsr % 2).max(2);
    let mut nw = nwmax;
    // Iterations since the last deflation, and by how much the window has shrunk
    // since it had its full size.
    let mut ndfl = 1;
    let mut ndec = None;
    let itmax = 30 * nh.max(10);
    let mut kbot = ihi;
    for _ in 0..itmax {
        if kbot <= ilo {
            return 0;
        }
        // The active block.
        let ktop = (ilo + 1..kbot).rev().find(|&k| h.at(k, k - 1) == T::ZERO).unwrap_or(ilo);
        // Size of the deflation window.
        let nh = kbot - ktop;
        let nwupbd = nh.min(nwmax);
        nw = nwupbd.min(if ndfl < KEXNW { nwr } else { 2 * nw });
        if nw < nwmax {
            if nw + 1 >= nh {
                nw = nh;
            } else {
                let kwtop = kbot - nw;
                if h.at(kwtop, kwtop - 1).abs1() > h.at(kwtop - 1, kwtop - 2).abs1() {
                    nw += 1;
                }
            }
        }
        if ndfl < KEXNW {
            ndec = None;
        } else if ndec.is_some() || nw >= nwupbd {
            let mut dec = ndec.map_or(0, |d| d + 1);
            if nw < dec + 2 {
                dec = 0;
            }
            nw -= dec;
            ndec = Some(dec);
        }
        let (ls, ld) = early_deflation(wantt, h, ktop, kbot, nw, z, w, recursive, &mut work);
        kbot -= ld;
        // The shifts are in ks..kbot.
        let mut ks = kbot - ls;
        // A sweep, unless many eigenvalues deflated or the rest is small.
        if ld == 0 || (100 * ld <= nw * NIBBLE && kbot - ktop > NMIN.min(nwmax)) {
            let ns = nsmax.min(nsr).min((kbot - ktop).saturating_sub(1).max(2));
            let mut ns = ns - ns % 2;
            if ndfl % KEXSH_SWEEPS == 0 {
                ks = kbot - ns;
                T::exceptional_shifts(h, ktop, ks, kbot, w);
            } else {
                if kbot - ks <= ns / 2 {
                    // Too few shifts: take the eigenvalues of a block at the end.
                    ks = kbot - ns;
                    let t = zeros(&mut work.t, ns, ns);
                    t.copy_from(h.sub(ks, ks, ns, ns));
                    ks += if ns > NMIN && recursive {
                        laqr0(false, t, 0, ns, &mut w[ks..kbot], None, false)
                    } else {
                        lahqr(false, t, 0, ns, &mut w[ks..kbot], None)
                    };
                    if ks + 1 >= kbot {
                        ks = kbot - 2;
                        let pair = T::pair_eigenvalues(h.sub(ks, ks, 2, 2));
                        w[ks..kbot].copy_from_slice(&pair);
                    }
                }
                if kbot - ks > ns {
                    sort_shifts(&mut w[ks..kbot]);
                }
                T::pair_shifts(&mut w[ks..kbot], true);
            }
            if kbot - ks == 2 && (T::IS_COMPLEX || w[kbot - 1].imag() == T::Real::ZERO) {
                // Use only the better one of two shifts (if they are real).
                let corner = h.at(kbot - 1, kbot - 1);
                let corner = T::Complex::from_parts(corner.real(), corner.imag());
                let distance = |s: T::Complex| (s - corner).abs1();
                if distance(w[kbot - 1]) < distance(w[kbot - 2]) {
                    w[kbot - 2] = w[kbot - 1];
                } else {
                    w[kbot - 1] = w[kbot - 2];
                }
            }
            // The smallest shifts, an even number of them.
            ns = ns.min(kbot - ks);
            ns -= ns % 2;
            ks = kbot - ns;
            sweep(wantt, h, ktop, kbot, &mut w[ks..kbot], z, &mut work);
        }
        ndfl = if ld > 0 { 1 } else { ndfl + 1 };
    }
    if kbot <= ilo { 0 } else { kbot }
}

/// Bubble sort, large shifts first. It keeps conjugate pairs together.
fn sort_shifts<C: BlasScalar>(s: &mut [C]) {
    for k in (1..s.len()).rev() {
        let mut sorted = true;
        for i in 0..k {
            if s[i].abs1() < s[i + 1].abs1() {
                sorted = false;
                s.swap(i, i + 1);
            }
        }
        if sorted {
            return;
        }
    }
}

/// Aggressive early deflation: bring the last `nw` rows and columns of the active block
/// `ktop..kbot` of the Hessenberg matrix `h` into Schur form and look which eigenvalues are
/// not coupled to the rest any more. The result is a Hessenberg matrix again, similar to
/// `h`; `z` is multiplied by the transformation.
///
/// Returns `(ns, nd)`: the last `nd` eigenvalues of the block have converged, and the `ns`
/// elements of `w` before them can serve as shifts. `wantt` and `recursive` are those of
/// [`laqr0`].
pub unsafe fn laqr3<T: EigScalar>(
    wantt: bool,
    h: Mat<T>,
    ktop: usize,
    kbot: usize,
    nw: usize,
    z: Option<Mat<T>>,
    w: &mut [T::Complex],
    recursive: bool,
) -> (usize, usize) {
    early_deflation(wantt, h, ktop, kbot, nw, z, w, recursive, &mut Work::default())
}

unsafe fn early_deflation<T: EigScalar>(
    wantt: bool,
    h: Mat<T>,
    ktop: usize,
    kbot: usize,
    nw: usize,
    z: Option<Mat<T>>,
    w: &mut [T::Complex],
    recursive: bool,
    work: &mut Work<T>,
) -> (usize, usize) {
    let n = h.order();
    let (zero, one) = (T::ZERO, T::ONE);
    if ktop >= kbot || nw == 0 {
        return (0, 0);
    }
    let ulp = prec::<T::Real>();
    let smlnum = safmin::<T::Real>() * (T::Real::from_usize(n) / ulp);
    let jw = nw.min(kbot - ktop);
    let kwtop = kbot - jw;
    // The element that couples the window to the rest.
    let mut s = if kwtop == ktop { zero } else { h.at(kwtop, kwtop - 1) };
    if jw == 1 {
        let last = h.at(kwtop, kwtop);
        w[kwtop] = T::Complex::from_parts(last.real(), last.imag());
        // A block of one row is finished, even if it is a NaN: there is nothing to sweep.
        if s == zero || s.abs1() <= RealScalar::max(smlnum, ulp * last.abs1()) {
            if kwtop > ktop {
                h.set(kwtop, kwtop - 1, zero);
            }
            return (0, 1);
        }
        return (1, 0);
    }
    let window = h.sub(kwtop, kwtop, jw, jw);
    let t = zeros(&mut work.t, jw, jw);
    copy_hessenberg(window, t);
    let v = zeros(&mut work.v, jw, jw);
    v.fill(zero, one);
    let values = &mut w[kwtop..kbot];
    // If this fails, the eigenvalues before `infqr` are not known.
    let infqr = if jw > NMIN && recursive {
        laqr0(true, t, 0, jw, values, Some(v), false)
    } else {
        lahqr(true, t, 0, jw, values, Some(v))
    };
    super::clear_below_subdiagonal(t, 0, jw);
    let mut ns = T::deflate(t, v, s, infqr, smlnum, values);
    if ns == 0 {
        s = zero;
    }
    if ns < jw || s == zero {
        let reflect = ns > 1 && s != zero;
        work.tau.clear();
        work.tau.resize(jw, zero);
        if reflect {
            // Turn the spike back into one element, which destroys the
            // Hessenberg form.
            let x = Vector::from_slice(&mut work.tau).sub(0, ns);
            x.copy_from(v.row(0).sub(0, ns));
            x.conjugate();
            let (_, tau) = larfg(x.at(0), x.from(1));
            x.set(0, one);
            super::clear_trash(t);
            larf(Side::Left, x, tau.conj(), t.sub(0, 0, ns, jw), &mut work.rest);
            larf(Side::Right, x, tau, t.sub(0, 0, ns, ns), &mut work.rest);
            larf(Side::Right, x, tau, v.sub(0, 0, jw, ns), &mut work.rest);
            gehrd(t, 0, ns, &mut work.tau[..jw - 1]);
        }
        if kwtop > 0 {
            h.set(kwtop, kwtop - 1, s * v.at(0, 0).conj());
        }
        copy_hessenberg(t, window);
        if reflect {
            let (a, tau) = (t.sub(0, 0, ns, ns), &work.tau[..ns - 1]);
            ormhr(Side::Right, Trans::No, 0, ns, a, tau, v.sub(0, 0, jw, ns));
        }
        // The rest of h, and z.
        let first = if wantt { 0 } else { ktop };
        let above = h.sub(first, kwtop, kwtop - first, jw);
        multiply(Side::Right, above, v, &mut work.copy);
        if wantt {
            multiply(Side::Left, h.sub(kwtop, kbot, jw, n - kbot), v, &mut work.copy);
        }
        if let Some(z) = z {
            multiply(Side::Right, z.sub(0, kwtop, z.rows(), jw), v, &mut work.copy);
        }
    }
    let nd = jw - ns;
    ns -= infqr;
    (ns, nd)
}

/// Copy the upper triangle and the elements below the diagonal.
unsafe fn copy_hessenberg<T: BlasScalar>(from: Mat<T>, to: Mat<T>) {
    let n = from.order();
    for j in 0..n {
        let len = (j + 2).min(n);
        to.col(j).sub(0, len).copy_from(from.col(j).sub(0, len));
    }
}

/// Set `h(k + 1, k)` to zero if it is negligible.
unsafe fn deflate_if_small<T: BlasScalar>(
    h: Mat<T>,
    k: usize,
    ktop: usize,
    kbot: usize,
    smlnum: T::Real,
) {
    let sub = h.at(k + 1, k).abs1();
    if sub == T::Real::ZERO {
        return;
    }
    let mut tst = h.at(k, k).abs1() + h.at(k + 1, k + 1).abs1();
    if tst == T::Real::ZERO {
        for i in 1..=3 {
            if k >= ktop + i {
                tst += h.at(k, k - i).abs1();
            }
        }
        for i in 2..=4 {
            if k + i < kbot {
                tst += h.at(k + i, k + 1).abs1();
            }
        }
    }
    let ulp = prec::<T::Real>();
    if sub <= RealScalar::max(smlnum, ulp * tst) {
        let (size, bound) = coupling(h, k + 1);
        if bound == T::Real::ZERO || size <= RealScalar::max(smlnum, ulp * bound) {
            h.set(k + 1, k, T::ZERO);
        }
    }
}

/// Move the last bulge, of two rows, on to column `k`: change this column and return the
/// reflector `[tau, v2]`. In the column before `ktop` a new bulge begins.
unsafe fn advance_last<T: EigScalar>(
    h: Mat<T>,
    k: isize,
    ktop: usize,
    shifts: [T::Complex; 2],
) -> [T; 2] {
    let j = (k + 1) as usize;
    let mut v = [T::ZERO; 2];
    if j == ktop {
        laqr1(h.sub(j, j, 2, 2), shifts[0], shifts[1], &mut v);
        let (_, tau) = larfg(v[0], Vector::from_slice(&mut v[1..]));
        return [tau, v[1]];
    }
    let x = h.col(j - 1).sub(j, 2);
    v[1] = x.at(1);
    let (beta, tau) = larfg(x.at(0), Vector::from_slice(&mut v[1..]));
    x.set(0, beta);
    x.set(1, T::ZERO);
    [tau, v[1]]
}

/// Move a bulge of three rows on to column `k`, as [`advance_last`] does. `v` is the reflector
/// `[tau, v2, v3]` of the step before and receives the new one.
unsafe fn advance<T: EigScalar>(
    h: Mat<T>,
    k: isize,
    ktop: usize,
    shifts: [T::Complex; 2],
    v: &mut [T; 3],
) {
    let j = (k + 1) as usize;
    let start = |h: Mat<T>| {
        let mut v = [T::ZERO; 3];
        laqr1(h, shifts[0], shifts[1], &mut v);
        (_, v[0]) = larfg(v[0], Vector::from_slice(&mut v[1..]));
        v
    };
    if j == ktop {
        *v = start(h.sub(j, j, 3, 3));
        return;
    }
    let k = j - 1;
    // The row below the bulge has not been multiplied by the last reflector yet.
    let row = h.row(k + 3).sub(k, 3);
    let [tau, v2, v3] = *v;
    let sum = v3 * row.at(2);
    row.set(0, -(sum * tau));
    row.set(1, -(sum * (tau * v2.conj())));
    row.set(2, row.at(2) - sum * (tau * v3.conj()));
    let x = h.col(k).sub(j, 3);
    let [x1, x2, x3] = [x.at(0), x.at(1), x.at(2)];
    [v[1], v[2]] = [x2, x3];
    let (mut beta, tau) = larfg(x1, Vector::from_slice(&mut v[1..]));
    v[0] = tau;
    if x3 == T::ZERO && row.at(1) == T::ZERO && row.at(2) != T::ZERO {
        // Underflow may have made the bulge collapse. Start it again in this place,
        // unless that would create elements that are not negligible.
        let vt = start(h.sub(j, j, 3, 3));
        let [t1, v2, v3] = vt;
        let sum = x1 + v2.conj() * x2;
        let left = x2 - sum * (t1.conj() * v2);
        let fill = (sum * (t1.conj() * v3)).abs1();
        let around = h.at(k, k).abs1() + h.at(j, j).abs1() + h.at(k + 2, k + 2).abs1();
        if left.abs1() + fill <= prec::<T::Real>() * around {
            beta = x1 - sum * t1.conj();
            *v = vt;
        }
    }
    x.set(0, beta);
    x.set(1, T::ZERO);
    x.set(2, T::ZERO);
}

/// One sweep of the QR algorithm with the shifts `s` on the active block `ktop..kbot` of
/// the Hessenberg matrix `h`: a chain of small bulges is chased down along the
/// diagonal. Their number should be even; a real matrix needs conjugate shifts next to
/// each other. `z` is multiplied by the transformation. If not `wantt`, the elements of
/// `h` outside of the block are left as they are.
///
/// This is the algorithm of LAPACK 3.10 with tightly packed bulges, which NumPy is compiled
/// with. The reflectors are always accumulated and applied with `gemm`.
pub unsafe fn laqr5<T: EigScalar>(
    wantt: bool,
    h: Mat<T>,
    ktop: usize,
    kbot: usize,
    s: &mut [T::Complex],
    z: Option<Mat<T>>,
) {
    sweep(wantt, h, ktop, kbot, s, z, &mut Work::default())
}

unsafe fn sweep<T: EigScalar>(
    wantt: bool,
    h: Mat<T>,
    ktop: usize,
    kbot: usize,
    s: &mut [T::Complex],
    z: Option<Mat<T>>,
    work: &mut Work<T>,
) {
    if s.len() < 2 || ktop + 1 >= kbot {
        return;
    }
    let n = h.order();
    T::pair_shifts(s, false);
    let nbmps = s.len() / 2;
    let smlnum = safmin::<T::Real>() * (T::Real::from_usize(n) / prec());
    if ktop + 2 < kbot {
        h.set(ktop + 2, ktop, T::ZERO);
    }
    // The reflectors [tau, v2, v3] of the bulges. Bulge `m` is in the column
    // krcol + 2 * m; its shifts are s[2 * m] and s[2 * m + 1].
    let mut chain = vec![[T::ZERO; 3]; nbmps];
    let kdu = 4 * nbmps;
    // Rows and columns before `ktop` are a run-in: the numbers can be negative.
    let (top, bottom) = (ktop as isize, kbot as isize);
    let two_nbmps = 2 * nbmps as isize;
    let mut incol = top - two_nbmps + 1;
    while incol < bottom - 2 {
        // The reflectors of this round change the rows and columns
        // incol + 1..ndcol, and are accumulated in u.
        let ndcol = incol + kdu as isize + 1;
        let first = incol.max(top) as usize;
        let jbot = ndcol.min(bottom) as usize;
        let u = zeros(&mut work.u, kdu, kdu);
        u.fill(T::ZERO, T::ONE);
        let k1 = (top - incol - 1).max(0) as usize;
        for krcol in incol..(incol + two_nbmps).min(bottom - 2) {
            // The bulges that exist at this moment.
            let mtop = ((top - krcol).max(0) / 2) as usize;
            let mbot = nbmps.min(((bottom - krcol - 2) / 2) as usize);
            let column = |m: usize| krcol + 2 * m as isize;
            // The last bulge at the bottom has only two rows.
            if mbot < nbmps && column(mbot) == bottom - 3 {
                let k = column(mbot);
                let j = (k + 1) as usize;
                let shifts = [s[2 * mbot], s[2 * mbot + 1]];
                let [tau, v2] = advance_last(h, k, ktop, shifts);
                right2(h.sub(first, j, kbot - first, 2), tau, v2);
                left2(h.sub(j, j, 2, jbot - j), tau, v2);
                if k >= top {
                    deflate_if_small(h, k as usize, ktop, kbot, smlnum);
                }
                let kms = (k - incol) as usize;
                right2(u.sub(k1, kms, kdu - k1, 2), tau, v2);
            }
            for m in (mtop..mbot).rev() {
                let shifts = [s[2 * m], s[2 * m + 1]];
                advance(h, column(m), ktop, shifts, &mut chain[m]);
                let k = column(m);
                let j = (k + 1) as usize;
                let [tau, v2, v3] = chain[m];
                let rows = kbot.min(j + 3) - first;
                right3(h.sub(first, j, rows, 3), tau, v2, v3);
                // From the left only for the next column.
                left3(h.sub(j, j, 3, 1), tau, v2, v3);
                if k >= top {
                    deflate_if_small(h, k as usize, ktop, kbot, smlnum);
                }
            }
            // The other columns from the left.
            for m in (mtop..mbot).rev() {
                let j = (column(m) + 1) as usize;
                let from = ktop.max(j + 1);
                let [tau, v2, v3] = chain[m];
                if from < jbot {
                    left3(h.sub(j, from, 3, jbot - from), tau, v2, v3);
                }
            }
            for m in (mtop..mbot).rev() {
                let kms = (column(m) - incol) as usize;
                let from = k1.max(kms - (krcol - incol) as usize);
                let to = kdu.min((column(mbot) - incol) as usize + 3);
                let [tau, v2, v3] = chain[m];
                right3(u.sub(from, kms, to - from, 3), tau, v2, v3);
            }
        }
        // The part of h far from the diagonal, and z.
        let (jtop, jend) = if wantt { (0, n) } else { (ktop, kbot) };
        let nu = kdu - (ndcol - bottom).max(0) as usize - k1;
        let u = u.sub(k1, k1, nu, nu);
        let place = (incol + 1 + k1 as isize) as usize;
        multiply(Side::Left, h.sub(place, jbot, nu, jend - jbot), u, &mut work.copy);
        multiply(Side::Right, h.sub(jtop, place, first - jtop, nu), u, &mut work.copy);
        if let Some(z) = z {
            multiply(Side::Right, z.sub(0, place, z.rows(), nu), u, &mut work.copy);
        }
        incol += two_nbmps;
    }
}
