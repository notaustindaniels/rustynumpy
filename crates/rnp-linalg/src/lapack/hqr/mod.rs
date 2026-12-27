//! Schur decomposition of upper Hessenberg matrices by the QR algorithm: `xHSEQR`,
//! `xLAQR0`, `xLAQR3` and their variants `xLAQR4` and `xLAQR2` without recursion,
//! `IPARMQ`.
//!
//! Small matrices are left to the double- or single-shift algorithm of `xLAHQR`. For
//! larger ones, many shifts are used at once, in chains of small bulges, and eigenvalues
//! are found early by aggressive deflation. What depends on whether the matrix is real
//! is in the modules `real` and `complex`.

pub(crate) mod complex;
pub(crate) mod real;
mod reflect;
pub(crate) mod sweep;
pub(crate) mod trexc;

use super::hessenberg::gehrd;
use super::householder::{larf, larfg_v, ormqr};
use crate::blas::level2::Op;
use crate::blas::level3::{Side, gemm_v};
use crate::scalar::{Real, Scalar, fmax};
use crate::view::{Mat, Vct};
use rnp_math::{Complex, Float};
pub(crate) use sweep::laqr5;

/// Matrices up to this order are left to [`lahqr`].
pub(crate) const NMIN: usize = 75;
/// Below this order the multishift algorithm makes no sense at all.
const NTINY: usize = 15;
/// If early deflation takes away more than this percentage of the window, the next
/// sweep is skipped.
pub(crate) const NIBBLE: usize = 14;

/// Number of shifts and size of the deflation window LAPACK recommends for an active
/// block of order `n` (`IPARMQ` with `ISPEC` 15 and 13).
pub(crate) fn recommended(n: usize) -> (usize, usize) {
    let shifts = match n {
        0..30 => 2,
        30..60 => 4,
        60..150 => 10,
        150..590 => {
            let log = ((n as f32).ln() / 2f32.ln()).round() as usize;
            10.max(n / log)
        }
        590..3000 => 64,
        3000..6000 => 128,
        _ => 256,
    };
    let shifts = shifts & !1;
    (shifts, if n <= 500 { shifts } else { 3 * shifts / 2 })
}

/// Work space that is kept between iterations.
#[derive(Default)]
pub(crate) struct Work<T> {
    t: Vec<T>,
    v: Vec<T>,
    u: Vec<T>,
    w: Vec<T>,
}

/// The first `len` elements of a buffer, with arbitrary contents.
fn take<T: Scalar>(buf: &mut Vec<T>, len: usize) -> &mut [T] {
    if buf.len() < len {
        buf.resize(len, T::zero());
    }
    &mut buf[..len]
}

/// `A := A * U`, or `A := U^H * A` for `Side::Left`.
fn update<T: Scalar>(side: Side, a: Mat<'_, T>, u: Mat<'_, T>, buf: &mut Vec<T>) {
    let (rows, cols) = (a.rows(), a.cols());
    if rows == 0 || cols == 0 {
        return;
    }
    let w = Mat::packed(take(buf, rows * cols), rows, cols);
    match side {
        Side::Right => gemm_v(Op::N, Op::N, T::one(), a, u, T::zero(), w),
        Side::Left => gemm_v(Op::C, Op::N, T::one(), u, a, T::zero(), w),
    }
    a.copy_from(w);
}

/// Views a matrix of real numbers as such.
fn as_real<T: Scalar>(a: Mat<'_, T>) -> Mat<'_, T::Real> {
    assert!(!T::COMPLEX);
    // SAFETY: `Scalar` is sealed, and a type without imaginary part is its own `Real`.
    unsafe { Mat::from_raw(a.as_ptr().cast(), a.rows(), a.cols(), a.ld()) }
}

/// The two sides of the criterion of Ahues and Tisseur: the subdiagonal element
/// `h[k, k - 1]` may be neglected if the first number is not larger than the second one
/// times the rounding error.
fn coupling<T: Scalar>(h: Mat<'_, T>, k: usize) -> (T::Real, T::Real) {
    let order = |a: T::Real, b: T::Real| (Float::max(a, b), Float::min(a, b));
    let (ab, ba) = order(h.at(k, k - 1).abs1(), h.at(k - 1, k).abs1());
    let (aa, bb) = order(h.at(k, k).abs1(), (h.at(k - 1, k - 1) - h.at(k, k)).abs1());
    let s = aa + ab;
    (ba * (ab / s), bb * (aa / s))
}

/// Whether `h[k, k - 1]`, which is small compared to its neighbours, may be neglected.
fn negligible<T: Scalar>(h: Mat<'_, T>, k: usize, small: T::Real) -> bool {
    let (lhs, rhs) = coupling(h, k);
    lhs <= fmax(small, T::Real::PREC * rhs)
}

/// Computes the eigenvalues of the Hessenberg matrix `H` and, if `want_t` is set, its
/// Schur form by the double-shift QR algorithm, or the single-shift one for complex
/// matrices (`xLAHQR`).
///
/// `H` is already quasi-triangular outside of rows and columns `lo..hi`. The
/// transformations are also applied to the columns of `z`, which may have no rows.
/// If the algorithm does not converge, returns the number of rows for which nothing
/// can be said, otherwise zero.
pub(crate) fn lahqr<T: Scalar>(
    want_t: bool,
    h: Mat<'_, T>,
    lo: usize,
    hi: usize,
    w: &mut [Complex<T::Real>],
    z: Mat<'_, T>,
) -> usize {
    if T::COMPLEX {
        complex::lahqr(want_t, h, lo, hi, w, z)
    } else {
        real::lahqr(want_t, as_real(h), lo, hi, w, as_real(z))
    }
}

/// The multishift QR algorithm (`xLAQR0`), with the interface of [`lahqr`].
///
/// It calls itself for the deflation window and to compute shifts, but only once,
/// so `nested` tells whether this is allowed (`xLAQR4` otherwise).
pub(crate) fn laqr0<T: Scalar>(
    nested: bool,
    want_t: bool,
    h: Mat<'_, T>,
    lo: usize,
    hi: usize,
    w: &mut [Complex<T::Real>],
    z: Mat<'_, T>,
) -> usize {
    let n = h.cols();
    if n <= NTINY {
        return lahqr(want_t, h, lo, hi, w, z);
    }
    let order = hi - lo;
    let (shifts, window) = recommended(order);
    let window = window.max(2).min(order).min((n - 1) / 3);
    let accumulate = shifts >= 14;
    let shifts = (shifts.min((n - 3) / 6).min(order.saturating_sub(1)) & !1).max(2);
    let window_max = (n - 1) / 3;
    let shifts_max = ((n - 3) / 6) & !1;
    let mut work = Work {
        t: Vec::new(),
        v: Vec::new(),
        u: Vec::new(),
        w: Vec::new(),
    };
    // Iterations since the last deflation, and the size of the deflation window with
    // the number of rows it was reduced by.
    let mut stalled = 1;
    let mut nw = window_max;
    let mut decrease: Option<usize> = None;
    let mut end = hi;
    for _ in 0..30 * order.max(10) {
        if end <= lo {
            return 0;
        }
        // Locate the active block.
        let mut top = end - 1;
        while top > lo && h.at(top, top - 1) != T::zero() {
            top -= 1;
        }
        // Select the size of the window, which grows when nothing deflates.
        let size = end - top;
        let limit = size.min(window_max);
        nw = if stalled < 5 {
            limit.min(window)
        } else {
            limit.min(2 * nw)
        };
        if nw < window_max {
            if nw + 1 >= size {
                nw = size;
            } else {
                let k = end - nw;
                if h.at(k, k - 1).abs1() > h.at(k - 1, k - 2).abs1() {
                    nw += 1;
                }
            }
        }
        if stalled < 5 {
            decrease = None;
        } else if decrease.is_some() || nw >= limit {
            let mut by = decrease.map_or(0, |by| by + 1);
            if nw < by + 2 {
                by = 0;
            }
            nw -= by;
            decrease = Some(by);
        }
        // Aggressive early deflation.
        let (undeflated, deflated) = laqr3(nested, want_t, h, top, end, nw, w, z, &mut work);
        end -= deflated;
        let mut ks = end - undeflated;

        // Skip an expensive sweep if there is reason to expect that many eigenvalues
        // will deflate without it.
        if deflated == 0 || (100 * deflated <= nw * NIBBLE && end - top > NMIN.min(window_max)) {
            let mut ns = shifts_max
                .min(shifts)
                .min((end - top).saturating_sub(1).max(2))
                & !1;
            if stalled % 6 == 0 {
                // Exceptional shifts.
                ks = end - ns;
                if T::COMPLEX {
                    complex::exceptional_shifts(h, ks, end, w);
                } else {
                    real::exceptional_shifts(as_real(h), top, ks, end, w);
                }
            } else {
                // If there are too few shifts, take the eigenvalues of a trailing
                // principal submatrix.
                if end - ks <= ns / 2 {
                    ks = end - ns;
                    let t = Mat::packed(take(&mut work.t, ns * ns), ns, ns);
                    t.copy_from(h.sub(ks, ks, ns, ns));
                    let none = Mat::new(&mut [], 0, ns, 0);
                    let part = &mut w[ks..end];
                    ks += if nested && ns > NMIN {
                        laqr0(false, false, t, 0, ns, part, none)
                    } else {
                        lahqr(false, t, 0, ns, part, none)
                    };
                    if ks + 1 >= end {
                        // No convergence: use the last 2 x 2 principal submatrix.
                        let pair = if T::COMPLEX {
                            complex::last_two(h, end - 1)
                        } else {
                            real::last_two(as_real(h), end - 1)
                        };
                        ks = end - 2;
                        w[ks..end].copy_from_slice(&pair);
                    }
                }
                let size = |x: Complex<T::Real>| Float::abs(x.re) + Float::abs(x.im);
                if end - ks > ns {
                    // Sort the shifts, which helps a little, by magnitude.
                    for k in (ks + 1..end).rev() {
                        let mut sorted = true;
                        for i in ks..k {
                            if size(w[i]) < size(w[i + 1]) {
                                sorted = false;
                                w.swap(i, i + 1);
                            }
                        }
                        if sorted {
                            break;
                        }
                    }
                }
                if !T::COMPLEX {
                    real::pair_up(&mut w[ks..end]);
                }
            }
            // Of only two shifts, use one twice, unless they are a conjugate pair.
            if end - ks == 2 && (T::COMPLEX || w[end - 1].im == T::Real::ZERO) {
                let last = h.at(end - 1, end - 1);
                let distance = |x: Complex<T::Real>| {
                    Float::abs(x.re - last.re()) + Float::abs(x.im - last.im())
                };
                if distance(w[end - 1]) < distance(w[end - 2]) {
                    w[end - 2] = w[end - 1];
                } else {
                    w[end - 1] = w[end - 2];
                }
            }
            ns = ns.min(end - ks) & !1;
            laqr5(
                want_t,
                accumulate,
                h,
                top,
                end,
                &mut w[end - ns..end],
                z,
                &mut work,
            );
        }
        stalled = if deflated > 0 { 1 } else { stalled + 1 };
    }
    if end <= lo { 0 } else { end }
}

/// Aggressive early deflation (`xLAQR3`, `xLAQR2` if not `nested`).
///
/// Transforms the trailing `nw` rows and columns of the active block `top..end` to
/// Schur form, looks for eigenvalues that are decoupled from the rest, and restores
/// the Hessenberg form. Returns the number of eigenvalues that may serve as shifts and
/// the number of those that have converged. The latter are stored in the last elements
/// of `w` before `end`, preceded by the former.
pub(crate) fn laqr3<T: Scalar>(
    nested: bool,
    want_t: bool,
    h: Mat<'_, T>,
    top: usize,
    end: usize,
    nw: usize,
    w: &mut [Complex<T::Real>],
    z: Mat<'_, T>,
    work: &mut Work<T>,
) -> (usize, usize) {
    let n = h.cols();
    let (zero, one) = (T::zero(), T::one());
    let small = T::Real::SAFE_MIN * (T::Real::from_usize(n) / T::Real::PREC);
    let jw = nw.min(end - top);
    let start = end - jw;
    let mut s = if start == top {
        zero
    } else {
        h.at(start, start - 1)
    };
    if jw == 1 {
        let x = h.at(start, start);
        w[start] = Complex {
            re: x.re(),
            im: x.im(),
        };
        if s.abs1() <= fmax(small, T::Real::PREC * x.abs1()) {
            if start > top {
                h.set(start, start - 1, zero);
            }
            return (0, 1);
        }
        return (1, 0);
    }

    // Convert to spike-triangular form.
    let t = Mat::packed(take(&mut work.t, jw * jw), jw, jw);
    let v = Mat::packed(take(&mut work.v, jw * jw), jw, jw);
    t.fill(zero, zero);
    copy_hessenberg(h.sub(start, start, jw, jw), t);
    v.fill(zero, one);
    let part = &mut w[start..end];
    let failed = if nested && jw > NMIN {
        laqr0(false, true, t, 0, jw, part, v)
    } else {
        lahqr(true, t, 0, jw, part, v)
    };
    let ns = if T::COMPLEX {
        complex::deflate(t, v, s, failed, small, part)
    } else {
        real::deflate(as_real(t), as_real(v), s.re(), failed, small, part)
    };
    if ns == 0 {
        s = zero;
    }

    if ns < jw || s == zero {
        let spike = ns > 1 && s != zero;
        let mut tau = vec![zero; jw];
        if spike {
            // Reflect the spike back into the lower triangle.
            let mut buf = vec![zero; 2 * jw];
            let (x, temp) = buf.split_at_mut(jw);
            let x = Vct::new(&mut x[..ns]);
            for i in 0..ns {
                x.set(i, v.at(0, i).conj());
            }
            let tau1 = larfg_v(x);
            clear_below(t);
            larf(Side::Left, x, tau1.conj(), t.sub(0, 0, ns, jw), temp);
            larf(Side::Right, x, tau1, t.sub(0, 0, ns, ns), temp);
            larf(Side::Right, x, tau1, v.sub(0, 0, jw, ns), temp);
            gehrd(t, 0, ns, &mut tau[..jw - 1]);
        }
        // Copy the reduced window into place.
        if start > 0 {
            h.set(start, start - 1, s * v.at(0, 0).conj());
        }
        copy_hessenberg(t, h.sub(start, start, jw, jw));
        // Accumulate the unitary matrix.
        if spike {
            let reflections = t.sub(1, 0, ns - 1, ns - 1);
            ormqr(
                Side::Right,
                Op::N,
                reflections,
                &tau[..ns - 1],
                v.sub(0, 1, jw, ns - 1),
            );
        }
        // Update the rest of H, and Z.
        let from_row = if want_t { 0 } else { top.min(start) };
        let last = if want_t { n } else { end };
        update(
            Side::Right,
            h.sub(from_row, start, start - from_row, jw),
            v,
            &mut work.w,
        );
        update(
            Side::Left,
            h.sub(start, end, jw, last - end),
            v,
            &mut work.w,
        );
        update(Side::Right, z.sub(0, start, z.rows(), jw), v, &mut work.w);
    }
    (ns - failed, jw - ns)
}

/// Copies the upper triangle and the subdiagonal of a square matrix.
fn copy_hessenberg<T: Scalar>(src: Mat<'_, T>, dst: Mat<'_, T>) {
    let n = src.cols();
    for j in 0..n {
        let len = (j + 2).min(n);
        dst.col_at(0, j, len).copy_from(src.col_at(0, j, len));
    }
}

/// Clears the part below the subdiagonal.
fn clear_below<T: Scalar>(a: Mat<'_, T>) {
    let n = a.cols();
    for j in 0..n.saturating_sub(2) {
        a.col_at(j + 2, j, n - j - 2).fill(T::zero());
    }
}

/// Computes the eigenvalues of the Hessenberg matrix `H`, which is upper triangular
/// outside of rows and columns `lo..hi`, and, if `want_t` is set, its Schur form
/// (`xHSEQR`), which has 2 x 2 diagonal blocks if the matrix is real.
///
/// The transformations are accumulated in the columns of `z`, which may have no rows.
/// Returns zero, or a number of rows for which nothing can be said if the algorithm
/// fails.
pub(crate) fn hseqr<T: Scalar>(
    want_t: bool,
    h: Mat<'_, T>,
    lo: usize,
    hi: usize,
    w: &mut [Complex<T::Real>],
    z: Mat<'_, T>,
) -> usize {
    const NL: usize = 49;
    let n = h.cols();
    let value = |i: usize| Complex {
        re: h.at(i, i).re(),
        im: h.at(i, i).im(),
    };
    for i in (0..lo).chain(hi..n) {
        w[i] = value(i);
    }
    if hi - lo == 1 {
        w[lo] = value(lo);
        return 0;
    }
    let mut failed;
    if n > NMIN {
        failed = laqr0(true, want_t, h, lo, hi, w, z);
    } else {
        failed = lahqr(want_t, h, lo, hi, w, z);
        if failed > 0 {
            // A rare failure: the multishift algorithm sometimes succeeds. Tiny
            // matrices must be padded to benefit from it.
            if n >= NL {
                failed = laqr0(true, want_t, h, lo, failed, w, z);
            } else {
                let mut buf = vec![T::zero(); NL * NL];
                let large = Mat::packed(&mut buf, NL, NL);
                large.sub(0, 0, n, n).copy_from(h);
                failed = laqr0(true, want_t, large, lo, failed, w, z);
                h.copy_from(large.sub(0, 0, n, n));
            }
        }
    }
    if want_t || failed != 0 {
        clear_below(h);
    }
    failed
}
