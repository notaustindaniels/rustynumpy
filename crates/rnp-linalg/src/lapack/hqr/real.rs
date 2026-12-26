//! The parts of the QR algorithm that depend on the matrix being real, where complex
//! eigenvalues come in pairs that belong to 2 x 2 diagonal blocks: `xLAHQR`, `xLANV2`,
//! the shifts of `xLAQR0` and the deflation of `xLAQR3`.

use super::negligible;
use super::reflect::{Reflection, left, right};
use super::trexc::trexc;
use crate::blas::level1::rot_v;
use crate::blas::simd::{Kernel, Simd};
use crate::lapack::householder::lapy2;
use crate::scalar::{Real, lit, sign};
use crate::view::Mat;
use rnp_math::{Complex, Float};

/// The standardised real Schur form of a 2 x 2 matrix, see [`lanv2`].
pub(crate) struct Standard<R> {
    pub a: R,
    pub b: R,
    pub c: R,
    pub d: R,
    pub eigenvalues: [Complex<R>; 2],
    pub cs: R,
    pub sn: R,
}

/// Computes the Schur form of a real 2 x 2 matrix, `[a b; c d] = [cs -sn; sn cs] *
/// [aa bb; cc dd] * [cs sn; -sn cs]`, where either `cc = 0` or `aa = dd` and `bb`
/// and `cc` have opposite signs (`xLANV2`).
pub(crate) fn lanv2<R: Real>(a: R, b: R, c: R, d: R) -> Standard<R> {
    let (zero, one, half) = (R::ZERO, R::ONE, R::HALF);
    let abs = |x: R| Float::abs(x);
    let (mut a, mut b, mut c, mut d) = (a, b, c, d);
    let (mut cs, mut sn) = (one, zero);
    if c == zero {
    } else if b == zero {
        // Swap rows and columns.
        (cs, sn) = (zero, one);
        (a, d) = (d, a);
        b = -c;
        c = zero;
    } else if a - d == zero && sign(one, b) != sign(one, c) {
    } else {
        let mut temp = a - d;
        let p = half * temp;
        let bcmax = Float::max(abs(b), abs(c));
        let bcmis = Float::min(abs(b), abs(c)) * sign(one, b) * sign(one, c);
        let scale = Float::max(abs(p), bcmax);
        let z = (p / scale) * p + (bcmax / scale) * bcmis;
        if z >= lit::<R>(4.0) * R::PREC {
            // Real eigenvalues.
            let z = p + sign(scale.sqrt() * z.sqrt(), p);
            a = d + z;
            d -= (bcmax / z) * bcmis;
            let tau = lapy2(c, z);
            cs = z / tau;
            sn = c / tau;
            b -= c;
            c = zero;
        } else {
            // Complex eigenvalues, or real ones that are almost equal: make the
            // diagonal elements equal.
            let small = R::TWO.powi(if R::MANTISSA_DIGITS > 24 { -485 } else { -51 });
            let big = one / small;
            let mut sigma = b + c;
            for _ in 0..=20 {
                let scale = Float::max(abs(temp), abs(sigma));
                if scale >= big {
                    sigma *= small;
                    temp *= small;
                } else if scale <= small {
                    sigma *= big;
                    temp *= big;
                } else {
                    break;
                }
            }
            let p = half * temp;
            let tau = lapy2(sigma, temp);
            cs = (half * (one + abs(sigma) / tau)).sqrt();
            sn = -(p / (tau * cs)) * sign(one, sigma);
            let (aa, bb) = (a * cs + b * sn, -a * sn + b * cs);
            let (cc, dd) = (c * cs + d * sn, -c * sn + d * cs);
            a = aa * cs + cc * sn;
            b = bb * cs + dd * sn;
            c = -aa * sn + cc * cs;
            d = -bb * sn + dd * cs;
            let temp = half * (a + d);
            a = temp;
            d = temp;
            if c != zero {
                if b == zero {
                    // Swap rows and columns.
                    b = -c;
                    c = zero;
                    (cs, sn) = (-sn, cs);
                } else if sign(one, b) == sign(one, c) {
                    // Real eigenvalues after all: reduce to triangular form.
                    let (sab, sac) = (abs(b).sqrt(), abs(c).sqrt());
                    let p = sign(sab * sac, c);
                    let tau = one / abs(b + c).sqrt();
                    a = temp + p;
                    d = temp - p;
                    b -= c;
                    c = zero;
                    let (cs1, sn1) = (sab * tau, sac * tau);
                    (cs, sn) = (cs * cs1 - sn * sn1, cs * sn1 + sn * cs1);
                }
            }
        }
    }
    let (im1, im2) = if c == zero {
        (zero, zero)
    } else {
        let im = abs(b).sqrt() * abs(c).sqrt();
        (im, -im)
    };
    let eigenvalues = [Complex { re: a, im: im1 }, Complex { re: d, im: im2 }];
    Standard {
        a,
        b,
        c,
        d,
        eigenvalues,
        cs,
        sn,
    }
}

/// One double-shift QR sweep of [`lahqr`]. Without `FUSED`, all operations are rounded
/// like in the reference, whose results it then reproduces to the last bit.
struct Sweep<'a, R, const FUSED: bool> {
    h: Mat<'a, R>,
    z: Mat<'a, R>,
    /// The active block, the last row included.
    l: usize,
    i: usize,
    /// Where the sweep starts, and the vector that defines the first reflection.
    m: usize,
    start: [R; 3],
    /// Rows and columns outside of the active block that take part.
    first: usize,
    end_col: usize,
}

impl<R: Real, const FUSED: bool> Kernel<R> for Sweep<'_, R, FUSED> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = R>>(self) {
        let Sweep {
            h,
            z,
            l,
            i,
            m,
            start,
            first,
            end_col,
        } = self;
        for k in m..i {
            let three = i - k >= 2;
            let x = if k == m {
                start
            } else {
                let last = if three { h.at(k + 2, k - 1) } else { R::ZERO };
                [h.at(k, k - 1), h.at(k + 1, k - 1), last]
            };
            let (beta, r) = Reflection::generate(x);
            if k > m {
                h.set(k, k - 1, beta);
                h.set(k + 1, k - 1, R::ZERO);
                if three {
                    h.set(k + 2, k - 1, R::ZERO);
                }
            } else if m > l {
                // Instead of a sign change, to avoid problems when v2 and v3 underflow.
                h.set(k, k - 1, h.at(k, k - 1) * (R::ONE - r.tau));
            }
            let end_row = (k + 4).min(i + 1);
            // SAFETY: the CPU supports `S`.
            unsafe {
                if three {
                    left::<S, R, 3, FUSED>(&r, h.sub(k, k, 3, end_col - k));
                    right::<S, R, 3, FUSED>(&r, h.sub(first, k, end_row - first, 3));
                    right::<S, R, 3, FUSED>(&r, z.sub(0, k, z.rows(), 3));
                } else {
                    left::<S, R, 2, FUSED>(&r, h.sub(k, k, 2, end_col - k));
                    right::<S, R, 2, FUSED>(&r, h.sub(first, k, end_row - first, 2));
                    right::<S, R, 2, FUSED>(&r, z.sub(0, k, z.rows(), 2));
                }
            }
        }
    }
}

/// Up to this order, sweeps are rounded like in the reference. The number of sweeps
/// and so the signs of eigenvectors can depend on the last bit.
const FUSED_ORDER: usize = 16;

/// Computes the eigenvalues of the Hessenberg matrix `H` and, if `want_t` is set, its
/// Schur form by the double-shift QR algorithm (`xLAHQR`).
///
/// `H` is already quasi-triangular outside of rows and columns `lo..hi`. The
/// transformations are also applied to the columns of `z`, which may have no rows.
/// If the algorithm does not converge, returns the number of rows for which nothing
/// can be said, otherwise zero.
pub(crate) fn lahqr<R: Real>(
    want_t: bool,
    h: Mat<'_, R>,
    lo: usize,
    hi: usize,
    w: &mut [Complex<R>],
    z: Mat<'_, R>,
) -> usize {
    let n = h.cols();
    let (zero, two) = (R::ZERO, R::TWO);
    let abs = |x: R| Float::abs(x);
    if hi == lo {
        return 0;
    }
    if hi - lo == 1 {
        w[lo] = Complex {
            re: h.at(lo, lo),
            im: zero,
        };
        return 0;
    }
    // Clear out the trash.
    for j in lo..hi {
        for i in j + 2..(j + 4).min(hi) {
            h.set(i, j, zero);
        }
    }
    let order = hi - lo;
    let ulp = R::PREC;
    let small = R::SAFE_MIN * (R::from_usize(order) / ulp);
    let limit = 30 * order.max(10);
    let (dat1, dat2) = (lit::<R>(0.75), lit::<R>(-0.4375));
    // Rows and columns to which transformations are applied.
    let (mut first, mut end_col) = (0, n);
    let mut stalled = 0;
    // The active block ends before row `end`.
    let mut end = hi;
    while end > lo {
        let i = end - 1;
        let mut l = lo;
        let mut converged = false;
        for _ in 0..=limit {
            // Look for a single small subdiagonal element.
            let mut k = i;
            while k > l {
                let sub = abs(h.at(k, k - 1));
                if sub <= small {
                    break;
                }
                let mut tst = abs(h.at(k - 1, k - 1)) + abs(h.at(k, k));
                if tst == zero {
                    if k >= lo + 2 {
                        tst += abs(h.at(k - 1, k - 2));
                    }
                    if k + 1 < hi {
                        tst += abs(h.at(k + 1, k));
                    }
                }
                if sub <= ulp * tst && negligible(h, k, small) {
                    break;
                }
                k -= 1;
            }
            l = k;
            if l > lo {
                h.set(l, l - 1, zero);
            }
            // One or two eigenvalues have split off.
            if l + 1 >= i {
                converged = true;
                break;
            }
            stalled += 1;
            if !want_t {
                first = l;
                end_col = end;
            }
            let [mut h11, mut h12, mut h21, mut h22];
            if stalled % 20 == 0 {
                // Exceptional shift.
                let s = abs(h.at(i, i - 1)) + abs(h.at(i - 1, i - 2));
                h11 = dat1 * s + h.at(i, i);
                (h12, h21, h22) = (dat2 * s, s, h11);
            } else if stalled % 10 == 0 {
                let s = abs(h.at(l + 1, l)) + abs(h.at(l + 2, l + 1));
                h11 = dat1 * s + h.at(l, l);
                (h12, h21, h22) = (dat2 * s, s, h11);
            } else {
                // Francis' double shift, the eigenvalues of the last 2 x 2 block.
                (h11, h12) = (h.at(i - 1, i - 1), h.at(i - 1, i));
                (h21, h22) = (h.at(i, i - 1), h.at(i, i));
            }
            let s = abs(h11) + abs(h12) + abs(h21) + abs(h22);
            let (mut rt1r, mut rt1i, mut rt2r, mut rt2i) = (zero, zero, zero, zero);
            if s != zero {
                h11 /= s;
                h21 /= s;
                h12 /= s;
                h22 /= s;
                let tr = (h11 + h22) / two;
                let det = (h11 - tr) * (h22 - tr) - h12 * h21;
                let root = abs(det).sqrt();
                if det >= zero {
                    // Complex shifts.
                    rt1r = tr * s;
                    rt2r = rt1r;
                    rt1i = root * s;
                    rt2i = -rt1i;
                } else {
                    // Real shifts: use the one closer to h22 twice.
                    rt1r = tr + root;
                    rt2r = tr - root;
                    if abs(rt1r - h22) <= abs(rt2r - h22) {
                        rt1r *= s;
                        rt2r = rt1r;
                    } else {
                        rt2r *= s;
                        rt1r = rt2r;
                    }
                }
            }
            // Look for two consecutive small subdiagonal elements.
            let mut m = i - 2;
            let mut v;
            loop {
                let mut h21s = h.at(m + 1, m);
                let hmm = h.at(m, m);
                let s = abs(hmm - rt2r) + abs(rt2i) + abs(h21s);
                h21s /= s;
                v = [
                    h21s * h.at(m, m + 1) + (hmm - rt1r) * ((hmm - rt2r) / s) - rt1i * (rt2i / s),
                    h21s * (hmm + h.at(m + 1, m + 1) - rt1r - rt2r),
                    h21s * h.at(m + 2, m + 1),
                ];
                let s = abs(v[0]) + abs(v[1]) + abs(v[2]);
                v = v.map(|x| x / s);
                if m == l {
                    break;
                }
                let h00 = abs(h.at(m - 1, m - 1));
                let h10 = abs(h.at(m, m - 1));
                let around = h00 + abs(hmm) + abs(h.at(m + 1, m + 1));
                if h10 * (abs(v[1]) + abs(v[2])) <= ulp * abs(v[0]) * around {
                    break;
                }
                m -= 1;
            }
            // Double-shift QR step.
            // SAFETY: the kernel checks its operands.
            unsafe {
                if order > FUSED_ORDER {
                    R::dispatch(Sweep::<_, true> {
                        h,
                        z,
                        l,
                        i,
                        m,
                        start: v,
                        first,
                        end_col,
                    })
                } else {
                    R::dispatch(Sweep::<_, false> {
                        h,
                        z,
                        l,
                        i,
                        m,
                        start: v,
                        first,
                        end_col,
                    })
                }
            }
        }
        if !converged {
            return end;
        }
        if l == i {
            w[i] = Complex {
                re: h.at(i, i),
                im: zero,
            };
        } else {
            // A pair has converged: transform the block to standard form.
            let s = lanv2(
                h.at(i - 1, i - 1),
                h.at(i - 1, i),
                h.at(i, i - 1),
                h.at(i, i),
            );
            h.set(i - 1, i - 1, s.a);
            h.set(i - 1, i, s.b);
            h.set(i, i - 1, s.c);
            h.set(i, i, s.d);
            w[i - 1..=i].copy_from_slice(&s.eigenvalues);
            if want_t {
                let rest = end_col - end;
                rot_v(
                    h.row_at(i - 1, end, rest),
                    h.row_at(i, end, rest),
                    s.cs,
                    s.sn,
                );
                let above = i - 1 - first;
                rot_v(
                    h.col_at(first, i - 1, above),
                    h.col_at(first, i, above),
                    s.cs,
                    s.sn,
                );
            }
            rot_v(z.col(i - 1), z.col(i), s.cs, s.sn);
        }
        stalled = 0;
        end = l;
    }
    0
}

/// The exceptional shifts of `xLAQR0` for the active block `top..end`, which are
/// stored in `w[ks..end]`.
pub(super) fn exceptional_shifts<R: Real>(
    h: Mat<'_, R>,
    top: usize,
    ks: usize,
    end: usize,
    w: &mut [Complex<R>],
) {
    let abs = |x: R| Float::abs(x);
    let mut i = end - 1;
    while i >= (ks + 1).max(top + 2) {
        let ss = abs(h.at(i, i - 1)) + abs(h.at(i - 1, i - 2));
        let aa = lit::<R>(0.75) * ss + h.at(i, i);
        let s = lanv2(aa, ss, lit::<R>(-0.4375) * ss, aa);
        w[i - 1..=i].copy_from_slice(&s.eigenvalues);
        i -= 2;
    }
    if ks == top {
        let x = Complex {
            re: h.at(ks + 1, ks + 1),
            im: R::ZERO,
        };
        (w[ks], w[ks + 1]) = (x, x);
    }
}

/// The eigenvalues of the 2 x 2 diagonal block that ends at row `i`.
pub(super) fn last_two<R: Real>(h: Mat<'_, R>, i: usize) -> [Complex<R>; 2] {
    lanv2(
        h.at(i - 1, i - 1),
        h.at(i - 1, i),
        h.at(i, i - 1),
        h.at(i, i),
    )
    .eigenvalues
}

/// Shuffles shifts into pairs of real and pairs of conjugate ones, from the end. This
/// works because conjugate shifts are already adjacent.
pub(super) fn pair_up<R: Real>(w: &mut [Complex<R>]) {
    let mut i = w.len() - 1;
    while i >= 2 {
        if w[i].im != -w[i - 1].im {
            w[i - 2..=i].rotate_right(1);
        }
        i -= 2;
    }
}

/// Finds the deflatable eigenvalues of the window `T`, a quasi-triangular matrix but
/// for its first `failed` rows, below which hangs the spike `s * v[0, :]`, and moves
/// them to the end. Returns the number of the others, after sorting them, and stores
/// all eigenvalues in `w`.
pub(super) fn deflate<R: Real>(
    t: Mat<'_, R>,
    v: Mat<'_, R>,
    s: R,
    failed: usize,
    small: R,
    w: &mut [Complex<R>],
) -> usize {
    let zero = R::ZERO;
    let abs = |x: R| Float::abs(x);
    let jw = t.cols();
    // xTREXC needs a clean margin near the diagonal.
    for j in 0..jw {
        for i in j + 2..(j + 4).min(jw) {
            t.set(i, j, zero);
        }
    }
    let mut ns = jw;
    let mut front = failed;
    while front < ns {
        let size = if ns > 1 && t.at(ns - 1, ns - 2) != zero {
            2
        } else {
            1
        };
        let mut scale = abs(t.at(ns - 1, ns - 1));
        let mut spike = abs(s * v.at(0, ns - 1));
        if size == 2 {
            scale += abs(t.at(ns - 1, ns - 2)).sqrt() * abs(t.at(ns - 2, ns - 1)).sqrt();
            spike = Float::max(spike, abs(s * v.at(0, ns - 2)));
        }
        if scale == zero {
            scale = abs(s);
        }
        if spike <= Float::max(small, R::PREC * scale) {
            ns -= size;
        } else {
            // Not deflatable: move it out of the way.
            let (landed, _) = trexc(t, v, ns - 1, front);
            front = landed + size;
        }
    }

    if ns < jw {
        // Sorting the diagonal blocks improves accuracy for graded matrices.
        let size_at = |i: usize, bound: usize| {
            if i + 1 == bound || t.at(i + 1, i) == zero {
                1
            } else {
                2
            }
        };
        // Magnitude of the eigenvalue of the block of `size` rows at `i`.
        let magnitude = |i: usize, size: usize| {
            let x = abs(t.at(i, i));
            let pair = || abs(t.at(i + 1, i)).sqrt() * abs(t.at(i, i + 1)).sqrt();
            if size == 1 { x } else { x + pair() }
        };
        // Bubble sort: the block at `bound` has reached its place.
        let mut bound = ns;
        let mut sorted = false;
        while !sorted && failed < bound {
            sorted = true;
            let mut i = failed;
            let mut k = i + size_at(i, ns);
            while k < bound {
                let evi = magnitude(i, k - i);
                let evk = magnitude(k, size_at(k, bound));
                if evi >= evk {
                    i = k;
                } else {
                    sorted = false;
                    let (landed, ok) = trexc(t, v, i, k);
                    i = if ok { landed } else { k };
                }
                k = i + size_at(i, bound);
            }
            bound = i;
        }
    }

    // Restore the eigenvalues from T.
    let mut i = jw;
    while i > failed {
        if i == failed + 1 || t.at(i - 1, i - 2) == zero {
            w[i - 1] = Complex {
                re: t.at(i - 1, i - 1),
                im: zero,
            };
            i -= 1;
        } else {
            w[i - 2..i].copy_from_slice(&last_two(t, i - 1));
            i -= 2;
        }
    }
    ns
}
