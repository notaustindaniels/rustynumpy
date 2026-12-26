//! Plane rotations and 2 x 2 problems: `xLARTG`, `xLASR`, `xLAE2`, `xLAEV2`,
//! `xLAS2`, `xLASV2`, `xLASCL`, `xLANST`.

use crate::blas::simd::{Kernel, Simd, SimdReal};
use crate::scalar::{Real, Scalar, fmax, fmin, lit, sign};
use crate::view::{Mat, Vct};
use rnp_math::Float;

/// Generates a rotation with `[c s; -s c] * [f; g] = [r; 0]` and returns
/// `(c, s, r)`.
///
/// This is `dlartg.f90` of LAPACK 3.10 and later: `c >= 0` and `r` has the sign of
/// `f`. Older versions, such as the one in `lapack_lite`, choose other signs in
/// some cases, which would show up in the signs of eigenvectors.
#[inline]
pub(crate) fn lartg<R: Real>(f: R, g: R) -> (R, R, R) {
    let (f1, g1) = (Float::abs(f), Float::abs(g));
    if g == R::ZERO {
        return (R::ONE, R::ZERO, f);
    }
    if f == R::ZERO {
        return (R::ZERO, sign(R::ONE, g), g1);
    }
    let safmax = R::ONE / R::SAFE_MIN;
    let (rtmin, rtmax) = (R::SAFE_MIN.sqrt(), (safmax * R::HALF).sqrt());
    if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
        let d = (f * f + g * g).sqrt();
        let r = sign(d, f);
        (f1 / d, g / r, r)
    } else {
        let u = Float::min(safmax, Float::max(R::SAFE_MIN, Float::max(f1, g1)));
        let (fs, gs) = (f / u, g / u);
        let d = (fs * fs + gs * gs).sqrt();
        let r = sign(d, f);
        (Float::abs(fs) / d, gs / r, r * u)
    }
}

/// Generates a rotation with a real cosine, `[c s; -conj(s) c] * [f; g] = [r; 0]`, and
/// returns `(c, s, r)` (`xLARTG` for complex types, from `zlartg.f90`).
pub(crate) fn lartg_complex<T: Scalar>(f: T, g: T) -> (T::Real, T, T) {
    let (zero, one, two) = (T::Real::ZERO, T::Real::ONE, T::Real::TWO);
    let largest = |x: T| Float::max(Float::abs(x.re()), Float::abs(x.im()));
    let square = |x: T| x.re() * x.re() + x.im() * x.im();
    let (safmin, safmax) = (T::Real::SAFE_MIN, one / T::Real::SAFE_MIN);
    let rtmin = safmin.sqrt();
    if g == T::zero() {
        return (one, T::zero(), f);
    }
    if f == T::zero() {
        let conj = g.conj();
        let (s, r) = if g.re() == zero || g.im() == zero {
            let r = largest(g);
            (conj.div_real(r), r)
        } else {
            let g1 = largest(g);
            if g1 > rtmin && g1 < (safmax / two).sqrt() {
                let d = square(g).sqrt();
                (conj.div_real(d), d)
            } else {
                let u = Float::min(safmax, Float::max(safmin, g1));
                let gs = g.div_real(u);
                let d = square(gs).sqrt();
                (gs.conj().div_real(d), d * u)
            }
        };
        return (zero, s, T::from_real(r));
    }
    let (f1, g1) = (largest(f), largest(g));
    let rtmax = (safmax / lit(4.0)).sqrt();
    let in_range = f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax;
    // Scaled operands, and the factors by which `r` and `c` are off.
    let (fs, gs, u, w);
    if in_range {
        (fs, gs, u, w) = (f, g, one, one);
    } else {
        u = Float::min(safmax, Float::max(safmin, Float::max(f1, g1)));
        gs = g.div_real(u);
        if f1 / u < rtmin {
            // `f` is so much smaller that it needs a scale of its own.
            let v = Float::min(safmax, Float::max(safmin, f1));
            w = v / u;
            fs = f.div_real(v);
        } else {
            w = one;
            fs = f.div_real(u);
        }
    }
    let (f2, g2) = (square(fs), square(gs));
    let h2 = if w == one { f2 + g2 } else { f2 * (w * w) + g2 };
    let unit = |x: T, norm2: T::Real| x.div_real(norm2.sqrt());
    let (c, s, r);
    if f2 >= h2 * safmin {
        c = (f2 / h2).sqrt();
        r = fs.div_real(c);
        s = if f2 > rtmin && h2 < rtmax * two {
            unit(fs, f2) * unit(gs.conj(), h2)
        } else {
            gs.conj() * r.div_real(h2)
        };
    } else {
        // The quotient f2 / h2 may be subnormal.
        let d = (f2 * h2).sqrt();
        c = f2 / d;
        r = if c >= safmin {
            fs.div_real(c)
        } else {
            fs.mul_real(h2 / d)
        };
        s = unit(fs, f2) * unit(gs.conj(), h2);
    }
    (c * w, s, r.mul_real(u))
}

/// Eigenvalues `(rt1, rt2)` of `[a b; b c]`, the one of larger magnitude first.
pub(crate) fn lae2<R: Real>(a: R, b: R, c: R) -> (R, R) {
    let (rt1, rt2, ..) = lae2_parts(a, b, c);
    (rt1, rt2)
}

/// Also returns the discriminant and the sign LAPACK calls `SGN1`.
#[inline]
fn lae2_parts<R: Real>(a: R, b: R, c: R) -> (R, R, R, bool) {
    let sm = a + c;
    let adf = Float::abs(a - c);
    let ab = Float::abs(b + b);
    let (acmx, acmn) = if Float::abs(a) > Float::abs(c) {
        (a, c)
    } else {
        (c, a)
    };
    let square = |x: R| x * x;
    let rt = if adf > ab {
        adf * (R::ONE + square(ab / adf)).sqrt()
    } else if adf < ab {
        ab * (R::ONE + square(adf / ab)).sqrt()
    } else {
        ab * R::TWO.sqrt()
    };
    if sm < R::ZERO {
        let rt1 = R::HALF * (sm - rt);
        (rt1, (acmx / rt1) * acmn - (b / rt1) * b, rt, false)
    } else if sm > R::ZERO {
        let rt1 = R::HALF * (sm + rt);
        (rt1, (acmx / rt1) * acmn - (b / rt1) * b, rt, true)
    } else {
        (R::HALF * rt, -R::HALF * rt, rt, true)
    }
}

/// Eigendecomposition of `[a b; b c]`: returns `(rt1, rt2, cs, sn)` where
/// `(cs, sn)` is the unit eigenvector for `rt1`, the eigenvalue of larger
/// magnitude.
pub(crate) fn laev2<R: Real>(a: R, b: R, c: R) -> (R, R, R, R) {
    let (rt1, rt2, rt, positive1) = lae2_parts(a, b, c);
    let df = a - c;
    let tb = b + b;
    let ab = Float::abs(tb);
    let (cs, positive2) = if df >= R::ZERO {
        (df + rt, true)
    } else {
        (df - rt, false)
    };
    let (cs1, sn1) = if Float::abs(cs) > ab {
        let ct = -tb / cs;
        let sn1 = R::ONE / (R::ONE + ct * ct).sqrt();
        (ct * sn1, sn1)
    } else if ab == R::ZERO {
        (R::ONE, R::ZERO)
    } else {
        let tn = -cs / tb;
        let cs1 = R::ONE / (R::ONE + tn * tn).sqrt();
        (cs1, tn * cs1)
    };
    if positive1 == positive2 {
        (rt1, rt2, -sn1, cs1)
    } else {
        (rt1, rt2, cs1, sn1)
    }
}

/// Singular values `(ssmin, ssmax)` of the triangular matrix `[f g; 0 h]`
/// (`xLAS2`).
pub(crate) fn las2<R: Real>(f: R, g: R, h: R) -> (R, R) {
    let (fa, ga, ha) = (Float::abs(f), Float::abs(g), Float::abs(h));
    let (fhmn, fhmx) = (fmin(fa, ha), fmax(fa, ha));
    let square = |x: R| x * x;
    let (one, two) = (R::ONE, R::TWO);
    if fhmn == R::ZERO {
        let ssmax = if fhmx == R::ZERO {
            ga
        } else {
            let (lo, hi) = (fmin(fhmx, ga), fmax(fhmx, ga));
            hi * (one + square(lo / hi)).sqrt()
        };
        return (R::ZERO, ssmax);
    }
    let (sum, gap) = (one + fhmn / fhmx, (fhmx - fhmn) / fhmx);
    if ga < fhmx {
        let au = square(ga / fhmx);
        let c = two / ((sum * sum + au).sqrt() + (gap * gap + au).sqrt());
        (fhmn * c, fhmx / c)
    } else {
        let au = fhmx / ga;
        if au == R::ZERO {
            return ((fhmn * fhmx) / ga, ga);
        }
        let c = one / ((one + square(sum * au)).sqrt() + (one + square(gap * au)).sqrt());
        let ssmin = (fhmn * c) * au;
        (ssmin + ssmin, ga / (c + c))
    }
}

/// Singular value decomposition of a 2 x 2 triangular matrix, see [`lasv2`].
pub(crate) struct Svd2<R> {
    pub ssmin: R,
    pub ssmax: R,
    pub snr: R,
    pub csr: R,
    pub snl: R,
    pub csl: R,
}

/// Decomposes `[f g; 0 h]` so that `[csl snl; -snl csl] * [f g; 0 h] *
/// [csr -snr; snr csr] = diag(ssmax, ssmin)`, where `|ssmax| >= |ssmin|`
/// (`xLASV2`).
pub(crate) fn lasv2<R: Real>(f: R, g: R, h: R) -> Svd2<R> {
    let (zero, one, two) = (R::ZERO, R::ONE, R::TWO);
    let (mut ft, mut fa, mut ht, mut ha) = (f, Float::abs(f), h, Float::abs(h));
    // Which of f, g and h has the largest magnitude.
    let mut pmax = 1;
    let swap = ha > fa;
    if swap {
        pmax = 3;
        core::mem::swap(&mut ft, &mut ht);
        core::mem::swap(&mut fa, &mut ha);
    }
    let gt = g;
    let ga = Float::abs(gt);
    let (mut ssmin, mut ssmax);
    let (clt, crt, slt, srt);
    if ga == zero {
        (ssmin, ssmax) = (ha, fa);
        (clt, crt, slt, srt) = (one, one, zero, zero);
    } else if ga > fa && fa / ga < R::EPS {
        pmax = 2;
        ssmax = ga;
        ssmin = if ha > one {
            fa / (ga / ha)
        } else {
            (fa / ga) * ha
        };
        (clt, slt, srt, crt) = (one, ht / gt, one, ft / gt);
    } else {
        if ga > fa {
            pmax = 2;
        }
        let d = fa - ha;
        let l = if d == fa { one } else { d / fa };
        let m = gt / ft;
        let t = two - l;
        let (mm, tt) = (m * m, t * t);
        let s = (tt + mm).sqrt();
        let r = if l == zero {
            Float::abs(m)
        } else {
            (l * l + mm).sqrt()
        };
        let a = R::HALF * (s + r);
        ssmin = ha / a;
        ssmax = fa * a;
        let t = if mm == zero {
            if l == zero {
                sign(two, ft) * sign(one, gt)
            } else {
                gt / sign(d, ft) + m / t
            }
        } else {
            (m / (s + t) + m / (r + l)) * (one + a)
        };
        let l = (t * t + lit(4.0)).sqrt();
        crt = two / l;
        srt = t / l;
        clt = (crt + srt * m) / a;
        slt = (ht / ft) * srt / a;
    }
    let (csl, snl, csr, snr) = if swap {
        (srt, crt, slt, clt)
    } else {
        (clt, slt, crt, srt)
    };
    // Correct the signs of the singular values.
    let tsign = match pmax {
        1 => sign(one, csr) * sign(one, csl) * sign(one, f),
        2 => sign(one, snr) * sign(one, csl) * sign(one, g),
        _ => sign(one, snr) * sign(one, snl) * sign(one, h),
    };
    ssmax = sign(ssmax, tsign);
    ssmin = sign(ssmin, tsign * sign(one, f) * sign(one, h));
    Svd2 {
        ssmin,
        ssmax,
        snr,
        csr,
        snl,
        csl,
    }
}

/// Calls `f` with the factors whose product is `cto / cfrom`, one after the
/// other, so that intermediate results neither overflow nor underflow (`xLASCL`).
/// Does nothing if `cfrom` is zero or either is NaN.
pub(crate) fn lascl<R: Real>(cfrom: R, cto: R, mut f: impl FnMut(R)) {
    if cfrom == R::ZERO || cfrom.is_nan() || cto.is_nan() {
        return;
    }
    let (small, big) = (R::SAFE_MIN, R::ONE / R::SAFE_MIN);
    let (mut cfromc, mut ctoc) = (cfrom, cto);
    loop {
        let cfrom1 = cfromc * small;
        if cfrom1 == cfromc {
            // Infinite.
            f(ctoc / cfromc);
            return;
        }
        let cto1 = ctoc / big;
        if cto1 == ctoc {
            // Zero or infinite.
            f(ctoc);
            return;
        }
        if Float::abs(cfrom1) > Float::abs(ctoc) && ctoc != R::ZERO {
            f(small);
            cfromc = cfrom1;
        } else if Float::abs(cto1) > Float::abs(cfromc) {
            f(big);
            ctoc = cto1;
        } else {
            let mul = ctoc / cfromc;
            if mul != R::ONE {
                f(mul);
            }
            return;
        }
    }
}

/// `x *= k` with the whole formula for complex numbers, as in `xLASCL`: infinity times
/// (0, 0) is NaN in both parts then.
pub(crate) fn scale_fully<T: Scalar>(x: Vct<'_, T>, k: T::Real) {
    for i in 0..x.len() {
        x.set(i, x.at(i) * T::from_real(k));
    }
}

/// [`lascl`] for a vector of real numbers.
pub(crate) fn lascl_slice<R: Real>(cfrom: R, cto: R, x: &mut [R]) {
    lascl(cfrom, cto, |mul| x.iter_mut().for_each(|v| *v *= mul));
}

/// Largest magnitude in a tridiagonal or bidiagonal matrix, NaN if there is any
/// (`xLANST` with `NORM = 'M'`).
pub(crate) fn max_abs<'a, R: Real>(parts: impl IntoIterator<Item = &'a [R]>) -> R {
    let mut norm = R::ZERO;
    for part in parts {
        for &x in part {
            let x = Float::abs(x);
            if norm < x || x.is_nan() {
                norm = x;
            }
        }
    }
    norm
}

/// Applies a sequence of rotations to adjacent columns, one per element of `c` and
/// `s`: columns `j` and `j + 1` become `c[j] * a_j + s[j] * a_{j+1}` and
/// `c[j] * a_{j+1} - s[j] * a_j` (`xLASR` with `SIDE = 'R'`, `PIVOT = 'V'`).
///
/// `forward` runs through the columns in ascending order, otherwise the last pair
/// comes first.
#[track_caller]
pub(crate) fn rotate_columns<T: Scalar>(
    forward: bool,
    c: &[T::Real],
    s: &[T::Real],
    a: Mat<'_, T>,
) {
    let n = a.cols();
    if a.rows() == 0 || n <= 1 {
        return;
    }
    assert!(
        c.len() == n - 1 && s.len() == n - 1,
        "one rotation per pair of columns"
    );
    // SAFETY: the view vouches for all elements, and the lengths were checked.
    unsafe { T::Real::dispatch(RotateColumns { forward, c, s, a }) }
}

struct RotateColumns<'a, T: Scalar> {
    forward: bool,
    c: &'a [T::Real],
    s: &'a [T::Real],
    a: Mat<'a, T>,
}

impl<T: Scalar> Kernel<T::Real> for RotateColumns<'_, T> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        // SAFETY: an element is `PARTS` reals.
        unsafe { rotate_rows::<S, T>(&self, self.a.rows() * T::PARTS, self.a.as_ptr().cast()) }
    }
}

/// Handles `m` rows of reals, a few vectors at a time.
#[inline(always)]
unsafe fn rotate_rows<S: Simd, T: Scalar<Real = S::E>>(
    k: &RotateColumns<'_, T>,
    m: usize,
    a: *mut S::E,
) {
    // SAFETY: the caller vouches for `m` reals in every column.
    unsafe {
        let mut i = 0;
        while m - i >= 4 * S::N {
            rotate_vectors::<S, T, 4>(k, a.add(i));
            i += 4 * S::N;
        }
        while m - i >= S::N {
            rotate_vectors::<S, T, 1>(k, a.add(i));
            i += S::N;
        }
        if S::N > T::PARTS && i < m {
            rotate_rows::<S::Half, T>(k, m - i, a.add(i));
        }
    }
}

#[inline(always)]
unsafe fn rotate_vectors<S: Simd, T: Scalar<Real = S::E>, const U: usize>(
    k: &RotateColumns<'_, T>,
    a: *mut S::E,
) {
    let ld = k.a.ld() * T::PARTS;
    let n = k.c.len();
    // SAFETY: the caller vouches for `U` vectors in each of the `n + 1` columns.
    unsafe {
        // The column that takes part in two consecutive rotations stays in
        // registers.
        let mut shared = [S::zero(); U];
        let first = a.add(if k.forward { 0 } else { n * ld });
        for u in 0..U {
            shared[u] = S::load(first.add(u * S::N));
        }
        for l in 0..n {
            let j = if k.forward { l } else { n - 1 - l };
            let (c, s) = (*k.c.get_unchecked(j), *k.s.get_unchecked(j));
            let (from, to) = if k.forward { (j + 1, j) } else { (j, j + 1) };
            let (from, to) = (a.add(from * ld), a.add(to * ld));
            // LAPACK leaves this case out. It would change signs of zeros.
            let is_identity = c == S::E::ONE && s == S::E::ZERO;
            let (c, s) = (S::splat(c), S::splat(s));
            for u in 0..U {
                let at = u * S::N;
                let next = S::load(from.add(at));
                let (done, rest) = if is_identity {
                    (shared[u], next)
                } else if k.forward {
                    rotated::<S, T>(c, s, shared[u], next)
                } else {
                    let (lo, hi) = rotated::<S, T>(c, s, next, shared[u]);
                    (hi, lo)
                };
                S::store(to.add(at), done);
                shared[u] = rest;
            }
        }
        let last = a.add(if k.forward { n * ld } else { 0 });
        for u in 0..U {
            S::store(last.add(u * S::N), shared[u]);
        }
    }
}

/// `(c * x + s * y, c * y - s * x)`.
///
/// Fortran converts the factors to complex numbers for complex `x` and `y`. The products
/// with their imaginary parts change nothing but signs of zeros.
#[inline(always)]
unsafe fn rotated<S: Simd, T: Scalar>(c: S::V, s: S::V, x: S::V, y: S::V) -> (S::V, S::V) {
    // SAFETY: the caller runs on a CPU that supports `S`.
    unsafe {
        if T::COMPLEX {
            let zeros = S::alternate(-S::E::ZERO, S::E::ZERO);
            let times = |k: S::V, v: S::V| S::mul_add(k, v, S::mul(zeros, S::swap_pairs(v)));
            (
                S::add(times(s, y), times(c, x)),
                S::sub(times(c, y), times(s, x)),
            )
        } else {
            (
                S::mul_add(s, y, S::mul(c, x)),
                S::neg_mul_add(s, x, S::mul(c, y)),
            )
        }
    }
}
