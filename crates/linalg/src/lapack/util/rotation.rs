//! Plane rotations and the eigen- and singular value decompositions of 2 by 2
//! matrices (`f2c_{s,d,c,z}_lapack.c`: `?lartg`, `?rot`, `?lasr`, `?las2`,
//! `?lasv2`, `?lae2`, `?laev2`).

use rustynumpy_math::blas::{self, BlasScalar, Mat, RealScalar, Side, Vector};

use super::{Direct, eps, real, safmin};

/// The rotation that turns `(f, g)` into `(r, 0)`: returns `(c, s, r)` with
///
/// ```text
/// [     c     s ] [ f ]   [ r ]
/// [ -conj(s)  c ] [ g ] = [ 0 ],   c >= 0,  c^2 + |s|^2 = 1
/// ```
///
/// If `g` is zero, `c` is 1. If only `f` is zero, `c` is 0 and `r` is positive.
///
/// This is the algorithm of LAPACK 3.10, which NumPy is compiled with. The older one
/// in `lapack_lite` returns a negative `c` and `r` with the opposite sign for real
/// arguments with `f < 0` and `|f| <= |g|`, and so changes signs of eigenvectors and
/// singular vectors.
pub fn lartg<T: BlasScalar>(f: T, g: T) -> (T::Real, T, T) {
    if T::IS_COMPLEX {
        return lartg_complex(f, g);
    }
    let (c, s, r) = lartg_real(f.real(), g.real());
    (c, T::from_real(s), T::from_real(r))
}

/// A scale factor close to `v` that has a finite reciprocal.
fn scale_factor<R: RealScalar>(v: R) -> R {
    let low = safmin::<R>();
    RealScalar::min(R::ONE / low, RealScalar::max(low, v))
}

fn lartg_real<R: RealScalar>(f: R, g: R) -> (R, R, R) {
    let safmin = safmin::<R>();
    let safmax = R::ONE / safmin;
    let rtmin = safmin.sqrt();
    let rtmax = (safmax / real(2.0)).sqrt();
    let (f1, g1) = (f.abs(), g.abs());
    if g == R::ZERO {
        (R::ONE, R::ZERO, f)
    } else if f == R::ZERO {
        (R::ZERO, R::ONE.copysign(g), g1)
    } else if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
        let d = (f * f + g * g).sqrt();
        let r = d.copysign(f);
        (f1 / d, g / r, r)
    } else {
        let u = scale_factor(RealScalar::max(f1, g1));
        let (fs, gs) = (f / u, g / u);
        let d = (fs * fs + gs * gs).sqrt();
        let r = d.copysign(f);
        (fs.abs() / d, gs / r, r * u)
    }
}

fn lartg_complex<T: BlasScalar>(f: T, g: T) -> (T::Real, T, T) {
    let (zero, one) = (T::Real::ZERO, T::Real::ONE);
    let safmin = safmin::<T::Real>();
    let safmax = one / safmin;
    let rtmin = safmin.sqrt();
    let part = |v: T| RealScalar::max(v.real().abs(), v.imag().abs());
    if g == T::ZERO {
        return (one, T::ZERO, f);
    }
    let g1 = part(g);
    if f == T::ZERO {
        if g.real() == zero || g.imag() == zero {
            let d = g.abs1();
            return (zero, g.conj().unscale(d), T::from_real(d));
        }
        let rtmax = (safmax / real(2.0)).sqrt();
        let u = if g1 > rtmin && g1 < rtmax { one } else { scale_factor(g1) };
        let gs = g.unscale(u);
        let d = gs.abs_sqr().sqrt();
        return (zero, gs.conj().unscale(d), T::from_real(d * u));
    }
    let f1 = part(f);
    let rtmax = (safmax / real(4.0)).sqrt();
    let in_range = |v: T::Real| v > rtmin && v < rtmax;
    // `f` is scaled by `u * w`, `g` by `u`.
    let (mut u, mut w) = (one, one);
    let (mut fs, mut gs) = (f, g);
    if !(in_range(f1) && in_range(g1)) {
        u = scale_factor(RealScalar::max(f1, g1));
        gs = g.unscale(u);
        if f1 / u < rtmin {
            let v = scale_factor(f1);
            w = v / u;
            fs = f.unscale(v);
        } else {
            fs = f.unscale(u);
        }
    }
    let (f2, g2) = (fs.abs_sqr(), gs.abs_sqr());
    let h2 = if w == one { f2 + g2 } else { f2 * (w * w) + g2 };
    // The product of two numbers of modulus one; it is more accurate than a division by
    // sqrt(f2 * h2).
    let unit_product = || gs.conj().unscale(h2.sqrt()) * fs.unscale(f2.sqrt());
    let (c, r, s);
    if f2 >= h2 * safmin {
        c = (f2 / h2).sqrt();
        r = fs.unscale(c);
        s = if f2 > rtmin && h2 < rtmax * real(2.0) {
            unit_product()
        } else {
            gs.conj() * r.unscale(h2)
        };
    } else {
        // The quotient f2 / h2 may be subnormal, h2 / f2 may overflow.
        let d = (f2 * h2).sqrt();
        c = f2 / d;
        r = if c >= safmin { fs.unscale(c) } else { fs.scale(h2 / d) };
        s = unit_product();
    }
    (c * w, s, r.scale(u))
}

/// `(x, y) = (c * x + s * y, c * y - conj(s) * x)` for all elements of two
/// vectors: `?rot` with a real `c` and an `s` of the type of the vectors.
pub unsafe fn rot<T: BlasScalar>(x: Vector<T>, y: Vector<T>, c: T::Real, s: T) {
    if !T::IS_COMPLEX || s.imag() == T::Real::ZERO {
        return x.rot(y, c, s.real());
    }
    assert_eq!(x.len(), y.len(), "rot: lengths differ");
    for i in 0..x.len() {
        let (p, q) = (x.at(i), y.at(i));
        x.set(i, p.scale(c) + s * q);
        y.set(i, q.scale(c) - s.conj() * p);
    }
}

/// Which two rows (or columns) the `i`th rotation of [`lasr`] combines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pivot {
    /// `i` and `i + 1` (`'V'`).
    Variable,
    /// The first one and `i + 1` (`'T'`).
    Top,
    /// `i` and the last one (`'B'`).
    Bottom,
}

/// Apply a sequence of rotations: `a = P * a` (`Side::Left`, to rows) or
/// `a = a * P^T` (`Side::Right`, to columns).
///
/// Rotation `i` turns the lines `x` and `y` given by `pivot` into
/// `c[i] * x + s[i] * y` and `c[i] * y - s[i] * x`. `direct` tells whether the first
/// rotation is applied first or last. There is one rotation less than there are
/// lines.
pub unsafe fn lasr<T: BlasScalar>(
    side: Side,
    pivot: Pivot,
    direct: Direct,
    c: &[T::Real],
    s: &[T::Real],
    a: Mat<T>,
) {
    let a = if side == Side::Left { a } else { a.t() };
    let (m, n) = (a.rows(), a.cols());
    if m < 2 || n == 0 {
        return;
    }
    let count = m - 1;
    let (c, s) = (&c[..count], &s[..count]);
    // All rotations are applied to a few columns at a time, which then stay in
    // the cache.
    let contiguous = a.cs() == 1;
    let step = if contiguous { 256 } else { 16 };
    for k in (0..n).step_by(step) {
        let len = (n - k).min(step);
        let part = a.sub(0, k, m, len);
        let apply = |i: usize| {
            let (c, s) = (c[i], s[i]);
            if c == T::Real::ONE && s == T::Real::ZERO {
                return;
            }
            let (x, y) = match pivot {
                Pivot::Variable => (i, i + 1),
                Pivot::Top => (0, i + 1),
                Pivot::Bottom => (i, m - 1),
            };
            let (x, y) = (part.at_ptr(x, 0), part.at_ptr(y, 0));
            if contiguous {
                return blas::rot(len, x, 1, y, 1, c, s);
            }
            for j in 0..len as isize {
                let (x, y) = (x.offset(j * a.cs()), y.offset(j * a.cs()));
                let (p, q) = (*x, *y);
                *x = p.scale(c) + q.scale(s);
                *y = q.scale(c) - p.scale(s);
            }
        };
        match direct {
            Direct::Forward => (0..count).for_each(apply),
            Direct::Backward => (0..count).rev().for_each(apply),
        }
    }
}

/// The singular values of `[f g; 0 h]`: returns `(ssmin, ssmax)`.
pub fn las2<R: RealScalar>(f: R, g: R, h: R) -> (R, R) {
    let one = R::ONE;
    let (fa, ga, ha) = (f.abs(), g.abs(), h.abs());
    let (fhmn, fhmx) = (RealScalar::min(fa, ha), RealScalar::max(fa, ha));
    if fhmn == R::ZERO {
        if fhmx == R::ZERO {
            return (R::ZERO, ga);
        }
        // In this order both skip a NaN in `g`, as LAPACK does.
        let large = RealScalar::max(ga, fhmx);
        let q = RealScalar::min(ga, fhmx) / large;
        return (R::ZERO, large * (q * q + one).sqrt());
    }
    let a = fhmn / fhmx + one;
    let t = (fhmx - fhmn) / fhmx;
    if ga < fhmx {
        let q = ga / fhmx;
        let au = q * q;
        let c = real::<R>(2.0) / ((a * a + au).sqrt() + (t * t + au).sqrt());
        return (fhmn * c, fhmx / c);
    }
    let au = fhmx / ga;
    if au == R::ZERO {
        // The quotient underflows; the product may not.
        return (fhmn * fhmx / ga, ga);
    }
    let (p, q) = (a * au, t * au);
    let c = one / ((p * p + one).sqrt() + (q * q + one).sqrt());
    let ssmin = fhmn * c * au;
    (ssmin + ssmin, ga / (c + c))
}

/// Result of [`lasv2`]:
///
/// ```text
/// [  csl  snl ] [ f  g ] [ csr -snr ]   [ ssmax   0   ]
/// [ -snl  csl ] [ 0  h ] [ snr  csr ] = [   0   ssmin ]
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sv2<R> {
    /// Singular value of smaller modulus, with a sign.
    pub ssmin: R,
    /// Singular value of larger modulus, with a sign.
    pub ssmax: R,
    /// Sine of the right rotation.
    pub snr: R,
    /// Cosine of the right rotation.
    pub csr: R,
    /// Sine of the left rotation.
    pub snl: R,
    /// Cosine of the left rotation.
    pub csl: R,
}

/// The singular value decomposition of `[f g; 0 h]`.
pub fn lasv2<R: RealScalar>(f: R, g: R, h: R) -> Sv2<R> {
    let (zero, one, two) = (R::ZERO, R::ONE, real::<R>(2.0));
    let sign = |v: R| one.copysign(v);
    // Afterwards |ft| >= |ht|.
    let swap = h.abs() > f.abs();
    let (ft, ht) = if swap { (h, f) } else { (f, h) };
    let (fa, ha) = (ft.abs(), ht.abs());
    let (gt, ga) = (g, g.abs());
    // Which element has the largest modulus: f, g or h.
    let mut pmax = if swap { 3 } else { 1 };
    let (mut ssmin, mut ssmax);
    let (clt, crt, slt, srt);
    if ga == zero {
        (ssmin, ssmax) = (ha, fa);
        (clt, crt, slt, srt) = (one, one, zero, zero);
    } else if ga > fa && fa / ga < eps() {
        // `g` is so large that the rest hardly matters.
        pmax = 2;
        ssmax = ga;
        ssmin = if ha > one { fa / (ga / ha) } else { fa / ga * ha };
        (clt, slt, srt, crt) = (one, ht / gt, one, ft / gt);
    } else {
        if ga > fa {
            pmax = 2;
        }
        let d = fa - ha;
        // d == fa also for infinite f and h.
        let l = if d == fa { one } else { d / fa };
        let m = gt / ft;
        let t = two - l;
        let (mm, tt) = (m * m, t * t);
        let s = (tt + mm).sqrt();
        let r = if l == zero { m.abs() } else { (l * l + mm).sqrt() };
        let a = (s + r) * real(0.5);
        ssmin = ha / a;
        ssmax = fa * a;
        let t = if mm != zero {
            (m / (s + t) + m / (r + l)) * (a + one)
        } else if l == zero {
            // `m` is tiny.
            two.copysign(ft) * sign(gt)
        } else {
            gt / d.copysign(ft) + m / t
        };
        let l = (t * t + real(4.0)).sqrt();
        crt = two / l;
        srt = t / l;
        clt = (crt + srt * m) / a;
        slt = ht / ft * srt / a;
    }
    let (csl, snl, csr, snr) = if swap { (srt, crt, slt, clt) } else { (clt, slt, crt, srt) };
    let tsign = match pmax {
        1 => sign(csr) * sign(csl) * sign(f),
        2 => sign(snr) * sign(csl) * sign(g),
        _ => sign(snr) * sign(snl) * sign(h),
    };
    ssmax = ssmax.copysign(tsign);
    ssmin = ssmin.copysign(tsign * sign(f) * sign(h));
    Sv2 { ssmin, ssmax, snr, csr, snl, csl }
}

/// The eigenvalues of `[a b; b c]`: returns `(rt1, rt2)` with `|rt1| >= |rt2|`.
pub fn lae2<R: RealScalar>(a: R, b: R, c: R) -> (R, R) {
    let (rt1, rt2, _) = eigenvalues(a, b, c);
    (rt1, rt2)
}

/// `(rt1, rt2, rt)`, where `rt` is the distance of the eigenvalues.
fn eigenvalues<R: RealScalar>(a: R, b: R, c: R) -> (R, R, R) {
    let half = real::<R>(0.5);
    let sm = a + c;
    let adf = (a - c).abs();
    let ab = (b + b).abs();
    let (acmx, acmn) = if a.abs() > c.abs() { (a, c) } else { (c, a) };
    let rt = if adf > ab {
        let q = ab / adf;
        adf * (q * q + R::ONE).sqrt()
    } else if adf < ab {
        let q = adf / ab;
        ab * (q * q + R::ONE).sqrt()
    } else {
        // Also for ab = adf = 0.
        ab * real::<R>(2.0).sqrt()
    };
    let rt1 = if sm < R::ZERO {
        (sm - rt) * half
    } else if sm > R::ZERO {
        (sm + rt) * half
    } else {
        // Zero or NaN. For a NaN in `a` or `c` the results are numbers, which
        // `numpy.linalg.eigvalsh([[nan, 1], [1, 1]])` shows.
        return (rt * half, rt * -half, rt);
    };
    // The order of the operations matters: it avoids overflow and cancellation.
    (rt1, acmx / rt1 * acmn - b / rt1 * b, rt)
}

/// The eigenvalue decomposition of `[a b; b c]`: returns `(rt1, rt2, cs1, sn1)` with
/// `|rt1| >= |rt2|`, where `(cs1, sn1)` is the unit eigenvector of `rt1`:
///
/// ```text
/// [  cs1  sn1 ] [ a  b ] [ cs1 -sn1 ]   [ rt1  0  ]
/// [ -sn1  cs1 ] [ b  c ] [ sn1  cs1 ] = [  0  rt2 ]
/// ```
pub fn laev2<R: RealScalar>(a: R, b: R, c: R) -> (R, R, R, R) {
    let (rt1, rt2, rt) = eigenvalues(a, b, c);
    let (sm, df, tb) = (a + c, a - c, b + b);
    let ab = tb.abs();
    let first_negative = sm < R::ZERO;
    let second_positive = df >= R::ZERO;
    let cs = if second_positive { df + rt } else { df - rt };
    let (cs1, sn1);
    if cs.abs() > ab {
        let ct = -tb / cs;
        sn1 = R::ONE / (ct * ct + R::ONE).sqrt();
        cs1 = ct * sn1;
    } else if ab == R::ZERO {
        (cs1, sn1) = (R::ONE, R::ZERO);
    } else {
        let tn = -cs / tb;
        cs1 = R::ONE / (tn * tn + R::ONE).sqrt();
        sn1 = tn * cs1;
    }
    if first_negative != second_positive { (rt1, rt2, -sn1, cs1) } else { (rt1, rt2, cs1, sn1) }
}
