//! Roots of the secular equation that arises when a diagonal matrix is modified
//! by a matrix of rank one: `xLAED4`, `xLAED5`, `xLAED6` for eigenvalues and
//! `xLASD4`, `xLASD5` for singular values.
//!
//! Each root lies between two poles of a rational function and is found by
//! interpolating that function near the poles (Li, LAPACK Working Note 89). The
//! sums over all poles are vectorised, everything else follows the Fortran line
//! by line, since the switching rules are delicate.

use crate::blas::simd::{Kernel, Simd};
use crate::scalar::{Real, lit, sign};
use rnp_math::Float;

/// Contribution of the poles on one side of a root.
struct Poles<R> {
    /// `sum(z[j]^2 / delta[j])`.
    f: R,
    /// `sum((z[j] / delta[j])^2)`.
    df: R,
    /// Sum of all partial sums of `f`, starting from the farthest pole; bounds
    /// the rounding error.
    err: R,
}

struct SumPoles<'a, R> {
    z: &'a [R],
    delta: &'a [R],
    /// Second factor of the distances, for singular values; empty otherwise.
    work: &'a [R],
    /// Whether the last pole is the farthest one, rather than the first.
    above: bool,
}

impl<R: Real> Kernel<R> for SumPoles<'_, R> {
    type Out = Poles<R>;

    #[inline(always)]
    unsafe fn run<S: Simd<E = R>>(self) -> Poles<R> {
        #[inline(always)]
        unsafe fn go<S: Simd>(k: &SumPoles<'_, S::E>, start: usize, sums: &mut Poles<S::E>) {
            let m = k.z.len();
            let mut j = start;
            if m - j >= S::N {
                // SAFETY: all slices have the same length, unless `work` is empty.
                unsafe {
                    // How many partial sums the term of a pole takes part in.
                    let mut counts = [S::E::ZERO; 16];
                    for (l, c) in counts[..S::N].iter_mut().enumerate() {
                        *c = S::E::from_usize(if k.above { j + l + 1 } else { m - j - l });
                    }
                    let mut count = S::load(counts.as_ptr());
                    let lanes = S::E::from_usize(S::N);
                    let step = S::splat(if k.above { lanes } else { -lanes });
                    let (mut f, mut df, mut err) = (S::zero(), S::zero(), S::zero());
                    while m - j >= S::N {
                        let z = S::load(k.z.as_ptr().add(j));
                        let mut delta = S::load(k.delta.as_ptr().add(j));
                        if !k.work.is_empty() {
                            delta = S::mul(delta, S::load(k.work.as_ptr().add(j)));
                        }
                        let t = S::div(z, delta);
                        let term = S::mul(z, t);
                        f = S::add(f, term);
                        df = S::mul_add(t, t, df);
                        err = S::mul_add(count, term, err);
                        count = S::add(count, step);
                        j += S::N;
                    }
                    sums.f += S::sum(f);
                    sums.df += S::sum(df);
                    sums.err += S::sum(err);
                }
            }
            if S::N > 1 && j < m {
                // SAFETY: as above.
                unsafe { go::<S::Half>(k, j, sums) }
            }
        }
        let mut sums = Poles {
            f: R::ZERO,
            df: R::ZERO,
            err: R::ZERO,
        };
        // SAFETY: forwarded.
        unsafe { go::<S>(&self, 0, &mut sums) };
        sums
    }
}

/// Sums over poles; `work` may be empty.
fn poles<R: Real>(z: &[R], delta: &[R], work: &[R], above: bool) -> Poles<R> {
    assert!(delta.len() == z.len() && (work.is_empty() || work.len() == z.len()));
    // SAFETY: the lengths match.
    unsafe {
        R::dispatch(SumPoles {
            z,
            delta,
            work,
            above,
        })
    }
}

/// Root of `c * x^2 - a * x + b` that the interpolation is after.
fn near_root<R: Real>(a: R, b: R, c: R) -> R {
    let disc = Float::abs(a * a - lit::<R>(4.0) * b * c).sqrt();
    if a <= R::ZERO {
        (a - disc) / (R::TWO * c)
    } else {
        R::TWO * b / (a + disc)
    }
}

/// The other root, used beyond the last pole.
fn far_root<R: Real>(a: R, b: R, c: R) -> R {
    let disc = Float::abs(a * a - lit::<R>(4.0) * b * c).sqrt();
    if a >= R::ZERO {
        (a + disc) / (R::TWO * c)
    } else {
        R::TWO * b / (a - disc)
    }
}

/// First guess for the last root; `del` is the distance between the last poles.
fn last_guess<R: Real>(c: R, del: R, z1: R, z2: R) -> R {
    let a = -c * del + z1 * z1 + z2 * z2;
    let b = z2 * z2 * del;
    let disc = (a * a + lit::<R>(4.0) * b * c).sqrt();
    if a < R::ZERO {
        R::TWO * b / (disc - a)
    } else {
        (a + disc) / (R::TWO * c)
    }
}

/// Computes root `i` of `1 + rho * sum(z[j]^2 / (d[j] - x))`, that is, an
/// eigenvalue of `diag(d) + rho * z * z^T` (`xLAED4`).
///
/// `d` must be in ascending order, `rho` positive and `z` of norm 1. `delta`
/// receives `d[j] - x`, or for one or two poles the eigenvector itself. Returns
/// `None` if the iteration does not converge.
pub(crate) fn laed4<R: Real>(i: usize, d: &[R], z: &[R], delta: &mut [R], rho: R) -> Option<R> {
    let n = d.len();
    assert!(i < n && z.len() == n && delta.len() == n);
    match n {
        1 => {
            delta[0] = R::ONE;
            Some(d[0] + rho * z[0] * z[0])
        }
        2 => Some(laed5(i, d, z, delta, rho)),
        _ if i == n - 1 => laed4_last(d, z, delta, rho),
        _ => laed4_interior(i, d, z, delta, rho),
    }
}

/// Iterations allowed in [`laed4`].
const EIGEN_MAXIT: usize = 30;

fn laed4_last<R: Real>(d: &[R], z: &[R], delta: &mut [R], rho: R) -> Option<R> {
    let (zero, one, two, eight) = (R::ZERO, R::ONE, R::TWO, lit::<R>(8.0));
    let eps = R::EPS;
    let rhoinv = one / rho;
    let l = d.len() - 1;
    let midpt = rho / two;
    for (e, &x) in delta.iter_mut().zip(d) {
        *e = (x - d[l]) - midpt;
    }
    let c = rhoinv + poles(&z[..l - 1], &delta[..l - 1], &[], false).f;
    let w = c + z[l - 1] * z[l - 1] / delta[l - 1] + z[l] * z[l] / delta[l];
    let del = d[l] - d[l - 1];
    let (mut tau, mut lower, mut upper);
    if w <= zero {
        let temp = z[l - 1] * z[l - 1] / (d[l] - d[l - 1] + rho) + z[l] * z[l] / rho;
        tau = if c <= temp {
            rho
        } else {
            last_guess(c, del, z[l - 1], z[l])
        };
        (lower, upper) = (midpt, rho);
    } else {
        tau = last_guess(c, del, z[l - 1], z[l]);
        (lower, upper) = (zero, midpt);
    }
    for (e, &x) in delta.iter_mut().zip(d) {
        *e = (x - d[l]) - tau;
    }

    let evaluate = |delta: &[R], tau: R| {
        let psi = poles(&z[..l], &delta[..l], &[], false);
        let temp = z[l] / delta[l];
        let (phi, dphi) = (z[l] * temp, temp * temp);
        let err = eight * (-phi - psi.f) + Float::abs(psi.err) - phi
            + rhoinv
            + Float::abs(tau) * (psi.df + dphi);
        (rhoinv + phi + psi.f, psi.df, dphi, err)
    };
    let (mut w, mut dpsi, mut dphi, mut err) = evaluate(delta, tau);
    for niter in 2..=EIGEN_MAXIT {
        if Float::abs(w) <= eps * err {
            return Some(d[l] + tau);
        }
        if w <= zero {
            lower = Float::max(lower, tau);
        } else {
            upper = Float::min(upper, tau);
        }
        let (d1, d2) = (delta[l - 1], delta[l]);
        let mut c = w - d1 * dpsi - d2 * dphi;
        let a = (d1 + d2) * w - d1 * d2 * (dpsi + dphi);
        let b = d1 * d2 * w;
        let newton = -w / (dpsi + dphi);
        let first = niter == 2;
        if first && c < zero {
            c = Float::abs(c);
        }
        let mut eta = if first && c == zero {
            newton
        } else {
            far_root(a, b, c)
        };
        // The step must go towards the root.
        if w * eta > zero {
            eta = newton;
        }
        if tau + eta > upper || tau + eta < lower {
            let half = if w < zero {
                (upper - tau) / two
            } else {
                (lower - tau) / two
            };
            eta = if first && lower <= tau + newton && tau + newton <= upper {
                sign(one, newton) * Float::abs(newton).sqrt() * Float::abs(half).sqrt()
            } else {
                half
            };
        }
        for e in delta.iter_mut() {
            *e -= eta;
        }
        tau += eta;
        (w, dpsi, dphi, err) = evaluate(delta, tau);
    }
    None
}

fn laed4_interior<R: Real>(i: usize, d: &[R], z: &[R], delta: &mut [R], rho: R) -> Option<R> {
    let (zero, one, two, three) = (R::ZERO, R::ONE, R::TWO, lit::<R>(3.0));
    let (four, eight, ten) = (lit::<R>(4.0), lit::<R>(8.0), lit::<R>(10.0));
    let eps = R::EPS;
    let rhoinv = one / rho;
    let n = d.len();
    let i1 = i + 1;
    let del = d[i1] - d[i];
    let midpt = del / two;
    for (e, &x) in delta.iter_mut().zip(d) {
        *e = (x - d[i]) - midpt;
    }
    let psi = poles(&z[..i], &delta[..i], &[], false).f;
    let phi = poles(&z[i + 2..], &delta[i + 2..], &[], true).f;
    let c = rhoinv + psi + phi;
    let w = c + z[i] * z[i] / delta[i] + z[i1] * z[i1] / delta[i1];
    // Measure distances from whichever pole is closer to the root.
    let orgati = w > zero;
    let (mut tau, mut lower, mut upper);
    if orgati {
        let a = c * del + z[i] * z[i] + z[i1] * z[i1];
        let b = z[i] * z[i] * del;
        let disc = Float::abs(a * a - four * b * c).sqrt();
        tau = if a > zero {
            two * b / (a + disc)
        } else {
            (a - disc) / (two * c)
        };
        (lower, upper) = (zero, midpt);
    } else {
        let a = c * del - z[i] * z[i] - z[i1] * z[i1];
        let b = z[i1] * z[i1] * del;
        let disc = Float::abs(a * a + four * b * c).sqrt();
        tau = if a < zero {
            two * b / (a - disc)
        } else {
            -(a + disc) / (two * c)
        };
        (lower, upper) = (-midpt, zero);
    }
    let ii = if orgati { i } else { i1 };
    for (e, &x) in delta.iter_mut().zip(d) {
        *e = (x - d[ii]) - tau;
    }

    struct Value<R> {
        /// The function without the pole `ii`.
        rest: R,
        psi: R,
        phi: R,
        dpsi: R,
        dphi: R,
        w: R,
        dw: R,
        err: R,
    }
    let evaluate = |delta: &[R], tau: R| {
        let psi = poles(&z[..ii], &delta[..ii], &[], false);
        let phi = poles(&z[ii + 1..], &delta[ii + 1..], &[], true);
        let temp = z[ii] / delta[ii];
        let dw = psi.df + phi.df + temp * temp;
        let temp = z[ii] * temp;
        let rest = rhoinv + phi.f + psi.f;
        let err = eight * (phi.f - psi.f)
            + (Float::abs(psi.err) + phi.err)
            + two * rhoinv
            + three * Float::abs(temp)
            + Float::abs(tau) * dw;
        let (dpsi, dphi) = (psi.df, phi.df);
        Value {
            rest,
            psi: psi.f,
            phi: phi.f,
            dpsi,
            dphi,
            w: rest + temp,
            dw,
            err,
        }
    };
    let mut v = evaluate(delta, tau);
    // Use three poles if the root of the function without pole `ii` is on the
    // same side.
    let three_poles = (if orgati { v.rest < zero } else { v.rest > zero }) && ii > 0 && ii < n - 1;
    let mut switch = false;
    for niter in 2..=EIGEN_MAXIT {
        if Float::abs(v.w) <= eps * v.err {
            return Some(d[ii] + tau);
        }
        let w = v.w;
        if w <= zero {
            lower = Float::max(lower, tau);
        } else {
            upper = Float::min(upper, tau);
        }
        let mut eta = if !three_poles {
            let (di, di1) = (delta[i], delta[i1]);
            let c = if switch {
                let temp = z[ii] / delta[ii];
                if orgati {
                    v.dpsi += temp * temp;
                } else {
                    v.dphi += temp * temp;
                }
                w - di * v.dpsi - di1 * v.dphi
            } else if orgati {
                w - di1 * v.dw - (d[i] - d[i1]) * ((z[i] / di) * (z[i] / di))
            } else {
                w - di * v.dw - (d[i1] - d[i]) * ((z[i1] / di1) * (z[i1] / di1))
            };
            let mut a = (di + di1) * w - di * di1 * v.dw;
            let b = di * di1 * w;
            if c == zero {
                if a == zero {
                    a = if switch {
                        di * di * v.dpsi + di1 * di1 * v.dphi
                    } else if orgati {
                        z[i] * z[i] + di1 * di1 * (v.dpsi + v.dphi)
                    } else {
                        z[i1] * z[i1] + di * di * (v.dpsi + v.dphi)
                    };
                }
                b / a
            } else {
                near_root(a, b, c)
            }
        } else {
            let (below, above) = (ii - 1, ii + 1);
            let (db, da) = (delta[below], delta[above]);
            let temp = rhoinv + v.psi + v.phi;
            let (c, z1, z3);
            if switch {
                c = temp - db * v.dpsi - da * v.dphi;
                z1 = db * db * v.dpsi;
                z3 = da * da * v.dphi;
            } else if orgati {
                let t = z[below] / db;
                let t = t * t;
                c = temp - da * (v.dpsi + v.dphi) - (d[below] - d[above]) * t;
                z1 = z[below] * z[below];
                z3 = da * da * ((v.dpsi - t) + v.dphi);
            } else {
                let t = z[above] / da;
                let t = t * t;
                c = temp - db * (v.dpsi + v.dphi) - (d[above] - d[below]) * t;
                z1 = db * db * (v.dpsi + (v.dphi - t));
                z3 = z[above] * z[above];
            }
            let zz = [z1, z[ii] * z[ii], z3];
            laed6(niter == 2, orgati, c, [db, delta[ii], da], zz, w)?
        };
        if w * eta >= zero {
            eta = -w / v.dw;
        }
        if tau + eta > upper || tau + eta < lower {
            let half = if w < zero {
                (upper - tau) / two
            } else {
                (lower - tau) / two
            };
            let newton = -w / v.dw;
            eta = if niter > 2 && lower <= tau + newton && tau + newton <= upper {
                sign(one, newton) * Float::abs(newton).sqrt() * Float::abs(half).sqrt()
            } else {
                half
            };
        }
        let before = w;
        for e in delta.iter_mut() {
            *e -= eta;
        }
        tau += eta;
        v = evaluate(delta, tau);
        // Change the interpolation scheme if the last one made little progress.
        let slow = Float::abs(before) / ten;
        if niter == 2 {
            switch = if orgati { -v.w > slow } else { v.w > slow };
        } else if v.w * before > zero && Float::abs(v.w) > slow {
            switch = !switch;
        }
    }
    None
}

/// [`laed4`] for two poles: closed formulas. `delta` receives the eigenvector.
fn laed5<R: Real>(i: usize, d: &[R], z: &[R], delta: &mut [R], rho: R) -> R {
    let (zero, one, two, four) = (R::ZERO, R::ONE, R::TWO, lit::<R>(4.0));
    let del = d[1] - d[0];
    let sum = rho * (z[0] * z[0] + z[1] * z[1]);
    let root;
    if i == 0 && one + two * rho * (z[1] * z[1] - z[0] * z[0]) / del > zero {
        let b = del + sum;
        let c = rho * z[0] * z[0] * del;
        let tau = two * c / (b + Float::abs(b * b - four * c).sqrt());
        root = d[0] + tau;
        delta[0] = -z[0] / tau;
        delta[1] = z[1] / (del - tau);
    } else {
        let b = -del + sum;
        let c = rho * z[1] * z[1] * del;
        let disc = (b * b + four * c).sqrt();
        let tau = match (i == 0, b > zero) {
            (true, true) => -two * c / (b + disc),
            (true, false) => (b - disc) / two,
            (false, true) => (b + disc) / two,
            (false, false) => two * c / (-b + disc),
        };
        root = d[1] + tau;
        delta[0] = -z[0] / (del + tau);
        delta[1] = -z[1] / tau;
    }
    let norm = (delta[0] * delta[0] + delta[1] * delta[1]).sqrt();
    delta[0] /= norm;
    delta[1] /= norm;
    root
}

/// Root closest to the origin of
/// `rho + z[0] / (d[0] - x) + z[1] / (d[1] - x) + z[2] / (d[2] - x)`, between
/// `d[1]` and `d[2]` if `orgati` is set and between `d[0]` and `d[1]` otherwise
/// (`xLAED6`). `finit` is the value at 0.
pub(crate) fn laed6<R: Real>(
    first: bool,
    orgati: bool,
    rho: R,
    d: [R; 3],
    z: [R; 3],
    finit: R,
) -> Option<R> {
    const MAXIT: usize = 40;
    let (zero, one, two) = (R::ZERO, R::ONE, R::TWO);
    let (four, eight) = (lit::<R>(4.0), lit::<R>(8.0));
    let eps = R::EPS;
    let size =
        |a: R, b: R, c: R| Float::max(Float::max(Float::abs(a), Float::abs(b)), Float::abs(c));
    let (mut lower, mut upper) = if orgati { (d[1], d[2]) } else { (d[0], d[1]) };
    if finit < zero {
        lower = zero;
    } else {
        upper = zero;
    }
    let mut tau = zero;
    if first {
        let (a, b, c);
        if orgati {
            let temp = (d[2] - d[1]) / two;
            c = rho + z[0] / ((d[0] - d[1]) - temp);
            a = c * (d[1] + d[2]) + z[1] + z[2];
            b = c * d[1] * d[2] + z[1] * d[2] + z[2] * d[1];
        } else {
            let temp = (d[0] - d[1]) / two;
            c = rho + z[2] / ((d[2] - d[1]) - temp);
            a = c * (d[0] + d[1]) + z[0] + z[1];
            b = c * d[0] * d[1] + z[0] * d[1] + z[1] * d[0];
        }
        let temp = size(a, b, c);
        let (a, b, c) = (a / temp, b / temp, c / temp);
        tau = if c == zero { b / a } else { near_root(a, b, c) };
        if tau < lower || tau > upper {
            tau = (lower + upper) / two;
        }
        if d[0] == tau || d[1] == tau || d[2] == tau {
            tau = zero;
        } else {
            let mut temp = finit;
            for l in 0..3 {
                temp += tau * z[l] / (d[l] * (d[l] - tau));
            }
            if temp <= zero {
                lower = tau;
            } else {
                upper = tau;
            }
            if Float::abs(finit) <= Float::abs(temp) {
                tau = zero;
            }
        }
    }

    // Scale up if the nearest pole is so close that squares would overflow.
    let small1 = two.powi(if R::MANTISSA_DIGITS == 24 { -42 } else { -340 });
    let small2 = small1 * small1;
    let near = if orgati {
        Float::min(Float::abs(d[1] - tau), Float::abs(d[2] - tau))
    } else {
        Float::min(Float::abs(d[0] - tau), Float::abs(d[1] - tau))
    };
    let mut unscale = one;
    let (mut d, mut z) = (d, z);
    if near <= small1 {
        unscale = if near <= small2 { small2 } else { small1 };
        let up = one / unscale;
        for l in 0..3 {
            d[l] *= up;
            z[l] *= up;
        }
        tau *= up;
        lower *= up;
        upper *= up;
    }

    let (mut fc, mut df, mut ddf) = (zero, zero, zero);
    for l in 0..3 {
        let temp = one / (d[l] - tau);
        let temp1 = z[l] * temp;
        let temp2 = temp1 * temp;
        fc += temp1 / d[l];
        df += temp2;
        ddf += temp2 * temp;
    }
    let mut f = finit + tau * fc;
    if Float::abs(f) <= zero {
        return Some(tau * unscale);
    }
    if f <= zero {
        lower = tau;
    } else {
        upper = tau;
    }
    for _ in 2..=MAXIT {
        let (t1, t2) = if orgati {
            (d[1] - tau, d[2] - tau)
        } else {
            (d[0] - tau, d[1] - tau)
        };
        let a = (t1 + t2) * f - t1 * t2 * df;
        let b = t1 * t2 * f;
        let c = f - (t1 + t2) * df + t1 * t2 * ddf;
        let temp = size(a, b, c);
        let (a, b, c) = (a / temp, b / temp, c / temp);
        let mut eta = if c == zero { b / a } else { near_root(a, b, c) };
        if f * eta >= zero {
            eta = -f / df;
        }
        tau += eta;
        if tau < lower || tau > upper {
            tau = (lower + upper) / two;
        }
        let mut err = zero;
        (fc, df, ddf) = (zero, zero, zero);
        for l in 0..3 {
            if d[l] - tau == zero {
                return Some(tau * unscale);
            }
            let temp = one / (d[l] - tau);
            let temp1 = z[l] * temp;
            let temp2 = temp1 * temp;
            let temp4 = temp1 / d[l];
            fc += temp4;
            err += Float::abs(temp4);
            df += temp2;
            ddf += temp2 * temp;
        }
        f = finit + tau * fc;
        err = eight * (Float::abs(finit) + Float::abs(tau) * err) + Float::abs(tau) * df;
        if Float::abs(f) <= four * eps * err || (upper - lower) <= four * eps * Float::abs(tau) {
            return Some(tau * unscale);
        }
        if f <= zero {
            lower = tau;
        } else {
            upper = tau;
        }
    }
    None
}

/// Iterations allowed in [`lasd4`].
const SINGULAR_MAXIT: usize = 400;

/// Computes the square root of eigenvalue `i` of `diag(d)^2 + rho * z * z^T`
/// (`xLASD4`).
///
/// `d` must be non-negative and in ascending order, `rho` positive and `z` of
/// norm 1. `delta` receives `d[j] - sigma` and `work` receives `d[j] + sigma`
/// (or ones, for a single pole). Returns `None` if the iteration does not
/// converge.
pub(crate) fn lasd4<R: Real>(
    i: usize,
    d: &[R],
    z: &[R],
    delta: &mut [R],
    rho: R,
    work: &mut [R],
) -> Option<R> {
    let n = d.len();
    assert!(i < n && z.len() == n && delta.len() == n && work.len() == n);
    match n {
        1 => {
            delta[0] = R::ONE;
            work[0] = R::ONE;
            Some((d[0] * d[0] + rho * z[0] * z[0]).sqrt())
        }
        2 => Some(lasd5(i, d, z, delta, rho, work)),
        _ if i == n - 1 => lasd4_last(d, z, delta, rho, work),
        _ => lasd4_interior(i, d, z, delta, rho, work),
    }
}

/// `delta = d - (origin + tau)`, `work = d + (origin + tau)`.
fn set_distances<R: Real>(d: &[R], origin: R, tau: R, delta: &mut [R], work: &mut [R]) {
    for ((&x, e), w) in d.iter().zip(delta).zip(work) {
        *e = (x - origin) - tau;
        *w = x + origin + tau;
    }
}

/// Moves the origin of both distances by `eta`.
fn shift_distances<R: Real>(eta: R, delta: &mut [R], work: &mut [R]) {
    for (e, w) in delta.iter_mut().zip(work) {
        *e -= eta;
        *w += eta;
    }
}

fn lasd4_last<R: Real>(d: &[R], z: &[R], delta: &mut [R], rho: R, work: &mut [R]) -> Option<R> {
    let (zero, one, two, eight) = (R::ZERO, R::ONE, R::TWO, lit::<R>(8.0));
    let eps = R::EPS;
    let rhoinv = one / rho;
    let l = d.len() - 1;
    let dl = d[l];
    let temp = rho / two;
    set_distances(d, dl, temp / (dl + (dl * dl + temp).sqrt()), delta, work);
    let c = rhoinv + poles(&z[..l - 1], &delta[..l - 1], &work[..l - 1], false).f;
    let w =
        c + z[l - 1] * z[l - 1] / (delta[l - 1] * work[l - 1]) + z[l] * z[l] / (delta[l] * work[l]);
    let guess = || {
        let delsq = (dl - d[l - 1]) * (dl + d[l - 1]);
        let tau2 = last_guess(c, delsq, z[l - 1], z[l]);
        tau2 / (dl + (dl * dl + tau2).sqrt())
    };
    let tau = if w <= zero {
        let temp1 = (dl * dl + rho).sqrt();
        let temp = z[l - 1] * z[l - 1]
            / ((d[l - 1] + temp1) * (dl - d[l - 1] + rho / (dl + temp1)))
            + z[l] * z[l] / rho;
        if c <= temp { rho } else { guess() }
    } else {
        guess()
    };
    let mut sigma = dl + tau;
    set_distances(d, dl, tau, delta, work);

    let evaluate = |delta: &[R], work: &[R]| {
        let psi = poles(&z[..l], &delta[..l], &work[..l], false);
        let temp = z[l] / (delta[l] * work[l]);
        let (phi, dphi) = (z[l] * temp, temp * temp);
        let err = eight * (-phi - psi.f) + Float::abs(psi.err) - phi + rhoinv;
        (rhoinv + phi + psi.f, psi.df, dphi, err)
    };
    let (mut w, mut dpsi, mut dphi, mut err) = evaluate(delta, work);
    for niter in 2..=SINGULAR_MAXIT {
        if Float::abs(w) <= eps * err {
            return Some(sigma);
        }
        let first = niter == 2;
        let (d1, d2) = (work[l - 1] * delta[l - 1], work[l] * delta[l]);
        let mut c = w - d1 * dpsi - d2 * dphi;
        let a = (d2 + d1) * w - d2 * d1 * (dpsi + dphi);
        let b = d2 * d1 * w;
        if first && c < zero {
            c = Float::abs(c);
        }
        let mut eta = if first && c == zero {
            rho - sigma * sigma
        } else {
            far_root(a, b, c)
        };
        if w * eta > zero {
            eta = -w / (dpsi + dphi);
        }
        let temp = eta - d2;
        if first {
            if temp > rho {
                eta = rho + d2;
            }
        } else if temp <= zero {
            eta /= two;
        }
        eta /= sigma + (eta + sigma * sigma).sqrt();
        sigma += eta;
        shift_distances(eta, delta, work);
        (w, dpsi, dphi, err) = evaluate(delta, work);
    }
    None
}

fn lasd4_interior<R: Real>(
    i: usize,
    d: &[R],
    z: &[R],
    delta: &mut [R],
    rho: R,
    work: &mut [R],
) -> Option<R> {
    let (zero, one, two, three) = (R::ZERO, R::ONE, R::TWO, lit::<R>(3.0));
    let (four, eight, ten) = (lit::<R>(4.0), lit::<R>(8.0), lit::<R>(10.0));
    let eps = R::EPS;
    let rhoinv = one / rho;
    let n = d.len();
    let i1 = i + 1;
    let delsq = (d[i1] - d[i]) * (d[i1] + d[i]);
    let delsq2 = delsq / two;
    let sq2 = ((d[i] * d[i] + d[i1] * d[i1]) / two).sqrt();
    set_distances(d, d[i], delsq2 / (d[i] + sq2), delta, work);
    let psi = poles(&z[..i], &delta[..i], &work[..i], false).f;
    let phi = poles(&z[i + 2..], &delta[i + 2..], &work[i + 2..], true).f;
    let c = rhoinv + psi + phi;
    let w = c + z[i] * z[i] / (work[i] * delta[i]) + z[i1] * z[i1] / (work[i1] * delta[i1]);
    let mut geomavg = false;
    let orgati = w > zero;
    let ii = if orgati { i } else { i1 };
    let (mut tau, mut lower, mut upper);
    if orgati {
        lower = zero;
        upper = delsq2 / (d[i] + sq2);
        let a = c * delsq + z[i] * z[i] + z[i1] * z[i1];
        let b = z[i] * z[i] * delsq;
        let disc = Float::abs(a * a - four * b * c).sqrt();
        let tau2 = if a > zero {
            two * b / (a + disc)
        } else {
            (a - disc) / (two * c)
        };
        tau = tau2 / (d[i] + (d[i] * d[i] + tau2).sqrt());
        let temp = eps.sqrt();
        if d[i] <= temp * d[i1] && Float::abs(z[i]) <= temp && d[i] > zero {
            tau = Float::min(ten * d[i], upper);
            geomavg = true;
        }
    } else {
        lower = -delsq2 / (d[ii] + sq2);
        upper = zero;
        let a = c * delsq - z[i] * z[i] - z[i1] * z[i1];
        let b = z[i1] * z[i1] * delsq;
        let disc = Float::abs(a * a + four * b * c).sqrt();
        let tau2 = if a < zero {
            two * b / (a - disc)
        } else {
            -(a + disc) / (two * c)
        };
        tau = tau2 / (d[i1] + Float::abs(d[i1] * d[i1] + tau2).sqrt());
    }
    let mut sigma = d[ii] + tau;
    set_distances(d, d[ii], tau, delta, work);

    struct Value<R> {
        /// The function without the pole `ii`.
        rest: R,
        psi: R,
        phi: R,
        dpsi: R,
        dphi: R,
        w: R,
        dw: R,
        err: R,
    }
    let evaluate = |delta: &[R], work: &[R]| {
        let psi = poles(&z[..ii], &delta[..ii], &work[..ii], false);
        let phi = poles(&z[ii + 1..], &delta[ii + 1..], &work[ii + 1..], true);
        let temp = z[ii] / (work[ii] * delta[ii]);
        let dw = psi.df + phi.df + temp * temp;
        let temp = z[ii] * temp;
        let rest = rhoinv + phi.f + psi.f;
        let err = eight * (phi.f - psi.f)
            + (Float::abs(psi.err) + phi.err)
            + two * rhoinv
            + three * Float::abs(temp);
        let (dpsi, dphi) = (psi.df, phi.df);
        Value {
            rest,
            psi: psi.f,
            phi: phi.f,
            dpsi,
            dphi,
            w: rest + temp,
            dw,
            err,
        }
    };
    let mut v = evaluate(delta, work);
    let mut three_poles =
        (if orgati { v.rest < zero } else { v.rest > zero }) && ii > 0 && ii < n - 1;
    let mut switch = false;
    for niter in 2..=SINGULAR_MAXIT {
        if Float::abs(v.w) <= eps * v.err {
            return Some(sigma);
        }
        let w = v.w;
        if w <= zero {
            lower = Float::max(lower, tau);
        } else {
            upper = Float::min(upper, tau);
        }
        let mut eta = None;
        if three_poles {
            let (below, above) = (ii - 1, ii + 1);
            let (db, da) = (work[below] * delta[below], work[above] * delta[above]);
            let temp = rhoinv + v.psi + v.phi;
            let (c, z1, z3);
            if switch {
                c = temp - db * v.dpsi - da * v.dphi;
                z1 = db * db * v.dpsi;
                z3 = da * da * v.dphi;
            } else {
                let gap = (d[below] - d[above]) * (d[below] + d[above]);
                if orgati {
                    let t = z[below] / db;
                    let t = t * t;
                    c = (temp - da * (v.dpsi + v.dphi)) - gap * t;
                    z1 = z[below] * z[below];
                    z3 = if v.dpsi < t {
                        da * da * v.dphi
                    } else {
                        da * da * ((v.dpsi - t) + v.dphi)
                    };
                } else {
                    let t = z[above] / da;
                    let t = t * t;
                    c = (temp - db * (v.dpsi + v.dphi)) - (-gap) * t;
                    z1 = if v.dphi < t {
                        db * db * v.dpsi
                    } else {
                        db * db * (v.dpsi + (v.dphi - t))
                    };
                    z3 = z[above] * z[above];
                }
            }
            let dd = [db, delta[ii] * work[ii], da];
            let zz = [z1, z[ii] * z[ii], z3];
            eta = laed6(niter == 2, orgati, c, dd, zz, w);
            // Fall back to two poles for good if that fails.
            three_poles = eta.is_some();
        }
        let mut eta = match eta {
            Some(eta) => eta,
            None => {
                let (di1, di) = (work[i1] * delta[i1], work[i] * delta[i]);
                let c = if switch {
                    let temp = z[ii] / (work[ii] * delta[ii]);
                    if orgati {
                        v.dpsi += temp * temp;
                    } else {
                        v.dphi += temp * temp;
                    }
                    w - di * v.dpsi - di1 * v.dphi
                } else if orgati {
                    w - di1 * v.dw + delsq * ((z[i] / di) * (z[i] / di))
                } else {
                    w - di * v.dw - delsq * ((z[i1] / di1) * (z[i1] / di1))
                };
                let mut a = (di1 + di) * w - di1 * di * v.dw;
                let b = di1 * di * w;
                if c == zero {
                    if a == zero {
                        a = if switch {
                            di * di * v.dpsi + di1 * di1 * v.dphi
                        } else if orgati {
                            z[i] * z[i] + di1 * di1 * (v.dpsi + v.dphi)
                        } else {
                            z[i1] * z[i1] + di * di * (v.dpsi + v.dphi)
                        };
                    }
                    b / a
                } else {
                    near_root(a, b, c)
                }
            }
        };
        if w * eta >= zero {
            eta = -w / v.dw;
        }
        eta /= sigma + (sigma * sigma + eta).sqrt();
        if tau + eta > upper || tau + eta < lower {
            eta = if w < zero {
                (upper - tau) / two
            } else {
                (lower - tau) / two
            };
            if geomavg {
                if w < zero {
                    if tau > zero {
                        eta = (upper * tau).sqrt() - tau;
                    }
                } else if lower > zero {
                    eta = (lower * tau).sqrt() - tau;
                }
            }
        }
        let before = w;
        tau += eta;
        sigma += eta;
        shift_distances(eta, delta, work);
        v = evaluate(delta, work);
        let slow = Float::abs(before) / ten;
        if niter == 2 {
            switch = if orgati { -v.w > slow } else { v.w > slow };
        } else if v.w * before > zero && Float::abs(v.w) > slow {
            switch = !switch;
        }
    }
    None
}

/// [`lasd4`] for two poles: closed formulas.
fn lasd5<R: Real>(i: usize, d: &[R], z: &[R], delta: &mut [R], rho: R, work: &mut [R]) -> R {
    let (zero, one, two) = (R::ZERO, R::ONE, R::TWO);
    let (three, four) = (lit::<R>(3.0), lit::<R>(4.0));
    let del = d[1] - d[0];
    let delsq = del * (d[1] + d[0]);
    let sum = rho * (z[0] * z[0] + z[1] * z[1]);
    let near_first = i == 0 && {
        let t = z[1] * z[1] / (d[0] + three * d[1]) - z[0] * z[0] / (three * d[0] + d[1]);
        one + four * rho * t / del > zero
    };
    if near_first {
        let b = delsq + sum;
        let c = rho * z[0] * z[0] * delsq;
        let tau = two * c / (b + Float::abs(b * b - four * c).sqrt());
        let tau = tau / (d[0] + (d[0] * d[0] + tau).sqrt());
        delta[0] = -tau;
        delta[1] = del - tau;
        work[0] = two * d[0] + tau;
        work[1] = (d[0] + tau) + d[1];
        return d[0] + tau;
    }
    let b = -delsq + sum;
    let c = rho * z[1] * z[1] * delsq;
    let disc = (b * b + four * c).sqrt();
    let tau = if i == 0 {
        let tau = if b > zero {
            -two * c / (b + disc)
        } else {
            (b - disc) / two
        };
        tau / (d[1] + Float::abs(d[1] * d[1] + tau).sqrt())
    } else {
        let tau = if b > zero {
            (b + disc) / two
        } else {
            two * c / (-b + disc)
        };
        tau / (d[1] + (d[1] * d[1] + tau).sqrt())
    };
    delta[0] = -(del + tau);
    delta[1] = -tau;
    work[0] = d[0] + tau + d[1];
    work[1] = two * d[1] + tau;
    d[1] + tau
}
