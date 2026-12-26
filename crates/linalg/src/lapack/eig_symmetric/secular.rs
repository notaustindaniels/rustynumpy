//! Roots of the secular equation (`f2c_{s,d}_lapack.c`: `?laed4`, `?laed5`, `?laed6`).
//!
//! The eigenvalues of `diag(d) + rho * z * z^T` with `d` in increasing order and
//! `rho > 0` are the zeros of
//!
//! ```text
//! f(x) = 1 / rho + sum(z[j]^2 / (d[j] - x))
//! ```
//!
//! of which one lies between any two neighbours in `d` and one above the last. Each is
//! computed as its distance from the nearest pole, because the eigenvectors need the
//! differences `d[j] - x` with full relative accuracy.

use rustynumpy_math::blas::RealScalar;

use crate::lapack::util::{eps, real};

/// Evaluations of the secular equation before [`laed4`] gives up.
const MAX_ITERATIONS: usize = 30;

/// Iterations before [`laed6`] gives up.
const MAX_ITERATIONS_THREE_POLES: usize = 40;

/// The `i`th eigenvalue (0-based) of `diag(d) + rho * z * z^T`.
///
/// `d` must be in strictly increasing order, `z` have the norm 1 and no zeros, and `rho`
/// be positive. `delta` receives `d[j] - lambda`, except for one or two rows: a single
/// row gives 1, and two rows give the eigenvector itself, normalised.
///
/// Returns the eigenvalue and `info`, which is 1 if the iteration has not converged.
pub fn laed4<R: RealScalar>(i: usize, d: &[R], z: &[R], delta: &mut [R], rho: R) -> (R, usize) {
    let n = d.len();
    assert!(i < n && z.len() == n && delta.len() == n, "laed4: lengths");
    match n {
        1 => {
            delta[0] = R::ONE;
            (d[0] + rho * z[0] * z[0], 0)
        }
        2 => {
            let (lambda, vector) = laed5(i, [d[0], d[1]], [z[0], z[1]], rho);
            delta.copy_from_slice(&vector);
            (lambda, 0)
        }
        _ if i == n - 1 => last_root(d, z, delta, rho),
        _ => inner_root(i, d, z, delta, rho),
    }
}

/// Square.
fn sqr<R: RealScalar>(v: R) -> R {
    v * v
}

/// The sum of the terms of some poles, its derivative, and a bound for the rounding errors
/// of the sum, all without a factor or sign.
struct Terms<R> {
    value: R,
    slope: R,
    error: R,
}

/// Add up `z^2 / delta`, starting at the poles that are farthest away.
#[inline(always)]
fn add_terms<R: RealScalar>(terms: impl Iterator<Item = (R, R)>, error: R) -> Terms<R> {
    let mut sum = Terms { value: R::ZERO, slope: R::ZERO, error };
    for (z, delta) in terms {
        let t = z / delta;
        sum.value += z * t;
        sum.slope += t * t;
        sum.error += sum.value;
    }
    sum
}

/// `(first zip second)` by value.
#[inline(always)]
fn pairs<'a, R: RealScalar>(
    z: &'a [R],
    delta: &'a [R],
) -> impl DoubleEndedIterator<Item = (R, R)> + 'a {
    z.iter().copied().zip(delta.iter().copied())
}

/// `delta = d - origin - tau`
fn set_origin<R: RealScalar>(d: &[R], origin: R, tau: R, delta: &mut [R]) {
    for (delta, &d) in delta.iter_mut().zip(d) {
        *delta = d - origin - tau;
    }
}

/// Interval that contains the root, relative to the origin.
struct Bracket<R> {
    low: R,
    high: R,
}

impl<R: RealScalar> Bracket<R> {
    /// Use the value `w` of the function at `tau`.
    fn shrink(&mut self, tau: R, w: R) {
        if w <= R::ZERO {
            self.low = RealScalar::max(self.low, tau);
        } else {
            self.high = RealScalar::min(self.high, tau);
        }
    }

    /// The step `eta`, or half of the way to the bound if it leaves the interval.
    fn limit(&self, tau: R, eta: R, w: R) -> R {
        let to = tau + eta;
        if to > self.high || to < self.low {
            let bound = if w < R::ZERO { self.high } else { self.low };
            return (bound - tau) / real(2.0);
        }
        eta
    }
}

/// [`laed4`] for the largest root.
fn last_root<R: RealScalar>(d: &[R], z: &[R], delta: &mut [R], rho: R) -> (R, usize) {
    let (zero, two, four) = (R::ZERO, real::<R>(2.0), real::<R>(4.0));
    let n = d.len();
    let (k, l) = (n - 2, n - 1);
    let eps = eps::<R>();
    let rhoinv = R::ONE / rho;
    let origin = d[l];

    // The initial guess comes from the last two poles, with the others taken at the
    // middle.
    let midpt = rho / two;
    set_origin(d, origin, midpt, delta);
    let mut psi = zero;
    for (z, delta) in pairs(&z[..k], delta) {
        psi += z * z / delta;
    }
    let c = rhoinv + psi;
    let w = c + z[k] * z[k] / delta[k] + z[l] * z[l] / delta[l];
    let guess = || {
        let del = d[l] - d[k];
        let a = -c * del + z[k] * z[k] + z[l] * z[l];
        let b = z[l] * z[l] * del;
        let root = (a * a + b * four * c).sqrt();
        if a < zero { b * two / (root - a) } else { (a + root) / (c * two) }
    };
    let mut tau;
    let mut bracket;
    if w <= zero {
        let limit = z[k] * z[k] / (d[l] - d[k] + rho) + z[l] * z[l] / rho;
        tau = if c <= limit { rho } else { guess() };
        // origin + rho / 2 <= root < origin + tau <= origin + rho
        bracket = Bracket { low: midpt, high: rho };
    } else {
        tau = guess();
        // origin < origin + tau < root < origin + rho / 2
        bracket = Bracket { low: zero, high: midpt };
    }
    set_origin(d, origin, tau, delta);

    let evaluate = |delta: &[R], tau: R| {
        let psi = add_terms(pairs(&z[..l], delta), zero);
        let phi = add_terms(pairs(&z[l..], &delta[l..]), zero);
        let slopes = psi.slope + phi.slope;
        let errors = (-phi.value - psi.value) * real(8.0) + psi.error.abs() - phi.value
            + rhoinv
            + tau.abs() * slopes;
        (rhoinv + phi.value + psi.value, psi.slope, phi.slope, errors)
    };
    let (mut w, mut dpsi, mut dphi, mut errors) = evaluate(delta, tau);
    for iteration in 2..=MAX_ITERATIONS {
        if w.abs() <= eps * errors {
            return (origin + tau, 0);
        }
        bracket.shrink(tau, w);
        // Interpolate with the last two poles.
        let (p, q) = (delta[k], delta[l]);
        let mut c = w - p * dpsi - q * dphi;
        let a = (p + q) * w - p * q * (dpsi + dphi);
        let b = p * q * w;
        if iteration == 2 {
            c = c.abs();
        }
        let mut eta = if iteration == 2 && c == zero {
            bracket.high - tau
        } else {
            let root = (a * a - b * four * c).abs().sqrt();
            if a >= zero { (a + root) / (c * two) } else { b * two / (a - root) }
        };
        // `eta` and `w` must have opposite signs. If rounding errors have spoiled that,
        // take a Newton step.
        if w * eta > zero {
            eta = -w / (dpsi + dphi);
        }
        eta = bracket.limit(tau, eta, w);
        delta.iter_mut().for_each(|v| *v -= eta);
        tau += eta;
        (w, dpsi, dphi, errors) = evaluate(delta, tau);
    }
    (origin + tau, 1)
}

/// [`laed4`] for the root between `d[i]` and `d[i + 1]`.
fn inner_root<R: RealScalar>(i: usize, d: &[R], z: &[R], delta: &mut [R], rho: R) -> (R, usize) {
    let (zero, two, four) = (R::ZERO, real::<R>(2.0), real::<R>(4.0));
    let n = d.len();
    let ip1 = i + 1;
    let eps = eps::<R>();
    let rhoinv = R::ONE / rho;

    // The initial guess comes from the two neighbouring poles, with the others taken at
    // the middle.
    let del = d[ip1] - d[i];
    let midpt = del / two;
    set_origin(d, d[i], midpt, delta);
    let (mut psi, mut phi) = (zero, zero);
    for (z, delta) in pairs(&z[..i], delta) {
        psi += z * z / delta;
    }
    for (z, delta) in pairs(&z[i + 2..], &delta[i + 2..]).rev() {
        phi += z * z / delta;
    }
    let c = rhoinv + psi + phi;
    let w = c + z[i] * z[i] / delta[i] + z[ip1] * z[ip1] / delta[ip1];
    // Whether the pole on the left is nearer, and so the origin.
    let left = w > zero;
    let mut tau;
    let mut bracket;
    if left {
        let a = c * del + z[i] * z[i] + z[ip1] * z[ip1];
        let b = z[i] * z[i] * del;
        let root = (a * a - b * four * c).abs().sqrt();
        tau = if a > zero { b * two / (a + root) } else { (a - root) / (c * two) };
        bracket = Bracket { low: zero, high: midpt };
    } else {
        let a = c * del - z[i] * z[i] - z[ip1] * z[ip1];
        let b = z[ip1] * z[ip1] * del;
        let root = (a * a + b * four * c).abs().sqrt();
        tau = if a < zero { b * two / (a - root) } else { -(a + root) / (c * two) };
        bracket = Bracket { low: -midpt, high: zero };
    }
    let ii = if left { i } else { ip1 };
    let origin = d[ii];
    set_origin(d, origin, tau, delta);

    // The function without its pole `ii` is `rhoinv + psi + phi`.
    let evaluate = |delta: &[R]| {
        let psi = add_terms(pairs(&z[..ii], delta), zero);
        let phi = add_terms(pairs(&z[ii + 1..], &delta[ii + 1..]).rev(), psi.error.abs());
        (psi, phi)
    };
    // The whole function, its derivative and the bound for its error.
    let complete = |delta: &[R], psi: &Terms<R>, phi: &Terms<R>, tau: R| {
        let t = z[ii] / delta[ii];
        let dw = psi.slope + phi.slope + t * t;
        let t = z[ii] * t;
        let w = rhoinv + phi.value + psi.value + t;
        let errors = (phi.value - psi.value) * real(8.0)
            + phi.error
            + rhoinv * two
            + t.abs() * real(3.0)
            + tau.abs() * dw;
        (w, dw, errors)
    };
    let (mut psi, mut phi) = evaluate(delta);
    let without = rhoinv + phi.value + psi.value;
    let three_poles =
        (if left { without < zero } else { without > zero }) && ii != 0 && ii != n - 1;
    let (mut w, mut dw, mut errors) = complete(delta, &psi, &phi, tau);
    // Whether to interpolate with the derivatives of both sums instead of the exact term
    // of the nearest pole; tried in turn when the convergence is slow.
    let mut switched = false;
    for iteration in 2..=MAX_ITERATIONS {
        if w.abs() <= eps * errors {
            return (origin + tau, 0);
        }
        bracket.shrink(tau, w);
        let mut eta;
        if !three_poles {
            let (p, q) = (delta[i], delta[ip1]);
            let c = if switched {
                let t = z[ii] / delta[ii];
                if left {
                    psi.slope += t * t;
                } else {
                    phi.slope += t * t;
                }
                w - p * psi.slope - q * phi.slope
            } else if left {
                w - q * dw - (d[i] - d[ip1]) * sqr(z[i] / p)
            } else {
                w - p * dw - (d[ip1] - d[i]) * sqr(z[ip1] / q)
            };
            let mut a = (p + q) * w - p * q * dw;
            let b = p * q * w;
            if c == zero {
                if a == zero {
                    a = if switched {
                        p * p * psi.slope + q * q * phi.slope
                    } else if left {
                        z[i] * z[i] + q * q * (psi.slope + phi.slope)
                    } else {
                        z[ip1] * z[ip1] + p * p * (psi.slope + phi.slope)
                    };
                }
                eta = b / a;
            } else {
                eta = smaller_root(a, b, c);
            }
        } else {
            // Interpolate with the three nearest poles.
            let (before, after) = (ii - 1, ii + 1);
            let (p, q) = (delta[before], delta[after]);
            let sum = rhoinv + psi.value + phi.value;
            let (c, first, third);
            if switched {
                c = sum - p * psi.slope - q * phi.slope;
                first = p * p * psi.slope;
                third = q * q * phi.slope;
            } else if left {
                let t = sqr(z[before] / p);
                c = sum - q * (psi.slope + phi.slope) - (d[before] - d[after]) * t;
                first = z[before] * z[before];
                third = q * q * (psi.slope - t + phi.slope);
            } else {
                let t = sqr(z[after] / q);
                c = sum - p * (psi.slope + phi.slope) - (d[after] - d[before]) * t;
                first = p * p * (psi.slope + (phi.slope - t));
                third = z[after] * z[after];
            }
            let zz = [first, z[ii] * z[ii], third];
            let poles = [p, delta[ii], q];
            let info;
            (eta, info) = laed6(iteration == 2, left, c, poles, zz, w);
            if info != 0 {
                return (origin + tau, info);
            }
        }
        // `eta` and `w` must have opposite signs. If rounding errors have spoiled that,
        // take a Newton step.
        if w * eta >= zero {
            eta = -w / dw;
        }
        eta = bracket.limit(tau, eta, w);
        delta.iter_mut().for_each(|v| *v -= eta);
        tau += eta;
        let previous = w;
        (psi, phi) = evaluate(delta);
        (w, dw, errors) = complete(delta, &psi, &phi, tau);
        if iteration == 2 {
            let signed = if left { -w } else { w };
            switched = signed > previous.abs() / real(10.0);
        } else if w * previous > zero && w.abs() > previous.abs() / real(10.0) {
            switched = !switched;
        }
    }
    (origin + tau, 1)
}

/// The root of `c * x^2 - a * x + b` that the interpolations need, without
/// cancellation. `c` is not zero.
fn smaller_root<R: RealScalar>(a: R, b: R, c: R) -> R {
    let (two, four) = (real::<R>(2.0), real::<R>(4.0));
    let root = (a * a - b * four * c).abs().sqrt();
    if a <= R::ZERO { (a - root) / (c * two) } else { b * two / (a + root) }
}

/// The `i`th eigenvalue (0 or 1) of the 2 by 2 matrix `diag(d) + rho * z * z^T`, with
/// `d[0] < d[1]`, `rho > 0` and a `z` of norm 1, and its eigenvector.
pub fn laed5<R: RealScalar>(i: usize, d: [R; 2], z: [R; 2], rho: R) -> (R, [R; 2]) {
    let (zero, two, four) = (R::ZERO, real::<R>(2.0), real::<R>(4.0));
    let del = d[1] - d[0];
    let (lambda, x, y);
    let upper = |tau: R| (d[1] + tau, -z[0] / (del + tau), -z[1] / tau);
    if i == 0 {
        let w = rho * two * (z[1] * z[1] - z[0] * z[0]) / del + R::ONE;
        if w > zero {
            let b = del + rho * (z[0] * z[0] + z[1] * z[1]);
            let c = rho * z[0] * z[0] * del;
            let tau = c * two / (b + (b * b - c * four).abs().sqrt());
            (lambda, x, y) = (d[0] + tau, -z[0] / tau, z[1] / (del - tau));
        } else {
            let b = -del + rho * (z[0] * z[0] + z[1] * z[1]);
            let c = rho * z[1] * z[1] * del;
            let root = (b * b + c * four).sqrt();
            let tau = if b > zero { c * -two / (b + root) } else { (b - root) / two };
            (lambda, x, y) = upper(tau);
        }
    } else {
        let b = -del + rho * (z[0] * z[0] + z[1] * z[1]);
        let c = rho * z[1] * z[1] * del;
        let root = (b * b + c * four).sqrt();
        let tau = if b > zero { (b + root) / two } else { c * two / (-b + root) };
        (lambda, x, y) = upper(tau);
    }
    let length = (x * x + y * y).sqrt();
    (lambda, [x / length, y / length])
}

/// The root next to zero of
///
/// ```text
/// f(x) = rho + z[0] / (d[0] - x) + z[1] / (d[1] - x) + z[2] / (d[2] - x)
/// ```
///
/// between `d[1]` and `d[2]` (`right`), or between `d[0]` and `d[1]`. `f(0)` is `finit`.
/// `refine` asks for a better first guess than 0, which pays off in the first call for a
/// root (`kniter = 2` in LAPACK).
///
/// Returns the root and `info`, which is 1 if the iteration has not converged.
pub fn laed6<R: RealScalar>(
    refine: bool,
    right: bool,
    rho: R,
    d: [R; 3],
    z: [R; 3],
    finit: R,
) -> (R, usize) {
    let (zero, one, two) = (R::ZERO, R::ONE, real::<R>(2.0));
    let eps = eps::<R>();
    // The two poles around the root.
    let (p, q) = if right { (1, 2) } else { (0, 1) };
    let (mut low, mut high) = (d[p], d[q]);
    if finit < zero {
        low = zero;
    } else {
        high = zero;
    }
    let mut tau = zero;
    let normalised = |a: R, b: R, c: R| {
        let t = RealScalar::max(RealScalar::max(a.abs(), b.abs()), c.abs());
        (a / t, b / t, c / t)
    };
    let interpolate = |a: R, b: R, c: R| {
        let (a, b, c) = normalised(a, b, c);
        if c == zero { b / a } else { smaller_root(a, b, c) }
    };
    if refine {
        let half = (if right { d[2] - d[1] } else { d[0] - d[1] }) / two;
        let far = if right { 0 } else { 2 };
        let c = rho + z[far] / (d[far] - d[1] - half);
        let a = c * (d[p] + d[q]) + z[p] + z[q];
        let b = c * d[p] * d[q] + z[p] * d[q] + z[q] * d[p];
        tau = interpolate(a, b, c);
        if tau < low || tau > high {
            tau = (low + high) / two;
        }
        if d.contains(&tau) {
            tau = zero;
        } else {
            let term = |i: usize| tau * z[i] / (d[i] * (d[i] - tau));
            let f = finit + term(0) + term(1) + term(2);
            if f <= zero {
                low = tau;
            } else {
                high = tau;
            }
            if finit.abs() <= f.abs() {
                tau = zero;
            }
        }
    }

    // Scale if 1 / (d - tau)^3 could overflow, by a power of two near the cube root of
    // the smallest number, or its square.
    let small1 = two.powi((R::MIN_EXP - 1) / 3);
    let small2 = small1 * small1;
    let distance = RealScalar::min((d[p] - tau).abs(), (d[q] - tau).abs());
    let (mut d, mut z) = (d, z);
    let mut unscale = None;
    if distance <= small1 {
        let small = if distance <= small2 { small2 } else { small1 };
        let factor = one / small;
        d = d.map(|v| v * factor);
        z = z.map(|v| v * factor);
        tau *= factor;
        low *= factor;
        high *= factor;
        unscale = Some(small);
    }
    let result = |tau: R, info: usize| (unscale.map_or(tau, |small| tau * small), info);

    // (f - finit) / tau, the first two derivatives of f (without the factor 2) and the sum
    // of the moduli of the terms.
    let evaluate = |tau: R| {
        let (mut fc, mut df, mut ddf, mut sum) = (zero, zero, zero, zero);
        for i in 0..3 {
            let t = one / (d[i] - tau);
            let t1 = z[i] * t;
            let t2 = t1 * t;
            let t3 = t2 * t;
            let t4 = t1 / d[i];
            fc += t4;
            sum += t4.abs();
            df += t2;
            ddf += t3;
        }
        (finit + tau * fc, df, ddf, sum)
    };
    let (mut f, mut df, mut ddf, _) = evaluate(tau);
    if f.abs() <= zero {
        return result(tau, 0);
    }
    let shrink = |tau: R, f: R, low: &mut R, high: &mut R| {
        if f <= zero {
            *low = tau;
        } else {
            *high = tau;
        }
    };
    shrink(tau, f, &mut low, &mut high);
    // The cubically convergent scheme of Gragg, Thornton and Warner. The iterates are
    // monotonous: they increase if `finit` is negative, and decrease if it is positive.
    for _ in 2..=MAX_ITERATIONS_THREE_POLES {
        let (t1, t2) = (d[p] - tau, d[q] - tau);
        let a = (t1 + t2) * f - t1 * t2 * df;
        let b = t1 * t2 * f;
        let c = f - (t1 + t2) * df + t1 * t2 * ddf;
        let mut eta = interpolate(a, b, c);
        if f * eta >= zero {
            eta = -f / df;
        }
        tau += eta;
        if tau < low || tau > high {
            tau = (low + high) / two;
        }
        let sum;
        (f, df, ddf, sum) = evaluate(tau);
        let tolerance = real::<R>(4.0) * eps;
        let errors = (finit.abs() + tau.abs() * sum) * real(8.0) + tau.abs() * df;
        // An interval that cannot shrink any more ends the iteration as well.
        if f.abs() <= tolerance * errors || high - low <= tolerance * tau.abs() {
            return result(tau, 0);
        }
        shrink(tau, f, &mut low, &mut high);
    }
    result(tau, 1)
}
