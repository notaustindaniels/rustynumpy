//! Roots of the secular equation of singular values
//! (`f2c_{s,d}_lapack.c`: `?lasd4`, `?lasd5`, `?laed6`).
//!
//! NumPy's C code comes from LAPACK 3.2, whose iteration for roots next to zero did not
//! always converge. The LAPACK in compiled NumPy bounds and stops it in another way;
//! this follows the latter.

use rustynumpy_math::blas::RealScalar;

use crate::lapack::util::{base, eps, real, safmin};

/// The root of `c * x^2 - a * x + b` that is computed without cancellation, which is
/// what interpolation with rational functions needs.
fn quadratic<R: RealScalar>(a: R, b: R, c: R) -> R {
    let root = (a * a - b * real(4.0) * c).abs().sqrt();
    let two = real::<R>(2.0);
    if a <= R::ZERO { (a - root) / (c * two) } else { b * two / (a + root) }
}

/// The sums of the secular function over the poles below and above the root, their
/// derivatives and a bound of the rounding error.
struct Sums<R> {
    psi: R,
    dpsi: R,
    phi: R,
    dphi: R,
    error: R,
}

/// Sum over the poles before `lower` and from `upper` on.
fn sums<R: RealScalar>(z: &[R], delta: &[R], work: &[R], lower: usize, upper: usize) -> Sums<R> {
    let zero = R::ZERO;
    let (mut psi, mut dpsi, mut error) = (zero, zero, zero);
    for ((&z, &delta), &work) in z.iter().zip(delta).zip(work).take(lower) {
        let t = z / (work * delta);
        psi += z * t;
        dpsi += t * t;
        error += psi;
    }
    error = error.abs();
    let (mut phi, mut dphi) = (zero, zero);
    for ((&z, &delta), &work) in z.iter().zip(delta).zip(work).skip(upper).rev() {
        let t = z / (work * delta);
        phi += z * t;
        dphi += t * t;
        error += phi;
    }
    Sums { psi, dpsi, phi, dphi, error }
}

/// The square root `sigma` of the eigenvalue `i` of `diag(d)^2 + rho * z * z^T`, in
/// increasing order from 0.
///
/// `0 <= d[0] < d[1] < ..`, `rho > 0` and `z` has norm 1. `delta` becomes
/// `d[j] - sigma` and `work` becomes `d[j] + sigma`, both more accurate than by the
/// definition; for a single `d` both are 1. `None` if the iteration does not converge.
pub fn lasd4<R: RealScalar>(
    i: usize,
    d: &[R],
    z: &[R],
    delta: &mut [R],
    rho: R,
    work: &mut [R],
) -> Option<R> {
    let n = d.len();
    assert!(
        i < n && z.len() == n && delta.len() == n && work.len() == n,
        "lasd4: lengths do not fit"
    );
    match n {
        1 => {
            (delta[0], work[0]) = (R::ONE, R::ONE);
            Some((d[0] * d[0] + rho * z[0] * z[0]).sqrt())
        }
        2 => Some(lasd5(i, d, z, delta, rho, work)),
        _ if i == n - 1 => last_root(d, z, delta, rho, work),
        _ => inner_root(i, d, z, delta, rho, work),
    }
}

/// Iterations before the search for a root is given up.
const LIMIT: usize = 400;

/// Set `delta` and `work` for `sigma = origin + tau`.
fn shift_poles<R: RealScalar>(d: &[R], origin: R, tau: R, delta: &mut [R], work: &mut [R]) {
    for ((&d, delta), work) in d.iter().zip(delta).zip(work) {
        *work = d + origin + tau;
        *delta = (d - origin) - tau;
    }
}

/// Move `sigma` by `eta`.
fn move_poles<R: RealScalar>(eta: R, delta: &mut [R], work: &mut [R]) {
    for (delta, work) in delta.iter_mut().zip(work) {
        *work += eta;
        *delta -= eta;
    }
}

/// [`lasd4`] for the largest root, which has no pole above it.
fn last_root<R: RealScalar>(
    d: &[R],
    z: &[R],
    delta: &mut [R],
    rho: R,
    work: &mut [R],
) -> Option<R> {
    let (zero, two, four) = (R::ZERO, real::<R>(2.0), real::<R>(4.0));
    let eight = real::<R>(8.0);
    let eps = eps::<R>();
    let rhoinv = R::ONE / rho;
    let l = d.len() - 1;
    let (dn, zn, zm) = (d[l], z[l], z[l - 1]);

    // The value of the function at rho / 2 decides about the initial guess.
    let mut temp = rho / two;
    let mut temp1 = temp / (dn + (dn * dn + temp).sqrt());
    shift_poles(d, dn, temp1, delta, work);
    let mut psi = zero;
    for j in 0..l - 1 {
        psi += z[j] * z[j] / (delta[j] * work[j]);
    }
    let c = rhoinv + psi;
    let w = c + zm * zm / (delta[l - 1] * work[l - 1]) + zn * zn / (delta[l] * work[l]);
    let guess = || {
        let delsq = (dn - d[l - 1]) * (dn + d[l - 1]);
        let a = -c * delsq + zm * zm + zn * zn;
        let b = zn * zn * delsq;
        let root = (a * a + b * four * c).sqrt();
        let square = if a < zero { b * two / (root - a) } else { (a + root) / (c * two) };
        square / (dn + (dn * dn + square).sqrt())
    };
    let mut tau;
    if w <= zero {
        temp1 = (dn * dn + rho).sqrt();
        temp =
            zm * zm / ((d[l - 1] + temp1) * (dn - d[l - 1] + rho / (dn + temp1))) + zn * zn / rho;
        tau = if c <= temp { rho } else { guess() };
    } else {
        tau = guess();
    }
    let mut sigma = dn + tau;
    shift_poles(d, dn, tau, delta, work);

    for step in 1.. {
        let Sums { psi, dpsi, error, .. } = sums(z, delta, work, l, l + 1);
        let t = zn / (work[l] * delta[l]);
        let (phi, dphi) = (zn * t, t * t);
        let error = (-phi - psi) * eight + error - phi + rhoinv;
        let w = rhoinv + phi + psi;
        if w.abs() <= eps * error {
            break;
        }
        if step > LIMIT {
            return None;
        }
        let dtnsq1 = work[l - 1] * delta[l - 1];
        let dtnsq = work[l] * delta[l];
        let mut c = w - dtnsq1 * dpsi - dtnsq * dphi;
        let a = (dtnsq + dtnsq1) * w - dtnsq * dtnsq1 * (dpsi + dphi);
        let b = dtnsq * dtnsq1 * w;
        if step == 1 && c < zero {
            c = c.abs();
        }
        let mut eta;
        if step == 1 && c == zero {
            eta = rho - sigma * sigma;
        } else {
            let root = (a * a - b * four * c).abs().sqrt();
            eta = if a >= zero { (a + root) / (c * two) } else { b * two / (a - root) };
        }
        // The step must go towards the root, or else it becomes one of Newton's method.
        if w * eta > zero {
            eta = -w / (dpsi + dphi);
        }
        let temp = eta - dtnsq;
        if step == 1 {
            if temp > rho {
                eta = rho + dtnsq;
            }
        } else if temp <= zero {
            eta /= two;
        }
        eta /= sigma + (eta + sigma * sigma).sqrt();
        tau += eta;
        sigma += eta;
        move_poles(eta, delta, work);
    }
    Some(sigma)
}

/// [`lasd4`] for a root between the poles `i` and `i + 1`.
fn inner_root<R: RealScalar>(
    i: usize,
    d: &[R],
    z: &[R],
    delta: &mut [R],
    rho: R,
    work: &mut [R],
) -> Option<R> {
    let (zero, two, three) = (R::ZERO, real::<R>(2.0), real::<R>(3.0));
    let (eight, ten) = (real::<R>(8.0), real::<R>(10.0));
    let eps = eps::<R>();
    let (max, min) = (<R as RealScalar>::max, <R as RealScalar>::min);
    let rhoinv = R::ONE / rho;
    let (n, ip1) = (d.len(), i + 1);
    let (di, dp) = (d[i], d[ip1]);
    let (zi, zp) = (z[i] * z[i], z[ip1] * z[ip1]);
    let delsq = (dp - di) * (dp + di);
    let delsq2 = delsq / two;
    let sq2 = ((di * di + dp * dp) / two).sqrt();

    // The value of the function half way decides which pole is closer.
    shift_poles(d, di, delsq2 / (di + sq2), delta, work);
    let (mut psi, mut phi) = (zero, zero);
    for j in 0..i {
        psi += z[j] * z[j] / (work[j] * delta[j]);
    }
    for j in (i + 2..n).rev() {
        phi += z[j] * z[j] / (work[j] * delta[j]);
    }
    let c = rhoinv + psi + phi;
    let w = c + zi / (work[i] * delta[i]) + zp / (work[ip1] * delta[ip1]);
    let lower = w > zero;
    // The pole that `tau` is relative to, and bounds of `tau`.
    let ii = if lower { i } else { ip1 };
    let (mut lb, mut ub);
    let mut tau;
    let mut geometric = false;
    if lower {
        (lb, ub) = (zero, delsq2 / (di + sq2));
        let square = {
            let a = c * delsq + zi + zp;
            let b = zi * delsq;
            quadratic(a, b, c)
        };
        tau = square / (di + (di * di + square).sqrt());
        let small = eps.sqrt();
        if di <= small * dp && z[i].abs() <= small && di > zero {
            tau = min(ten * di, ub);
            geometric = true;
        }
    } else {
        (lb, ub) = (-delsq2 / (dp + sq2), zero);
        let a = c * delsq - zi - zp;
        let b = zp * delsq;
        let root = (a * a + b * real(4.0) * c).abs().sqrt();
        let square = if a < zero { b * two / (a - root) } else { -(a + root) / (c * two) };
        tau = square / (dp + (dp * dp + square).abs().sqrt());
    }
    let mut sigma = d[ii] + tau;
    shift_poles(d, d[ii], tau, delta, work);

    // Interpolate with three poles instead of two? With another choice of weights?
    let mut three_poles = false;
    let mut switch = false;
    let mut last = zero;
    for step in 1.. {
        let Sums { psi, mut dpsi, phi, mut dphi, error } = sums(z, delta, work, ii, ii + 1);
        let t = z[ii] / (work[ii] * delta[ii]);
        let dw = dpsi + dphi + t * t;
        let t = z[ii] * t;
        let rest = rhoinv + phi + psi;
        let w = rest + t;
        let error = (phi - psi) * eight + error + two * rhoinv + three * t.abs();
        if step == 1 {
            three_poles = (if lower { rest < zero } else { rest > zero }) && ii > 0 && ii < n - 1;
        } else if step == 2 {
            switch = (if lower { -w } else { w }) > last.abs() / ten;
        } else if w * last > zero && w.abs() > last.abs() / ten {
            switch = !switch;
        }
        if w.abs() <= eps * error {
            break;
        }
        if step > LIMIT {
            return None;
        }
        if w <= zero {
            lb = max(lb, tau);
        } else {
            ub = min(ub, tau);
        }

        let mut found = None;
        if three_poles {
            // The same sum in another order, as in LAPACK.
            let rest = rhoinv + psi + phi;
            let (dtiim, dtiip) = (work[ii - 1] * delta[ii - 1], work[ii + 1] * delta[ii + 1]);
            let (dm, dn) = (d[ii - 1], d[ii + 1]);
            let zz;
            let c;
            if switch {
                c = rest - dtiim * dpsi - dtiip * dphi;
                zz = [dtiim * dtiim * dpsi, z[ii] * z[ii], dtiip * dtiip * dphi];
            } else if lower {
                let t = z[ii - 1] / dtiim;
                let t = t * t;
                c = rest - dtiip * (dpsi + dphi) - (dm - dn) * (dm + dn) * t;
                let sum = if dpsi < t { dphi } else { (dpsi - t) + dphi };
                zz = [z[ii - 1] * z[ii - 1], z[ii] * z[ii], dtiip * dtiip * sum];
            } else {
                let t = z[ii + 1] / dtiip;
                let t = t * t;
                c = rest - dtiim * (dpsi + dphi) - (dn - dm) * (dm + dn) * t;
                let sum = if dphi < t { dpsi } else { dpsi + (dphi - t) };
                zz = [dtiim * dtiim * sum, z[ii] * z[ii], z[ii + 1] * z[ii + 1]];
            }
            let dd = [dtiim, delta[ii] * work[ii], dtiip];
            found = laed6(step == 1, lower, c, dd, zz, w);
            // Without convergence go back to two poles.
            three_poles = found.is_some();
        }
        let mut eta = found.unwrap_or_else(|| {
            let dtipsq = work[ip1] * delta[ip1];
            let dtisq = work[i] * delta[i];
            let c = if switch {
                let t = z[ii] / (work[ii] * delta[ii]);
                if lower {
                    dpsi += t * t;
                } else {
                    dphi += t * t;
                }
                w - dtisq * dpsi - dtipsq * dphi
            } else if lower {
                let t = z[i] / dtisq;
                w - dtipsq * dw + delsq * (t * t)
            } else {
                let t = z[ip1] / dtipsq;
                w - dtisq * dw - delsq * (t * t)
            };
            let mut a = (dtipsq + dtisq) * w - dtipsq * dtisq * dw;
            let b = dtipsq * dtisq * w;
            if c != zero {
                return quadratic(a, b, c);
            }
            if a == zero {
                a = if switch {
                    dtisq * dtisq * dpsi + dtipsq * dtipsq * dphi
                } else if lower {
                    zi + dtipsq * dtipsq * (dpsi + dphi)
                } else {
                    zp + dtisq * dtisq * (dpsi + dphi)
                };
            }
            b / a
        });

        // The step must go towards the root and stay within the bounds.
        if w * eta >= zero {
            eta = -w / dw;
        }
        eta /= sigma + (sigma * sigma + eta).sqrt();
        let next = tau + eta;
        if next > ub || next < lb {
            let bound = if w < zero { ub } else { lb };
            eta = (bound - tau) / two;
            if geometric {
                if w < zero {
                    if tau > zero {
                        eta = (ub * tau).sqrt() - tau;
                    }
                } else if lb > zero {
                    eta = (lb * tau).sqrt() - tau;
                }
            }
        }
        last = w;
        tau += eta;
        sigma += eta;
        move_poles(eta, delta, work);
    }
    Some(sigma)
}

/// [`lasd4`] for two poles, in closed form.
pub fn lasd5<R: RealScalar>(
    i: usize,
    d: &[R],
    z: &[R],
    delta: &mut [R],
    rho: R,
    work: &mut [R],
) -> R {
    let (one, two, three, four) = (R::ONE, real::<R>(2.0), real::<R>(3.0), real::<R>(4.0));
    let (d1, d2, z1, z2) = (d[0], d[1], z[0], z[1]);
    let del = d2 - d1;
    let delsq = del * (d2 + d1);
    let above = -delsq + rho * (z1 * z1 + z2 * z2);
    let c2 = rho * z2 * z2 * delsq;
    let mut tau;
    if i == 0 {
        let w =
            one + four * rho * (z2 * z2 / (d1 + three * d2) - z1 * z1 / (three * d1 + d2)) / del;
        if w > R::ZERO {
            // The first pole is closer.
            let b = delsq + rho * (z1 * z1 + z2 * z2);
            let c = rho * z1 * z1 * delsq;
            tau = two * c / (b + (b * b - four * c).abs().sqrt());
            tau /= d1 + (d1 * d1 + tau).sqrt();
            (delta[0], delta[1]) = (-tau, del - tau);
            (work[0], work[1]) = (two * d1 + tau, (d1 + tau) + d2);
            return d1 + tau;
        }
        let root = (above * above + four * c2).sqrt();
        tau = if above > R::ZERO { -two * c2 / (above + root) } else { (above - root) / two };
        tau /= d2 + (d2 * d2 + tau).abs().sqrt();
    } else {
        let root = (above * above + four * c2).sqrt();
        tau = if above > R::ZERO { (above + root) / two } else { two * c2 / (-above + root) };
        tau /= d2 + (d2 * d2 + tau).sqrt();
    }
    (delta[0], delta[1]) = (-(del + tau), -tau);
    (work[0], work[1]) = (d1 + tau + d2, two * d2 + tau);
    d2 + tau
}

/// The root of `rho + z[0] / (d[0] - x) + z[1] / (d[1] - x) + z[2] / (d[2] - x)` that is
/// closest to zero: between the last two poles if `upper`, else between the first two.
///
/// `f0` is the value at zero. `guess` starts with an interpolation instead of zero.
/// `None` if there is no convergence.
pub fn laed6<R: RealScalar>(
    guess: bool,
    upper: bool,
    rho: R,
    mut d: [R; 3],
    mut z: [R; 3],
    f0: R,
) -> Option<R> {
    let (zero, one, two, four, eight) =
        (R::ZERO, R::ONE, real::<R>(2.0), real::<R>(4.0), real::<R>(8.0));
    let (max, min) = (<R as RealScalar>::max, <R as RealScalar>::min);
    let p = usize::from(upper);
    let (mut lb, mut ub) = (d[p], d[p + 1]);
    if f0 < zero {
        lb = zero;
    } else {
        ub = zero;
    }
    let solve = |a: R, b: R, c: R| {
        let scale = max(max(a.abs(), b.abs()), c.abs());
        let (a, b, c) = (a / scale, b / scale, c / scale);
        if c == zero { b / a } else { quadratic(a, b, c) }
    };
    let mut tau = zero;
    if guess {
        // `o` is the pole on the other side, `q` and `r` are those around the root.
        let (o, q, r) = if upper { (0, 1, 2) } else { (2, 0, 1) };
        let t = (d[2 * p] - d[1]) / two;
        let c = rho + z[o] / ((d[o] - d[1]) - t);
        let a = c * (d[q] + d[r]) + z[q] + z[r];
        let b = c * d[q] * d[r] + z[q] * d[r] + z[r] * d[q];
        tau = solve(a, b, c);
        if tau < lb || tau > ub {
            tau = (lb + ub) / two;
        }
        if d.contains(&tau) {
            tau = zero;
        } else {
            let term = |i: usize| tau * z[i] / (d[i] * (d[i] - tau));
            let f = f0 + term(0) + term(1) + term(2);
            if f <= zero {
                lb = tau;
            } else {
                ub = tau;
            }
            if f0.abs() <= f.abs() {
                tau = zero;
            }
        }
    }

    // Scale up if a pole is so close that third powers of its distance could overflow.
    let digits = (safmin::<R>().ln() / base::<R>().ln() / real(3.0)).to_f64() as i32;
    let small1 = base::<R>().powi(digits);
    let small2 = small1 * small1;
    let closest = min((d[p] - tau).abs(), (d[p + 1] - tau).abs());
    let mut unscale = None;
    if closest <= small1 {
        let up = one / small1;
        let (up, down) = if closest <= small2 { (up * up, small2) } else { (up, small1) };
        d.iter_mut().chain(&mut z).for_each(|x| *x *= up);
        tau *= up;
        lb *= up;
        ub *= up;
        unscale = Some(down);
    }

    let eps = eps::<R>();
    // Iterations: 40 in total, the first of which is the initial value.
    for step in 1..=40 {
        let (mut fc, mut df, mut ddf, mut error) = (zero, zero, zero, zero);
        for i in 0..3 {
            let t = one / (d[i] - tau);
            let t1 = z[i] * t;
            let t2 = t1 * t;
            let t3 = t2 * t;
            let t4 = t1 / d[i];
            fc += t4;
            error += t4.abs();
            df += t2;
            ddf += t3;
        }
        let f = f0 + tau * fc;
        let done = if step == 1 {
            f.abs() <= zero
        } else {
            error = eight * (f0.abs() + tau.abs() * error) + tau.abs() * df;
            f.abs() <= four * eps * error || ub - lb <= four * eps * tau.abs()
        };
        if done {
            return Some(unscale.map_or(tau, |down| tau * down));
        }
        if f <= zero {
            lb = tau;
        } else {
            ub = tau;
        }
        if step == 40 {
            break;
        }
        let (t1, t2) = (d[p] - tau, d[p + 1] - tau);
        let a = (t1 + t2) * f - t1 * t2 * df;
        let b = t1 * t2 * f;
        let c = f - (t1 + t2) * df + t1 * t2 * ddf;
        let mut eta = solve(a, b, c);
        if f * eta >= zero {
            eta = -f / df;
        }
        tau += eta;
        if tau < lb || tau > ub {
            tau = (lb + ub) / two;
        }
    }
    None
}
