//! Singular values of real bidiagonal matrices by the dqds algorithm: `xLASQ1` to
//! `xLASQ6`.
//!
//! dqds works on the squares `q` of the diagonal and `e` of the off-diagonal
//! elements, without square roots and to high relative accuracy. It ping-pongs
//! between two copies of them, which are interleaved: element `k` (counted from 1,
//! as in LAPACK) consists of `z[4k-3], z[4k-1]` holding `q, e` of one copy and
//! `z[4k-2], z[4k]` holding those of the other one.
//!
//! LAPACK has two versions of the inner loop. The faster one lets infinities and
//! NaN run through; double precision uses that, single precision the other one.

use super::rotations::{las2, lascl_slice};
use super::steqr::sort;
use crate::scalar::{Real, fmax, fmin, lit};
use rnp_math::Float;

/// Computes the singular values, in descending order, of the bidiagonal matrix with
/// diagonal `d` and off-diagonal `e` (`xLASQ1`).
///
/// Returns `false` if the algorithm did not converge. Then `d` and `e` still
/// describe a matrix with the same singular values. (LAPACK tries to salvage the
/// partial result in this case, but the code for that can loop forever.)
pub(crate) fn lasq1<R: Real>(d: &mut [R], e: &mut [R]) -> bool {
    let n = d.len();
    let abs = |x: R| Float::abs(x);
    match n {
        0 => return true,
        1 => {
            d[0] = abs(d[0]);
            return true;
        }
        2 => {
            let (sigmn, sigmx) = las2(d[0], e[0], d[1]);
            (d[0], d[1]) = (sigmx, sigmn);
            return true;
        }
        _ => {}
    }
    let mut sigmx = R::ZERO;
    for &x in &e[..n - 1] {
        sigmx = fmax(sigmx, abs(x));
    }
    for x in d.iter_mut() {
        *x = abs(*x);
    }
    if sigmx == R::ZERO {
        sort(true, d);
        return true;
    }
    for &x in d.iter() {
        sigmx = fmax(sigmx, x);
    }
    // Scale so that squaring does neither overflow nor underflow, and leave room
    // for the second copy. Index 0 is not used.
    let scale = (R::PREC / R::SAFE_MIN).sqrt();
    let mut z = vec![R::ZERO; 4 * n + 1];
    for i in 0..n {
        z[2 * i + 1] = d[i];
        if i + 1 < n {
            z[2 * i + 2] = e[i];
        }
    }
    lascl_slice(sigmx, scale, &mut z[1..2 * n]);
    for x in &mut z[1..2 * n] {
        *x = *x * *x;
    }
    if !lasq2(n, &mut z) {
        return false;
    }
    for (x, &q) in d.iter_mut().zip(&z[1..=n]) {
        *x = q.sqrt();
    }
    lascl_slice(scale, sigmx, d);
    true
}

/// State shared by the steps, with LAPACK's names.
struct Dqds<R> {
    i0: usize,
    n0: usize,
    /// Which of the two copies is current; 2 if the array has been flipped.
    pp: usize,
    dmin: R,
    sigma: R,
    desig: R,
    qmax: R,
    ttype: i32,
    dmin1: R,
    dmin2: R,
    dn: R,
    dn1: R,
    dn2: R,
    g: R,
    tau: R,
}

/// Reverses the order of the elements `i0..=n0`, the first copy only unless `both`.
fn flip<R: Real>(z: &mut [R], i0: usize, n0: usize, both: bool) {
    let ipn4 = 4 * (i0 + n0);
    for i4 in (4 * i0..=2 * (i0 + n0 - 1)).step_by(4) {
        z.swap(i4 - 3, ipn4 - i4 - 3);
        z.swap(i4 - 1, ipn4 - i4 - 5);
        if both {
            z.swap(i4 - 2, ipn4 - i4 - 2);
            z.swap(i4, ipn4 - i4 - 4);
        }
    }
}

/// Computes the eigenvalues of the symmetric positive definite tridiagonal matrix
/// associated with the qd array in `z[1..2 * n]` (`xLASQ2` for `n >= 3`) and stores
/// them, in descending order, in `z[1..=n]`. Returns `false` if that fails.
///
/// The array comes from squares, so that LAPACK's check for negative elements is
/// not needed.
fn lasq2<R: Real>(n: usize, z: &mut [R]) -> bool {
    let (zero, half, two, four) = (R::ZERO, R::HALF, R::TWO, lit::<R>(4.0));
    let cbias = lit::<R>(1.5);
    let tol = R::PREC * lit(100.0);
    let tol2 = tol * tol;
    let safmin = R::SAFE_MIN;

    z[2 * n] = zero;
    let (mut d, mut e) = (zero, zero);
    for k in (1..2 * (n - 1)).step_by(2) {
        d += z[k];
        e += z[k + 1];
    }
    d += z[2 * n - 1];
    if e == zero {
        // Diagonal.
        for k in 2..=n {
            z[k] = z[2 * k - 1];
        }
        sort(true, &mut z[1..=n]);
        return true;
    }
    if d + e == zero {
        z[2..=n].fill(zero);
        return true;
    }
    // Rearrange the data for locality.
    for k in (1..=n).rev() {
        z[4 * k] = zero;
        z[4 * k - 1] = z[2 * k];
        z[4 * k - 2] = zero;
        z[4 * k - 3] = z[2 * k - 1];
    }
    let (mut i0, n0) = (1, n);
    if cbias * z[4 * i0 - 3] < z[4 * n0 - 3] {
        flip(z, i0, n0, false);
    }

    // Two initial passes of dqd with a test for negligible elements (Li's test).
    let mut qmax = zero;
    let mut pp = 0;
    for _ in 0..2 {
        let mut d = z[4 * n0 + pp - 3];
        for i4 in (4 * i0 + pp..=4 * (n0 - 1) + pp).rev().step_by(4) {
            if z[i4 - 1] <= tol2 * d {
                z[i4 - 1] = -zero;
                d = z[i4 - 3];
            } else {
                d = z[i4 - 3] * (d / (d + z[i4 - 1]));
            }
        }
        d = z[4 * i0 + pp - 3];
        for i4 in (4 * i0 + pp..=4 * (n0 - 1) + pp).step_by(4) {
            // The other copy.
            let (q, e) = (i4 - 2 * pp - 2, i4 - 2 * pp);
            z[q] = d + z[i4 - 1];
            if z[i4 - 1] <= tol2 * d {
                z[i4 - 1] = -zero;
                z[q] = d;
                z[e] = zero;
                d = z[i4 + 1];
            } else if safmin * z[i4 + 1] < z[q] && safmin * z[q] < z[i4 + 1] {
                let temp = z[i4 + 1] / z[q];
                z[e] = z[i4 - 1] * temp;
                d *= temp;
            } else {
                z[e] = z[i4 + 1] * (z[i4 - 1] / z[q]);
                d = z[i4 + 1] * (d / z[q]);
            }
        }
        z[4 * n0 - pp - 2] = d;
        qmax = z[4 * i0 - pp - 2];
        for i4 in (4 * i0 + 2 - pp..=4 * n0 - pp - 2).step_by(4) {
            qmax = fmax(qmax, z[i4]);
        }
        pp = 1 - pp;
    }

    let mut s = Dqds {
        i0,
        n0,
        pp,
        dmin: zero,
        sigma: zero,
        desig: zero,
        qmax,
        ttype: 0,
        dmin1: zero,
        dmin2: zero,
        dn: zero,
        dn1: zero,
        dn2: zero,
        g: zero,
        tau: zero,
    };
    let mut finished = false;
    for _ in 0..=n {
        if s.n0 < 1 {
            finished = true;
            break;
        }
        // While the array is unfinished: element `n0` of the first copy holds the
        // shift accumulated when it was split off, with a negative sign.
        s.desig = zero;
        s.sigma = if s.n0 == n { zero } else { -z[4 * s.n0 - 1] };
        if s.sigma < zero {
            return false;
        }
        // Find the start `i0` of the last unreduced part, its extreme elements and
        // Gershgorin-type bounds.
        let mut emax = zero;
        let mut qmin = z[4 * s.n0 - 3];
        s.qmax = qmin;
        let mut i4 = 4 * s.n0;
        while i4 >= 8 {
            if z[i4 - 5] <= zero {
                break;
            }
            if qmin >= four * emax {
                qmin = fmin(qmin, z[i4 - 3]);
                emax = fmax(emax, z[i4 - 5]);
            }
            s.qmax = fmax(s.qmax, z[i4 - 7] + z[i4 - 5]);
            i4 -= 4;
        }
        i0 = i4 / 4;
        s.i0 = i0;
        s.pp = 0;
        if s.n0 - i0 > 1 {
            let mut dee = z[4 * i0 - 3];
            let (mut deemin, mut kmin) = (dee, i0);
            for i4 in (4 * i0 + 1..=4 * s.n0 - 3).step_by(4) {
                dee = z[i4] * (dee / (dee + z[i4 - 2]));
                if dee <= deemin {
                    deemin = dee;
                    kmin = i4.div_ceil(4);
                }
            }
            if (kmin - i0) * 2 < s.n0 - kmin && deemin <= half * z[4 * s.n0 - 3] {
                s.pp = 2;
                flip(z, i0, s.n0, true);
            }
        }
        // Minus the lower bound for the smallest eigenvalue.
        s.dmin = -fmax(zero, qmin - two * qmin.sqrt() * emax.sqrt());

        let limit = 100 * (s.n0 - i0 + 1);
        let mut done = false;
        for _ in 0..limit {
            if s.i0 > s.n0 {
                done = true;
                break;
            }
            lasq3(z, &mut s);
            s.pp = usize::from(s.pp == 0);
            // When a small element has turned up, look for places to split.
            if s.pp == 0 && s.n0 >= s.i0 + 3 {
                let n0 = s.n0;
                if z[4 * n0] <= tol2 * s.qmax || z[4 * n0 - 1] <= tol2 * s.sigma {
                    let mut splt = s.i0 - 1;
                    s.qmax = z[4 * s.i0 - 3];
                    let mut emin = z[4 * s.i0 - 1];
                    let mut oldemn = z[4 * s.i0];
                    for i4 in (4 * s.i0..=4 * (n0 - 3)).step_by(4) {
                        if z[i4] <= tol2 * z[i4 - 3] || z[i4 - 1] <= tol2 * s.sigma {
                            z[i4 - 1] = -s.sigma;
                            splt = i4 / 4;
                            s.qmax = zero;
                            emin = z[i4 + 3];
                            oldemn = z[i4 + 4];
                        } else {
                            s.qmax = fmax(s.qmax, z[i4 + 1]);
                            emin = fmin(emin, z[i4 - 1]);
                            oldemn = fmin(oldemn, z[i4]);
                        }
                    }
                    z[4 * n0 - 1] = emin;
                    z[4 * n0] = oldemn;
                    s.i0 = splt + 1;
                }
            }
        }
        // LAPACK only looks at `i0 > n0` before a step, so the very last step does
        // not count as success.
        if !done {
            return false;
        }
    }
    if finished {
        for k in 2..=n {
            z[k] = z[4 * k - 3];
        }
        sort(true, &mut z[1..=n]);
    }
    finished
}

/// Checks for deflation, computes a shift and calls dqds, until a step succeeds
/// (`xLASQ3`).
fn lasq3<R: Real>(z: &mut [R], s: &mut Dqds<R>) {
    let (zero, one, half, two) = (R::ZERO, R::ONE, R::HALF, R::TWO);
    let eps = R::PREC;
    let tol = eps * lit(100.0);
    let tol2 = tol * tol;
    let n0in = s.n0;
    let (i0, pp) = (s.i0, s.pp);

    // Split off converged eigenvalues at the end.
    loop {
        if s.n0 < i0 {
            return;
        }
        let nn = 4 * s.n0 + pp;
        let single = s.n0 == i0
            || s.n0 != i0 + 1
                && !(z[nn - 5] > tol2 * (s.sigma + z[nn - 3])
                    && z[nn - 2 * pp - 4] > tol2 * z[nn - 7]);
        if single {
            z[4 * s.n0 - 3] = z[4 * s.n0 + pp - 3] + s.sigma;
            s.n0 -= 1;
            continue;
        }
        let pair = s.n0 == i0 + 1
            || !(z[nn - 9] > tol2 * s.sigma && z[nn - 2 * pp - 8] > tol2 * z[nn - 11]);
        if !pair {
            break;
        }
        if z[nn - 3] > z[nn - 7] {
            z.swap(nn - 3, nn - 7);
        }
        let mut t = half * ((z[nn - 7] - z[nn - 3]) + z[nn - 5]);
        if z[nn - 5] > z[nn - 3] * tol2 && t != zero {
            let mut sv = z[nn - 3] * (z[nn - 5] / t);
            if sv <= t {
                sv = z[nn - 3] * (z[nn - 5] / (t * (one + (one + sv / t).sqrt())));
            } else {
                sv = z[nn - 3] * (z[nn - 5] / (t + t.sqrt() * (t + sv).sqrt()));
            }
            t = z[nn - 7] + (sv + z[nn - 5]);
            z[nn - 3] *= z[nn - 7] / t;
            z[nn - 7] = t;
        }
        z[4 * s.n0 - 7] = z[nn - 7] + s.sigma;
        z[4 * s.n0 - 3] = z[nn - 3] + s.sigma;
        s.n0 -= 2;
    }

    if s.pp == 2 {
        s.pp = 0;
    }
    let (n0, pp) = (s.n0, s.pp);
    // Reverse the array if it grows downwards.
    if (s.dmin <= zero || n0 < n0in) && lit::<R>(1.5) * z[4 * i0 + pp - 3] < z[4 * n0 + pp - 3] {
        flip(z, i0, n0, true);
        if n0 - i0 <= 4 {
            z[4 * n0 + pp - 1] = z[4 * i0 + pp - 1];
            z[4 * n0 - pp] = z[4 * i0 - pp];
        }
        s.dmin2 = fmin(s.dmin2, z[4 * n0 + pp - 1]);
        z[4 * n0 + pp - 1] = fmin(
            fmin(z[4 * n0 + pp - 1], z[4 * i0 + pp - 1]),
            z[4 * i0 + pp + 3],
        );
        z[4 * n0 - pp] = fmin(fmin(z[4 * n0 - pp], z[4 * i0 - pp]), z[4 * i0 - pp + 4]);
        s.qmax = fmax(fmax(s.qmax, z[4 * i0 + pp - 3]), z[4 * i0 + pp + 1]);
        s.dmin = -zero;
    }

    if let Some(tau) = lasq4(z, n0in, s) {
        s.tau = tau;
    }

    // dqds, with a smaller shift whenever the last one was too large.
    let safe = loop {
        lasq5(z, s, eps);
        if s.dmin >= zero && s.dmin1 >= zero {
            break true;
        }
        if s.dmin < zero
            && s.dmin1 > zero
            && z[4 * (n0 - 1) - pp] < tol * (s.sigma + s.dn1)
            && Float::abs(s.dn) < tol * s.sigma
        {
            // Convergence hidden by a negative dn.
            z[4 * (n0 - 1) - pp + 2] = zero;
            s.dmin = zero;
            break true;
        }
        if s.dmin < zero {
            if s.ttype < -22 {
                // Failed twice: play it safe.
                s.tau = zero;
            } else if s.dmin1 > zero {
                // Late failure gives an excellent shift.
                s.tau = (s.tau + s.dmin) * (one - two * eps);
                s.ttype -= 11;
            } else {
                // Early failure: divide by 4.
                s.tau *= lit(0.25);
                s.ttype -= 12;
            }
        } else if s.dmin.is_nan() {
            if s.tau == zero {
                break false;
            }
            s.tau = zero;
        } else {
            break false;
        }
    };
    if !safe {
        // Risk of underflow.
        lasq6(z, s);
        s.tau = zero;
    }
    // Add the shift in doubled precision.
    let t;
    if s.tau < s.sigma {
        s.desig += s.tau;
        t = s.sigma + s.desig;
        s.desig -= t - s.sigma;
    } else {
        t = s.sigma + s.tau;
        s.desig += s.sigma - (t - s.tau);
    }
    s.sigma = t;
}

/// Approximates the smallest eigenvalue from the values of `d` in the previous
/// step, as the next shift (`xLASQ4`). Returns `None` to keep the previous shift,
/// for which LAPACK leaves `TAU` alone.
fn lasq4<R: Real>(z: &[R], n0in: usize, s: &mut Dqds<R>) -> Option<R> {
    let (zero, one, half, two) = (R::ZERO, R::ONE, R::HALF, R::TWO);
    let cnst1 = lit::<R>(0.563);
    let cnst2 = lit::<R>(1.01);
    let cnst3 = lit::<R>(1.05);
    let (quarter, third, hundred) = (lit::<R>(0.25), lit::<R>(0.333), lit::<R>(100.0));
    let (i0, n0, pp) = (s.i0, s.n0, s.pp);
    if s.dmin <= zero {
        // A negative dmin forces the shift to take that absolute value.
        s.ttype = -1;
        return Some(-s.dmin);
    }
    let nn = 4 * n0 + pp;
    // Sums up a geometric-like series going up the array from `start`; `None` if
    // it does not converge.
    let last = 4 * i0 - 1 + pp;
    let series = |start: usize, b2: R, a2: R| -> Option<R> {
        let (mut b2, mut a2) = (b2, a2);
        let mut i4 = start;
        while i4 >= last {
            if b2 == zero {
                break;
            }
            let b1 = b2;
            if z[i4] > z[i4 - 2] {
                return None;
            }
            b2 *= z[i4] / z[i4 - 2];
            a2 += b2;
            if hundred * fmax(b2, b1) < a2 || cnst1 < a2 {
                break;
            }
            i4 = i4.saturating_sub(4);
        }
        Some(a2)
    };
    let shift = |gam: R, a2: R, otherwise: R| {
        if a2 < cnst1 {
            gam * (one - a2.sqrt()) / (one + a2)
        } else {
            otherwise
        }
    };
    if n0in == n0 {
        // No eigenvalues deflated.
        if s.dmin == s.dn || s.dmin == s.dn1 {
            let b1 = z[nn - 3].sqrt() * z[nn - 5].sqrt();
            let b2 = z[nn - 7].sqrt() * z[nn - 9].sqrt();
            let a2 = z[nn - 7] + z[nn - 5];
            if s.dmin == s.dn && s.dmin1 == s.dn1 {
                // Cases 2 and 3.
                let gap2 = s.dmin2 - a2 - s.dmin2 * quarter;
                let gap1 = if gap2 > zero && gap2 > b2 {
                    a2 - s.dn - (b2 / gap2) * b2
                } else {
                    a2 - s.dn - (b1 + b2)
                };
                if gap1 > zero && gap1 > b1 {
                    s.ttype = -2;
                    return Some(fmax(s.dn - (b1 / gap1) * b1, half * s.dmin));
                }
                let mut t = zero;
                if s.dn > b1 {
                    t = s.dn - b1;
                }
                if a2 > b1 + b2 {
                    t = fmin(t, a2 - (b1 + b2));
                }
                s.ttype = -3;
                return Some(fmax(t, third * s.dmin));
            }
            // Case 4.
            s.ttype = -4;
            let (gam, a2, b2, np);
            if s.dmin == s.dn {
                gam = s.dn;
                a2 = zero;
                if z[nn - 5] > z[nn - 7] {
                    return None;
                }
                b2 = z[nn - 5] / z[nn - 7];
                np = nn - 9;
            } else {
                let top = nn - 2 * pp;
                gam = s.dn1;
                if z[top - 4] > z[top - 2] {
                    return None;
                }
                a2 = z[top - 4] / z[top - 2];
                if z[nn - 9] > z[nn - 11] {
                    return None;
                }
                b2 = z[nn - 9] / z[nn - 11];
                np = nn.saturating_sub(13);
            }
            let a2 = cnst3 * series(np, b2, a2 + b2)?;
            return Some(shift(gam, a2, quarter * s.dmin));
        }
        if s.dmin == s.dn2 {
            // Case 5.
            s.ttype = -5;
            let np = nn - 2 * pp;
            let (b1, b2) = (z[np - 2], z[np - 6]);
            if z[np - 8] > b2 || z[np - 4] > b1 {
                return None;
            }
            let mut a2 = (z[np - 8] / b2) * (one + z[np - 4] / b1);
            if n0 - i0 > 2 {
                let b2 = z[nn - 13] / z[nn - 15];
                a2 = cnst3 * series(nn.saturating_sub(17), b2, a2 + b2)?;
            }
            return Some(shift(s.dn2, a2, quarter * s.dmin));
        }
        // Case 6, no information to guide us.
        s.g = match s.ttype {
            -6 => s.g + third * (one - s.g),
            -18 => quarter * third,
            _ => quarter,
        };
        s.ttype = -6;
        return Some(s.g * s.dmin);
    }
    // Bounds the norm of the eigenvector for cases 7 to 11.
    let bound = |previous: bool| -> Option<R> {
        if z[nn - 5] > z[nn - 7] {
            return None;
        }
        let mut b1 = z[nn - 5] / z[nn - 7];
        let mut b2 = b1;
        if b2 != zero {
            let mut i4 = 4 * n0 - 9 + pp;
            while i4 >= last {
                let a2 = b1;
                if z[i4] > z[i4 - 2] {
                    return None;
                }
                b1 *= z[i4] / z[i4 - 2];
                b2 += b1;
                let term = if previous { fmax(b1, a2) } else { b1 };
                if hundred * term < b2 {
                    break;
                }
                i4 = i4.saturating_sub(4);
            }
        }
        Some((cnst3 * b2).sqrt())
    };
    if n0in == n0 + 1 {
        // One eigenvalue just deflated.
        if s.dmin1 == s.dn1 && s.dmin2 == s.dn2 {
            // Cases 7 and 8.
            s.ttype = -7;
            let t = third * s.dmin1;
            let b2 = bound(true)?;
            let a2 = s.dmin1 / (one + b2 * b2);
            let gap2 = half * s.dmin2 - a2;
            if gap2 > zero && gap2 > b2 * a2 {
                return Some(fmax(t, a2 * (one - cnst2 * a2 * (b2 / gap2) * b2)));
            }
            s.ttype = -8;
            return Some(fmax(t, a2 * (one - cnst2 * b2)));
        }
        // Case 9.
        s.ttype = -9;
        return Some(if s.dmin1 == s.dn1 {
            half * s.dmin1
        } else {
            quarter * s.dmin1
        });
    }
    if n0in == n0 + 2 {
        // Two eigenvalues deflated.
        if s.dmin2 == s.dn2 && two * z[nn - 5] < z[nn - 7] {
            // Case 10.
            s.ttype = -10;
            let t = third * s.dmin2;
            let b2 = bound(false)?;
            let a2 = s.dmin2 / (one + b2 * b2);
            let gap2 = z[nn - 7] + z[nn - 9] - z[nn - 11].sqrt() * z[nn - 9].sqrt() - a2;
            if gap2 > zero && gap2 > b2 * a2 {
                return Some(fmax(t, a2 * (one - cnst2 * a2 * (b2 / gap2) * b2)));
            }
            return Some(fmax(t, a2 * (one - cnst2 * b2)));
        }
        // Case 11.
        s.ttype = -11;
        return Some(quarter * s.dmin2);
    }
    // Case 12, more than two eigenvalues deflated.
    s.ttype = -12;
    Some(zero)
}

/// One dqds transform (`xLASQ5`).
fn lasq5<R: Real>(z: &mut [R], s: &mut Dqds<R>, eps: R) {
    let (i0, n0, pp) = (s.i0, s.n0, s.pp);
    if n0 < i0 + 2 {
        return;
    }
    // `SLASQ2` sets `IEEE` to false, `DLASQ2` to true.
    let ieee = R::MANTISSA_DIGITS > 24;
    let dthresh = eps * (s.sigma + s.tau);
    if s.tau < dthresh * R::HALF {
        s.tau = R::ZERO;
    }
    let tau = s.tau;
    let first = 4 * i0 + pp - 3;
    let mut emin = z[first + 4];
    let mut d = z[first] - tau;
    s.dmin = d;
    s.dmin1 = -z[first];
    // Without a shift, tiny values are flushed to zero.
    let flush = tau == R::ZERO;
    for k in i0..n0 - 2 {
        // Reads the current copy and the next q, writes the other copy.
        let cell: &mut [R; 6] = (&mut z[4 * k - 3..4 * k + 3])
            .try_into()
            .expect("six elements");
        let (q, e_in, q_next, e_out) = (1 - pp, 2 + pp, 4 + pp, 3 - pp);
        cell[q] = d + cell[e_in];
        if ieee {
            let temp = cell[q_next] / cell[q];
            d = d * temp - tau;
            cell[e_out] = cell[e_in] * temp;
        } else {
            if d < R::ZERO {
                return;
            }
            cell[e_out] = cell[q_next] * (cell[e_in] / cell[q]);
            d = cell[q_next] * (d / cell[q]) - tau;
        }
        if flush && d < dthresh {
            d = R::ZERO;
        }
        s.dmin = fmin(s.dmin, d);
        emin = fmin(cell[e_out], emin);
    }
    s.dn2 = d;
    s.dmin2 = s.dmin;
    // The last two steps are unrolled, to keep their results.
    let mut step = |j4: usize, d: R| {
        let j4p2 = j4 + 2 * pp - 1;
        z[j4 - 2] = d + z[j4p2];
        if !ieee && d < R::ZERO {
            return None;
        }
        z[j4] = z[j4p2 + 2] * (z[j4p2] / z[j4 - 2]);
        Some(z[j4p2 + 2] * (d / z[j4 - 2]) - tau)
    };
    let j4 = 4 * (n0 - 2) - pp;
    let Some(dn1) = step(j4, s.dn2) else { return };
    s.dn1 = dn1;
    s.dmin = fmin(s.dmin, dn1);
    s.dmin1 = s.dmin;
    let Some(dn) = step(j4 + 4, dn1) else { return };
    s.dn = dn;
    s.dmin = fmin(s.dmin, dn);
    z[j4 + 6] = dn;
    z[4 * n0 - pp] = emin;
}

/// One dqd transform, without a shift but safe from over- and underflow
/// (`xLASQ6`).
fn lasq6<R: Real>(z: &mut [R], s: &mut Dqds<R>) {
    let (i0, n0, pp) = (s.i0, s.n0, s.pp);
    if n0 < i0 + 2 {
        return;
    }
    let safmin = R::SAFE_MIN;
    let first = 4 * i0 + pp - 3;
    let mut emin = z[first + 4];
    let mut dmin = z[first];
    // One step for the element whose outputs are at `j4 - 2` and `j4`.
    let mut step = |j4: usize, d: R, dmin: &mut R, emin: &mut R| {
        let e = j4 + 2 * pp - 1;
        z[j4 - 2] = d + z[e];
        let next;
        if z[j4 - 2] == R::ZERO {
            z[j4] = R::ZERO;
            next = z[e + 2];
            *dmin = next;
            *emin = R::ZERO;
        } else if safmin * z[e + 2] < z[j4 - 2] && safmin * z[j4 - 2] < z[e + 2] {
            let temp = z[e + 2] / z[j4 - 2];
            z[j4] = z[e] * temp;
            next = d * temp;
        } else {
            z[j4] = z[e + 2] * (z[e] / z[j4 - 2]);
            next = z[e + 2] * (d / z[j4 - 2]);
        }
        *dmin = fmin(*dmin, next);
        (next, z[j4])
    };
    let mut d = dmin;
    for k in i0..n0 - 2 {
        let e;
        (d, e) = step(4 * k - pp, d, &mut dmin, &mut emin);
        emin = fmin(emin, e);
    }
    s.dn2 = d;
    s.dmin2 = dmin;
    s.dn1 = step(4 * (n0 - 2) - pp, s.dn2, &mut dmin, &mut emin).0;
    s.dmin1 = dmin;
    s.dn = step(4 * (n0 - 1) - pp, s.dn1, &mut dmin, &mut emin).0;
    s.dmin = dmin;
    z[4 * (n0 - 1) - pp + 2] = s.dn;
    z[4 * n0 - pp] = emin;
}
