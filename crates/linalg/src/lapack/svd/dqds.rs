//! Singular values of bidiagonal matrices without vectors by the dqds algorithm
//! (`f2c_{s,d}_lapack.c`: `?lasq1` to `?lasq6`).
//!
//! The algorithm works on an array of squares that holds two sets of values, "ping"
//! and "pong": each transform reads one and writes the other. Position `k`, counted
//! from 1, has the elements `4k - 3 .. 4k`: q of both sets and then e of both sets.
//! Transforms that go beyond what the C code of NumPy does (a threshold for tiny
//! values without a shift) come from later versions of LAPACK, which compiled NumPy
//! uses.

use std::ops::{Index, IndexMut};

use rustynumpy_math::blas::RealScalar;

use super::divide::rescale;
use crate::lapack::util::{las2, lasrt, prec, real, safmin};

/// An array with indices from 1, which may be computed with signed numbers.
struct Qd<R>(Vec<R>);

impl<R> Index<isize> for Qd<R> {
    type Output = R;
    fn index(&self, i: isize) -> &R {
        &self.0[(i - 1) as usize]
    }
}

impl<R> IndexMut<isize> for Qd<R> {
    fn index_mut(&mut self, i: isize) -> &mut R {
        &mut self.0[(i - 1) as usize]
    }
}

impl<R> Qd<R> {
    fn swap(&mut self, i: isize, j: isize) {
        self.0.swap((i - 1) as usize, (j - 1) as usize)
    }

    /// Reverse the block `i0..=n0`, both sets if `both` is set and else only the first.
    fn reverse(&mut self, i0: isize, n0: isize, both: bool) {
        let ends = 4 * (i0 + n0);
        for i4 in (4 * i0..=2 * (i0 + n0 - 1)).step_by(4) {
            self.swap(i4 - 3, ends - i4 - 3);
            self.swap(i4 - 1, ends - i4 - 5);
            if both {
                self.swap(i4 - 2, ends - i4 - 2);
                self.swap(i4, ends - i4 - 4);
            }
        }
    }
}

/// Why there is no result.
enum Failure {
    /// A value that should be positive was not.
    Split,
    /// Too many iterations in a block.
    Iterations,
    /// Too many blocks.
    Blocks,
}

/// [`lasq1`] with the reason of a failure.
fn values<R: RealScalar>(d: &mut [R], e: &[R]) -> Result<(), Failure> {
    let n = d.len();
    if n <= 1 {
        d.iter_mut().for_each(|d| *d = d.abs());
        return Ok(());
    }
    let e = &e[..n - 1];
    if n == 2 {
        let (small, large) = las2(d[0], e[0], d[1]);
        (d[0], d[1]) = (large, small);
        return Ok(());
    }
    let largest = |start: R, x: &[R]| x.iter().fold(start, |m, x| RealScalar::max(m, x.abs()));
    let mut max = largest(R::ZERO, e);
    if max == R::ZERO {
        d.iter_mut().for_each(|d| *d = d.abs());
        lasrt(true, d);
        return Ok(());
    }
    max = largest(max, d);
    let scale = (prec::<R>() / safmin::<R>()).sqrt();
    let mut z = vec![R::ZERO; 4 * n];
    for i in 0..n {
        z[2 * i] = d[i].abs();
        if i < n - 1 {
            z[2 * i + 1] = e[i].abs();
        }
    }
    rescale(max, scale, &mut z[..2 * n - 1]);
    z[..2 * n - 1].iter_mut().for_each(|z| *z *= *z);
    let mut z = Qd(z);
    eigenvalues(n as isize, &mut z)?;
    for (d, z) in d.iter_mut().zip(&z.0) {
        *d = z.sqrt();
    }
    rescale(scale, max, d);
    Ok(())
}

/// The singular values of the bidiagonal matrix with the diagonal `d` and `e` next to it,
/// in decreasing order in `d`.
///
/// Returns 0, or a positive number if the algorithm failed. `d` is unchanged then.
pub fn lasq1<R: RealScalar>(d: &mut [R], e: &[R]) -> usize {
    match values(d, e) {
        Ok(()) => 0,
        Err(Failure::Split) => 1,
        Err(Failure::Iterations) => 2,
        Err(Failure::Blocks) => 3,
    }
}

/// The values of the 2 by 2 matrix `q1, e, q2` of squares.
fn two_by_two<R: RealScalar>(q1: R, e: R, q2: R, tol2: R) -> (R, R) {
    let (one, half) = (R::ONE, real::<R>(0.5));
    let (q1, q2) = if q2 > q1 { (q2, q1) } else { (q1, q2) };
    let coupled = e > q2 * tol2;
    if !coupled {
        return (q1, q2);
    }
    let mut t = half * ((q1 - q2) + e);
    let mut s = q2 * (e / t);
    if s <= t {
        s = q2 * (e / (t * (one + (one + s / t).sqrt())));
    } else {
        s = q2 * (e / (t + t.sqrt() * (t + s).sqrt()));
    }
    t = q1 + (s + e);
    (t, q2 * (q1 / t))
}

/// The state between transforms.
struct State<R> {
    /// The current block, and which of the sets is current: 0 or 1. 2 is 0 after the
    /// block has been reversed.
    i0: isize,
    n0: isize,
    pp: isize,
    /// The sum of all shifts and its rounding error.
    sigma: R,
    desig: R,
    qmax: R,
    /// How the shift was chosen.
    ttype: i32,
    tau: R,
    g: R,
    min: Minima<R>,
}

/// Values of `d` in the last transform.
#[derive(Clone, Copy)]
struct Minima<R> {
    /// The minimum over all, without the last and without the last two.
    dmin: R,
    dmin1: R,
    dmin2: R,
    /// The last three values.
    dn: R,
    dn1: R,
    dn2: R,
}

/// Eigenvalues of the matrix whose qd array is `q1, e1, q2, e2, ..`: the first `n`
/// elements of `z` in the end, in decreasing order.
fn eigenvalues<R: RealScalar>(n: isize, z: &mut Qd<R>) -> Result<(), Failure> {
    let zero = R::ZERO;
    let (eps, safmin) = (prec::<R>(), safmin::<R>());
    let tol = eps * real(100.0);
    let tol2 = tol * tol;
    let half = real::<R>(0.5);
    let (max, min) = (<R as RealScalar>::max, <R as RealScalar>::min);

    for k in (1..=n).rev() {
        z[4 * k] = zero;
        z[4 * k - 1] = z[2 * k];
        z[4 * k - 2] = zero;
        z[4 * k - 3] = z[2 * k - 1];
    }
    z[4 * n - 1] = zero;
    let (mut i0, n0) = (1, n);
    if z[4 * i0 - 3] * real(1.5) < z[4 * n0 - 3] {
        z.reverse(i0, n0, false);
    }

    // Initial split checking by two transforms without shifts.
    let mut pp = 0;
    let mut qmax = zero;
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
        let mut emin = z[4 * i0 + pp + 1];
        d = z[4 * i0 + pp - 3];
        for i4 in (4 * i0 + pp..=4 * (n0 - 1) + pp).step_by(4) {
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
            emin = min(emin, z[e]);
        }
        z[4 * n0 - pp - 2] = d;
        qmax = z[4 * i0 - pp - 2];
        for i4 in (4 * i0 - pp + 2..=4 * n0 - pp - 2).step_by(4) {
            qmax = max(qmax, z[i4]);
        }
        pp = 1 - pp;
    }

    let none = Minima { dmin: zero, dmin1: zero, dmin2: zero, dn: zero, dn1: zero, dn2: zero };
    let mut s = State {
        i0,
        n0,
        pp,
        sigma: zero,
        desig: zero,
        qmax,
        ttype: 0,
        tau: zero,
        g: zero,
        min: none,
    };
    let mut blocks = 0;
    while s.n0 >= 1 {
        blocks += 1;
        if blocks > n + 1 {
            return Err(Failure::Blocks);
        }
        let n0 = s.n0;
        // The shift of a finished block is kept with the opposite sign in its last e.
        s.desig = zero;
        s.sigma = if n0 == n { zero } else { -z[4 * n0 - 1] };
        if s.sigma < zero {
            return Err(Failure::Split);
        }
        // Find the first index of the last unreduced block, and Gershgorin bounds.
        let mut emax = zero;
        let mut qmin = z[4 * n0 - 3];
        s.qmax = qmin;
        let mut i4 = 4 * n0;
        while i4 >= 8 {
            if z[i4 - 5] <= zero {
                break;
            }
            if qmin >= real::<R>(4.0) * emax {
                qmin = min(qmin, z[i4 - 3]);
                emax = max(emax, z[i4 - 5]);
            }
            s.qmax = max(s.qmax, z[i4 - 7] + z[i4 - 5]);
            i4 -= 4;
        }
        i0 = i4 / 4;
        s.i0 = i0;
        s.pp = 0;
        if n0 - i0 > 1 {
            let mut dee = z[4 * i0 - 3];
            let mut deemin = dee;
            let mut kmin = i0;
            for i4 in (4 * i0 + 1..=4 * n0 - 3).step_by(4) {
                dee = z[i4] * (dee / (dee + z[i4 - 2]));
                if dee <= deemin {
                    deemin = dee;
                    kmin = (i4 + 3) / 4;
                }
            }
            if (kmin - i0) * 2 < n0 - kmin && deemin <= half * z[4 * n0 - 3] {
                s.pp = 2;
                z.reverse(i0, n0, true);
            }
        }
        let two = real::<R>(2.0);
        s.min.dmin = -max(zero, qmin - two * qmin.sqrt() * emax.sqrt());

        // Values converge at the end of the block until none is left. Splitting off a
        // part at the end makes that the block.
        let mut iterations = 30 * (n0 - i0 + 1);
        while s.i0 <= s.n0 {
            if iterations == 0 {
                return Err(Failure::Iterations);
            }
            iterations -= 1;
            s.step(z, tol, tol2);
            s.pp = 1 - s.pp;
            let (i0, n0) = (s.i0, s.n0);
            if s.pp == 0
                && n0 - i0 >= 3
                && (z[4 * n0] <= tol2 * s.qmax || z[4 * n0 - 1] <= tol2 * s.sigma)
            {
                let mut split = i0 - 1;
                s.qmax = z[4 * i0 - 3];
                let mut emin = z[4 * i0 - 1];
                let mut oldemn = z[4 * i0];
                for i4 in (4 * i0..=4 * (n0 - 3)).step_by(4) {
                    if z[i4] <= tol2 * z[i4 - 3] || z[i4 - 1] <= tol2 * s.sigma {
                        z[i4 - 1] = -s.sigma;
                        split = i4 / 4;
                        s.qmax = zero;
                        emin = z[i4 + 3];
                        oldemn = z[i4 + 4];
                    } else {
                        s.qmax = max(s.qmax, z[i4 + 1]);
                        emin = min(emin, z[i4 - 1]);
                        oldemn = min(oldemn, z[i4]);
                    }
                }
                z[4 * n0 - 1] = emin;
                z[4 * n0] = oldemn;
                s.i0 = split + 1;
            }
        }
    }
    for k in 2..=n {
        z[k] = z[4 * k - 3];
    }
    lasrt(true, &mut z.0[..n as usize]);
    Ok(())
}

impl<R: RealScalar> State<R> {
    /// Remove values that have converged, then choose a shift and transform until
    /// that succeeds (`lasq3`).
    fn step(&mut self, z: &mut Qd<R>, tol: R, tol2: R) {
        let zero = R::ZERO;
        let (max, min) = (<R as RealScalar>::max, <R as RealScalar>::min);
        let (i0, n0in) = (self.i0, self.n0);
        loop {
            let (n0, pp) = (self.n0, self.pp);
            if n0 < i0 {
                return;
            }
            let nn = 4 * n0 + pp;
            let sigma = self.sigma;
            // Has the last element of e become negligible, or the one before it?
            let one = n0 == i0
                || n0 != i0 + 1
                    && !(z[nn - 5] > tol2 * (sigma + z[nn - 3])
                        && z[nn - 2 * pp - 4] > tol2 * z[nn - 7]);
            if one {
                z[4 * n0 - 3] = z[4 * n0 + pp - 3] + sigma;
                self.n0 -= 1;
                continue;
            }
            if n0 != i0 + 1 && z[nn - 9] > tol2 * sigma && z[nn - 2 * pp - 8] > tol2 * z[nn - 11] {
                break;
            }
            let (large, small) = two_by_two(z[nn - 7], z[nn - 5], z[nn - 3], tol2);
            z[4 * n0 - 7] = large + sigma;
            z[4 * n0 - 3] = small + sigma;
            self.n0 -= 2;
        }
        if self.pp == 2 {
            self.pp = 0;
        }
        let (n0, pp) = (self.n0, self.pp);

        // Reverse the block if that is likely to help.
        if (self.min.dmin <= zero || n0 < n0in)
            && z[4 * i0 + pp - 3] * real(1.5) < z[4 * n0 + pp - 3]
        {
            z.reverse(i0, n0, true);
            if n0 - i0 <= 4 {
                z[4 * n0 + pp - 1] = z[4 * i0 + pp - 1];
                z[4 * n0 - pp] = z[4 * i0 - pp];
            }
            self.min.dmin2 = min(self.min.dmin2, z[4 * n0 + pp - 1]);
            let e = min(z[4 * n0 + pp - 1], z[4 * i0 + pp - 1]);
            z[4 * n0 + pp - 1] = min(e, z[4 * i0 + pp + 3]);
            let e = min(z[4 * n0 - pp], z[4 * i0 - pp]);
            z[4 * n0 - pp] = min(e, z[4 * i0 - pp + 4]);
            self.qmax = max(max(self.qmax, z[4 * i0 + pp - 3]), z[4 * i0 + pp + 1]);
            self.min.dmin = -zero;
        }

        self.choose_shift(z, n0in);
        let eps = prec::<R>();
        loop {
            self.min = transform(i0, n0, z, pp, &mut self.tau, self.sigma, eps);
            let m = &mut self.min;
            if m.dmin >= zero && m.dmin1 >= zero {
                break;
            }
            if m.dmin < zero
                && m.dmin1 > zero
                && z[4 * (n0 - 1) - pp] < tol * (self.sigma + m.dn1)
                && m.dn.abs() < tol * self.sigma
            {
                // Convergence hidden by a negative dn.
                z[4 * (n0 - 1) - pp + 2] = zero;
                m.dmin = zero;
                break;
            }
            if m.dmin < zero {
                // The shift was too large.
                if self.ttype < -22 {
                    self.tau = zero;
                } else if m.dmin1 > zero {
                    self.tau = (self.tau + m.dmin) * (R::ONE - real::<R>(2.0) * eps);
                    self.ttype -= 11;
                } else {
                    self.tau *= real(0.25);
                    self.ttype -= 12;
                }
                continue;
            }
            if m.dmin.is_nan() && self.tau != zero {
                self.tau = zero;
                continue;
            }
            // Risk of underflow.
            self.min = safe_transform(i0, n0, z, pp);
            self.tau = zero;
            break;
        }

        // Add the shift to the sum with compensation.
        let (sigma, tau) = (self.sigma, self.tau);
        let t;
        if tau < sigma {
            self.desig += tau;
            t = sigma + self.desig;
            self.desig -= t - sigma;
        } else {
            t = sigma + tau;
            self.desig += sigma - (t - tau);
        }
        self.sigma = t;
    }

    /// Choose the shift `tau`, an approximation of the smallest eigenvalue from the
    /// values of the last transform (`lasq4`). `n0in` is the end of the block before
    /// values were removed.
    fn choose_shift(&mut self, z: &Qd<R>, n0in: isize) {
        // Limits from the original, found by experiments.
        let cnst1 = real::<R>(0.563);
        let cnst2 = real::<R>(1.01);
        let cnst3 = real::<R>(1.05);
        let (zero, one) = (R::ZERO, R::ONE);
        let (quarter, third, half) = (real::<R>(0.25), real::<R>(0.333), real::<R>(0.5));
        let hundred = real::<R>(100.0);
        let (max, min) = (<R as RealScalar>::max, <R as RealScalar>::min);
        let Minima { dmin, dmin1, dmin2, dn, dn1, dn2 } = self.min;
        let (i0, n0, pp) = (self.i0, self.n0, self.pp);

        if dmin <= zero {
            self.tau = -dmin;
            self.ttype = -1;
            return;
        }
        let nn = 4 * n0 + pp;
        let first = 4 * i0 - 1 + pp;
        // Wherever the elements do not decrease, the last shift is kept.
        let s;
        if n0in == n0 {
            // No values converged.
            if dmin == dn || dmin == dn1 {
                let mut b1 = z[nn - 3].sqrt() * z[nn - 5].sqrt();
                let mut b2 = z[nn - 7].sqrt() * z[nn - 9].sqrt();
                let mut a2 = z[nn - 7] + z[nn - 5];
                if dmin == dn && dmin1 == dn1 {
                    let gap2 = dmin2 - a2 - dmin2 * quarter;
                    let gap1 = if gap2 > zero && gap2 > b2 {
                        a2 - dn - (b2 / gap2) * b2
                    } else {
                        a2 - dn - (b1 + b2)
                    };
                    if gap1 > zero && gap1 > b1 {
                        s = max(dn - (b1 / gap1) * b1, half * dmin);
                        self.ttype = -2;
                    } else {
                        let mut t = if dn > b1 { dn - b1 } else { zero };
                        if a2 > b1 + b2 {
                            t = min(t, a2 - (b1 + b2));
                        }
                        s = max(t, third * dmin);
                        self.ttype = -3;
                    }
                } else {
                    self.ttype = -4;
                    let gam;
                    let start;
                    if dmin == dn {
                        gam = dn;
                        a2 = zero;
                        if z[nn - 5] > z[nn - 7] {
                            return;
                        }
                        b2 = z[nn - 5] / z[nn - 7];
                        start = nn - 9;
                    } else {
                        let np = nn - 2 * pp;
                        gam = dn1;
                        if z[np - 4] > z[np - 2] {
                            return;
                        }
                        a2 = z[np - 4] / z[np - 2];
                        if z[nn - 9] > z[nn - 11] {
                            return;
                        }
                        b2 = z[nn - 9] / z[nn - 11];
                        start = nn - 13;
                    }
                    // Approximate the contribution to the norm squared from i < nn-1.
                    a2 += b2;
                    for i4 in (first..=start).rev().step_by(4) {
                        if b2 == zero {
                            break;
                        }
                        b1 = b2;
                        if z[i4] > z[i4 - 2] {
                            return;
                        }
                        b2 *= z[i4] / z[i4 - 2];
                        a2 += b2;
                        if hundred * max(b2, b1) < a2 || cnst1 < a2 {
                            break;
                        }
                    }
                    a2 *= cnst3;
                    // A bound of the Rayleigh quotient residual.
                    s = if a2 < cnst1 {
                        gam * (one - a2.sqrt()) / (one + a2)
                    } else {
                        quarter * dmin
                    };
                }
            } else if dmin == dn2 {
                self.ttype = -5;
                let np = nn - 2 * pp;
                let b1 = z[np - 2];
                let mut b2 = z[np - 6];
                if z[np - 8] > b2 || z[np - 4] > b1 {
                    return;
                }
                let mut a2 = (z[np - 8] / b2) * (one + z[np - 4] / b1);
                if n0 - i0 > 2 {
                    b2 = z[nn - 13] / z[nn - 15];
                    a2 += b2;
                    for i4 in (first..=nn - 17).rev().step_by(4) {
                        if b2 == zero {
                            break;
                        }
                        let b1 = b2;
                        if z[i4] > z[i4 - 2] {
                            return;
                        }
                        b2 *= z[i4] / z[i4 - 2];
                        a2 += b2;
                        if hundred * max(b2, b1) < a2 || cnst1 < a2 {
                            break;
                        }
                    }
                    a2 *= cnst3;
                }
                s = if a2 < cnst1 { dn2 * (one - a2.sqrt()) / (one + a2) } else { quarter * dmin };
            } else {
                // No information to guide us.
                if self.ttype == -6 {
                    self.g += third * (one - self.g);
                } else if self.ttype == -18 {
                    self.g = quarter * third;
                } else {
                    self.g = quarter;
                }
                s = self.g * dmin;
                self.ttype = -6;
            }
        } else if n0in == n0 + 1 {
            // One value has just converged. Use dmin1 and dn1 for dmin and dn.
            if dmin1 == dn1 && dmin2 == dn2 {
                self.ttype = -7;
                let t = third * dmin1;
                if z[nn - 5] > z[nn - 7] {
                    return;
                }
                let mut b1 = z[nn - 5] / z[nn - 7];
                let mut b2 = b1;
                if b2 != zero {
                    for i4 in (first..=nn - 9).rev().step_by(4) {
                        let last = b1;
                        if z[i4] > z[i4 - 2] {
                            return;
                        }
                        b1 *= z[i4] / z[i4 - 2];
                        b2 += b1;
                        if hundred * max(b1, last) < b2 {
                            break;
                        }
                    }
                }
                b2 = (cnst3 * b2).sqrt();
                let a2 = dmin1 / (one + b2 * b2);
                let gap2 = half * dmin2 - a2;
                if gap2 > zero && gap2 > b2 * a2 {
                    s = max(t, a2 * (one - cnst2 * a2 * (b2 / gap2) * b2));
                } else {
                    s = max(t, a2 * (one - cnst2 * b2));
                    self.ttype = -8;
                }
            } else {
                s = if dmin1 == dn1 { half * dmin1 } else { quarter * dmin1 };
                self.ttype = -9;
            }
        } else if n0in == n0 + 2 {
            // Two values converged. Use dmin2 and dn2 for dmin and dn.
            if dmin2 == dn2 && real::<R>(2.0) * z[nn - 5] < z[nn - 7] {
                self.ttype = -10;
                let t = third * dmin2;
                if z[nn - 5] > z[nn - 7] {
                    return;
                }
                let mut b1 = z[nn - 5] / z[nn - 7];
                let mut b2 = b1;
                if b2 != zero {
                    for i4 in (first..=nn - 9).rev().step_by(4) {
                        if z[i4] > z[i4 - 2] {
                            return;
                        }
                        b1 *= z[i4] / z[i4 - 2];
                        b2 += b1;
                        if hundred * b1 < b2 {
                            break;
                        }
                    }
                }
                b2 = (cnst3 * b2).sqrt();
                let a2 = dmin2 / (one + b2 * b2);
                let gap2 = z[nn - 7] + z[nn - 9] - z[nn - 11].sqrt() * z[nn - 9].sqrt() - a2;
                s = if gap2 > zero && gap2 > b2 * a2 {
                    max(t, a2 * (one - cnst2 * a2 * (b2 / gap2) * b2))
                } else {
                    max(t, a2 * (one - cnst2 * b2))
                };
            } else {
                s = quarter * dmin2;
                self.ttype = -11;
            }
        } else {
            // More than two values converged. Nothing is known.
            s = zero;
            self.ttype = -12;
        }
        self.tau = s;
    }
}

/// The positions of the current q and e, and of the new ones, of index `k`.
fn places(k: isize, pp: isize) -> (isize, isize, isize, isize) {
    (4 * k - 3 + pp, 4 * k - 1 + pp, 4 * k - 2 - pp, 4 * k - pp)
}

/// One transform with the shift `tau` (`lasq5`), which becomes zero if it is too small
/// to matter.
///
/// LAPACK has two versions of the loop: double precision uses the faster one, single
/// precision the one that avoids overflow and gives up at the first negative value of `d`,
/// because the other has failed with some matrices.
fn transform<R: RealScalar>(
    i0: isize,
    n0: isize,
    z: &mut Qd<R>,
    pp: isize,
    tau: &mut R,
    sigma: R,
    eps: R,
) -> Minima<R> {
    let min = <R as RealScalar>::min;
    // Only the signs of the minima matter then, as the shift has to be smaller.
    let failed = |dmin| Minima { dmin, dmin1: dmin, dmin2: dmin, dn: dmin, dn1: dmin, dn2: dmin };
    let thresh = eps * (sigma + *tau);
    if *tau < thresh * real(0.5) {
        *tau = R::ZERO;
    }
    let tau = *tau;
    let flush = tau == R::ZERO;
    let careful = size_of::<R>() == size_of::<f32>();
    let mut d = z[4 * i0 + pp - 3] - tau;
    let mut emin = z[4 * i0 + pp + 1];
    let mut dmin = d;
    for k in i0..=n0 - 3 {
        let (_, e, newq, newe) = places(k, pp);
        z[newq] = d + z[e];
        if careful {
            if d < R::ZERO {
                return failed(dmin);
            }
            z[newe] = z[e + 2] * (z[e] / z[newq]);
            d = z[e + 2] * (d / z[newq]) - tau;
        } else {
            let temp = z[e + 2] / z[newq];
            d = d * temp - tau;
            z[newe] = z[e] * temp;
        }
        if flush && d < thresh {
            d = R::ZERO;
        }
        dmin = min(dmin, d);
        emin = min(z[newe], emin);
    }
    // The last two always avoid overflow.
    let mut last = |k: isize, d: R| {
        let (_, e, newq, newe) = places(k, pp);
        z[newq] = d + z[e];
        z[newe] = z[e + 2] * (z[e] / z[newq]);
        z[e + 2] * (d / z[newq]) - tau
    };
    let (dn2, dmin2) = (d, dmin);
    if careful && dn2 < R::ZERO {
        return failed(dmin2);
    }
    let dn1 = last(n0 - 2, dn2);
    let dmin1 = min(dmin2, dn1);
    if careful && dn1 < R::ZERO {
        return failed(dmin1);
    }
    let dn = last(n0 - 1, dn1);
    let dmin = min(dmin1, dn);
    let (_, _, newq, newe) = places(n0, pp);
    z[newq] = dn;
    z[newe] = emin;
    Minima { dmin, dmin1, dmin2, dn, dn1, dn2 }
}

/// One transform without a shift that takes care of underflow (`lasq6`).
fn safe_transform<R: RealScalar>(i0: isize, n0: isize, z: &mut Qd<R>, pp: isize) -> Minima<R> {
    let min = <R as RealScalar>::min;
    let safmin = safmin::<R>();
    let mut emin = z[4 * i0 + pp + 1];
    let mut d = z[4 * i0 + pp - 3];
    let mut dmin = d;
    // Values of d and their minimum after the last steps.
    let mut history = [(d, dmin); 3];
    for k in i0..n0 {
        let (_, e, newq, newe) = places(k, pp);
        z[newq] = d + z[e];
        let q = z[e + 2];
        if z[newq] == R::ZERO {
            z[newe] = R::ZERO;
            d = q;
            dmin = d;
            emin = R::ZERO;
        } else if safmin * q < z[newq] && safmin * z[newq] < q {
            let temp = q / z[newq];
            z[newe] = z[e] * temp;
            d *= temp;
        } else {
            z[newe] = q * (z[e] / z[newq]);
            d = q * (d / z[newq]);
        }
        dmin = min(dmin, d);
        if k < n0 - 2 {
            emin = min(emin, z[newe]);
        }
        history = [history[1], history[2], (d, dmin)];
    }
    let (_, _, newq, newe) = places(n0, pp);
    z[newq] = d;
    z[newe] = emin;
    let [(dn2, dmin2), (dn1, dmin1), (dn, dmin)] = history;
    Minima { dmin, dmin1, dmin2, dn, dn1, dn2 }
}
