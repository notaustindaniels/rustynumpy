//! Discrete distributions of `Generator` (`distributions.c`).

use std::hint::black_box;

use super::continuous::gamma;
use super::special::{loggam, to_i64};
use super::ziggurat::standard_exponential;
use crate::BitSource;

/// `i64::MAX` as C converts it: `2**63`.
const INT_MAX: f64 = i64::MAX as f64;

/// Poisson variate with mean `lam`. `RandomState` uses the same function.
pub fn poisson<B: BitSource + ?Sized>(bits: &mut B, lam: f64) -> i64 {
    if lam >= 10.0 {
        poisson_ptrs(bits, lam)
    } else if lam == 0.0 {
        0
    } else {
        poisson_product(bits, lam)
    }
}

/// Counts how many uniforms can be multiplied until the product is below `exp(-lam)`.
fn poisson_product<B: BitSource + ?Sized>(bits: &mut B, lam: f64) -> i64 {
    let limit = (-lam).exp();
    let mut count = 0;
    let mut product = 1.0;
    loop {
        product *= bits.next_double();
        // Not `<=`: a NaN has to end the loop.
        if product > limit {
            count += 1;
        } else {
            return count;
        }
    }
}

/// Transformed rejection: W. Hoermann, Insurance: Mathematics and Economics 12 (1993).
fn poisson_ptrs<B: BitSource + ?Sized>(bits: &mut B, lam: f64) -> i64 {
    let slam = lam.sqrt();
    let loglam = lam.ln();
    let b = 0.931 + 2.53 * slam;
    let a = -0.059 + 0.02483 * b;
    let invalpha = 1.1239 + 1.1328 / (b - 3.4);
    let vr = 0.9277 - 3.6224 / (b - 2.0);
    loop {
        let u = bits.next_double() - 0.5;
        let v = bits.next_double();
        let us = 0.5 - u.abs();
        let k = to_i64(((2.0 * a / us + b) * u + lam + 0.43).floor());
        if us >= 0.07 && v <= vr {
            return k;
        }
        if k < 0 || (us < 0.013 && v > us) {
            continue;
        }
        // log(0) is fine here.
        if v.ln() + invalpha.ln() - (a / (us * us) + b).ln()
            <= -lam + k as f64 * loglam - loggam(k as f64 + 1.0)
        {
            return k;
        }
    }
}

/// Number of failures before `n` successes of probability `p`.
pub fn negative_binomial<B: BitSource + ?Sized>(bits: &mut B, n: f64, p: f64) -> i64 {
    let mean = gamma(bits, n, (1.0 - p) / p);
    poisson(bits, mean)
}

/// Logarithmic series variate.
pub fn logseries<B: BitSource + ?Sized>(bits: &mut B, p: f64) -> i64 {
    let r = (-p).ln_1p();
    logseries_with(bits, p, |u| -(r * u).exp_m1())
}

/// The algorithm shared with `RandomState`; `q(u)` is `1 - (1 - p)**u`.
pub(super) fn logseries_with<B: BitSource + ?Sized>(
    bits: &mut B,
    p: f64,
    q: impl Fn(f64) -> f64,
) -> i64 {
    loop {
        let v = bits.next_double();
        if v >= p {
            return 1;
        }
        let q = q(bits.next_double());
        if v <= q * q {
            let result = to_i64((1.0 + v.ln() / q.ln()).floor());
            if result < 1 || v == 0.0 {
                continue;
            }
            return result;
        }
        return if v >= q { 1 } else { 2 };
    }
}

/// Number of trials up to the first success of probability `p`.
pub fn geometric<B: BitSource + ?Sized>(bits: &mut B, p: f64) -> i64 {
    if p >= 0.333333333333333333333333 {
        return geometric_search(bits, p);
    }
    let z = (-standard_exponential(bits) / (-p).ln_1p()).ceil();
    if z >= INT_MAX { i64::MAX } else { to_i64(z) }
}

pub(super) fn geometric_search<B: BitSource + ?Sized>(bits: &mut B, p: f64) -> i64 {
    let mut count = 1;
    let (mut sum, mut product) = (p, p);
    let q = 1.0 - p;
    let u = bits.next_double();
    while u > sum {
        product *= q;
        let next = sum + product;
        if next == sum {
            // Rounding keeps the sum below `u` for good. NumPy's loop never ends here.
            break;
        }
        sum = next;
        count += 1;
    }
    count
}

/// Zipf variate with exponent `a > 1`.
pub fn zipf<B: BitSource + ?Sized>(bits: &mut B, a: f64) -> i64 {
    if a >= 1025.0 {
        // 2**(a - 1) would overflow; larger values are less likely than 3e-309.
        return 1;
    }
    // Smaller uniforms would only give values that are rejected as too large.
    // (`black_box`: see `zipf_with`.)
    let u_min = black_box(INT_MAX).powf(-(a - 1.0));
    zipf_with(bits, a, |u| u * u_min + (1.0 - u))
}

/// The rejection loop shared with `RandomState`; `map` turns a uniform into the one
/// that the proposal is made from.
pub(super) fn zipf_with<B: BitSource + ?Sized>(
    bits: &mut B,
    a: f64,
    map: impl Fn(f64) -> f64,
) -> i64 {
    let am1 = a - 1.0;
    // Hidden from the optimiser, which would call `exp2` instead: that rounds differently.
    let b = black_box(2.0f64).powf(am1);
    loop {
        let u = map(bits.next_double());
        let v = bits.next_double();
        let x = u.powf(-1.0 / am1).floor();
        // The variate is truncated to the range of the result type.
        if x > INT_MAX || x < 1.0 {
            continue;
        }
        let t = (1.0 + 1.0 / x).powf(am1);
        if v * x * (t - 1.0) / (b - 1.0) <= t / b {
            return to_i64(x);
        }
    }
}
