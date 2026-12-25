//! Distributions whose `RandomState` stream was frozen at NumPy 1.16 (`legacy-distributions.c`).
//!
//! `RandomState` uses the functions of the [parent module](super) for everything that is
//! not here: [`poisson`], [`laplace`](super::laplace),
//! [`gumbel`](super::gumbel), [`logistic`](super::logistic),
//! [`triangular`](super::triangular), [`uniform`](super::uniform),
//! [`standard_uniform`](super::standard_uniform), [`interval`](super::interval),
//! [`positive_i64`](super::positive_i64) and [`bounded`](super::bounded) with `masked`.
//!
//! Normal variates come in pairs. The second one waits in a [`SavedGauss`], which is part
//! of the state of a `RandomState` and must be cleared when the generator is seeded.

use super::binomial::{Binomial, draw, multinomial_with};
use super::continuous::{self, Primitives};
use super::discrete::{geometric_search, logseries_with, poisson, zipf_with};
use super::hypergeometric::{D1, D2, check_urn, mode};
use super::special::{loggam, min, to_i64};
use crate::BitSource;

/// The second normal variate of a pair, if it has not been handed out yet: the fields
/// of the same names in `RandomState.get_state()`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SavedGauss {
    /// Whether the next normal variate is `gauss`.
    pub has_gauss: bool,
    /// Without `has_gauss` this is 0, unless `set_state` was given something else.
    pub gauss: f64,
}

struct Polar<'a, B: ?Sized> {
    bits: &'a mut B,
    saved: &'a mut SavedGauss,
}

impl<B: BitSource + ?Sized> Primitives for Polar<'_, B> {
    #[inline]
    fn uniform(&mut self) -> f64 {
        self.bits.next_double()
    }
    #[inline]
    fn exponential(&mut self) -> f64 {
        standard_exponential(self.bits)
    }
    #[inline]
    fn normal(&mut self) -> f64 {
        gauss(self.bits, self.saved)
    }
}

/// Standard normal variate by the polar method.
pub fn gauss<B: BitSource + ?Sized>(bits: &mut B, saved: &mut SavedGauss) -> f64 {
    if saved.has_gauss {
        return std::mem::take(saved).gauss;
    }
    loop {
        let x1 = 2.0 * bits.next_double() - 1.0;
        let x2 = 2.0 * bits.next_double() - 1.0;
        let r2 = x1 * x1 + x2 * x2;
        if r2 >= 1.0 || r2 == 0.0 {
            continue;
        }
        let f = (-2.0 * r2.ln() / r2).sqrt();
        *saved = SavedGauss { has_gauss: true, gauss: f * x1 };
        return f * x2;
    }
}

/// Exponential variate with mean 1 by inversion.
#[inline]
pub fn standard_exponential<B: BitSource + ?Sized>(bits: &mut B) -> f64 {
    -(1.0 - bits.next_double()).ln()
}

/// Exponential variate with mean `scale`.
pub fn exponential<B: BitSource + ?Sized>(bits: &mut B, scale: f64) -> f64 {
    scale * standard_exponential(bits)
}

/// Gamma variate with scale 1.
pub fn standard_gamma<B: BitSource + ?Sized>(
    bits: &mut B,
    saved: &mut SavedGauss,
    shape: f64,
) -> f64 {
    continuous::gamma_from(&mut Polar { bits, saved }, shape)
}

/// Gamma variate.
pub fn gamma<B: BitSource + ?Sized>(
    bits: &mut B,
    saved: &mut SavedGauss,
    shape: f64,
    scale: f64,
) -> f64 {
    scale * standard_gamma(bits, saved, shape)
}

/// Pareto II (Lomax) variate.
pub fn pareto<B: BitSource + ?Sized>(bits: &mut B, a: f64) -> f64 {
    (standard_exponential(bits) / a).exp() - 1.0
}

/// Weibull variate with scale 1.
pub fn weibull<B: BitSource + ?Sized>(bits: &mut B, a: f64) -> f64 {
    if a == 0.0 { 0.0 } else { standard_exponential(bits).powf(1.0 / a) }
}

/// Variate on `[0, 1]` with density `a * x**(a - 1)`.
pub fn power<B: BitSource + ?Sized>(bits: &mut B, a: f64) -> f64 {
    (1.0 - (-standard_exponential(bits)).exp()).powf(1.0 / a)
}

/// Rayleigh variate.
pub fn rayleigh<B: BitSource + ?Sized>(bits: &mut B, mode: f64) -> f64 {
    mode * (-2.0 * (-bits.next_double()).ln_1p()).sqrt()
}

/// Chi-square variate with `df` degrees of freedom.
pub fn chisquare<B: BitSource + ?Sized>(bits: &mut B, saved: &mut SavedGauss, df: f64) -> f64 {
    continuous::chisquare_from(&mut Polar { bits, saved }, df)
}

/// Noncentral chi-square variate. A NaN `nonc` gives NaN but consumes bits.
pub fn noncentral_chisquare<B: BitSource + ?Sized>(
    bits: &mut B,
    saved: &mut SavedGauss,
    df: f64,
    nonc: f64,
) -> f64 {
    if nonc == 0.0 {
        return chisquare(bits, saved, df);
    }
    if 1.0 < df {
        let chi2 = chisquare(bits, saved, df - 1.0);
        let n = gauss(bits, saved) + nonc.sqrt();
        return chi2 + n * n;
    }
    let i = poisson(bits, nonc / 2.0);
    let out = chisquare(bits, saved, df + i.wrapping_mul(2) as f64);
    if nonc.is_nan() { f64::NAN } else { out }
}

/// F variate.
pub fn f<B: BitSource + ?Sized>(
    bits: &mut B,
    saved: &mut SavedGauss,
    dfnum: f64,
    dfden: f64,
) -> f64 {
    continuous::f_from(&mut Polar { bits, saved }, dfnum, dfden)
}

/// Noncentral F variate.
pub fn noncentral_f<B: BitSource + ?Sized>(
    bits: &mut B,
    saved: &mut SavedGauss,
    dfnum: f64,
    dfden: f64,
    nonc: f64,
) -> f64 {
    let t = noncentral_chisquare(bits, saved, dfnum, nonc) * dfden;
    t / (chisquare(bits, saved, dfden) * dfnum)
}

/// Wald (inverse Gaussian) variate.
pub fn wald<B: BitSource + ?Sized>(
    bits: &mut B,
    saved: &mut SavedGauss,
    mean: f64,
    scale: f64,
) -> f64 {
    let mu_2l = mean / (2.0 * scale);
    let y = gauss(bits, saved);
    let y = mean * y * y;
    let x = mean + mu_2l * (y - (4.0 * scale * y + y * y).sqrt());
    let u = bits.next_double();
    if u <= mean / (mean + x) { x } else { mean * mean / x }
}

/// Normal variate with mean `loc` and standard deviation `scale`.
pub fn normal<B: BitSource + ?Sized>(
    bits: &mut B,
    saved: &mut SavedGauss,
    loc: f64,
    scale: f64,
) -> f64 {
    loc + scale * gauss(bits, saved)
}

/// Log-normal variate; `mean` and `sigma` belong to the underlying normal.
pub fn lognormal<B: BitSource + ?Sized>(
    bits: &mut B,
    saved: &mut SavedGauss,
    mean: f64,
    sigma: f64,
) -> f64 {
    normal(bits, saved, mean, sigma).exp()
}

/// Student's t variate with `df` degrees of freedom.
pub fn standard_t<B: BitSource + ?Sized>(bits: &mut B, saved: &mut SavedGauss, df: f64) -> f64 {
    continuous::standard_t_from(&mut Polar { bits, saved }, df)
}

/// Standard Cauchy variate.
pub fn standard_cauchy<B: BitSource + ?Sized>(bits: &mut B, saved: &mut SavedGauss) -> f64 {
    let numerator = gauss(bits, saved);
    let denominator = gauss(bits, saved);
    numerator / denominator
}

/// Beta variate. `a` and `b` must be positive.
pub fn beta<B: BitSource + ?Sized>(bits: &mut B, saved: &mut SavedGauss, a: f64, b: f64) -> f64 {
    if !(a <= 1.0 && b <= 1.0) {
        let ga = standard_gamma(bits, saved, a);
        let gb = standard_gamma(bits, saved, b);
        return ga / (ga + gb);
    }
    // Johnk's algorithm.
    loop {
        let u = bits.next_double();
        let v = bits.next_double();
        let x = u.powf(1.0 / a);
        let y = v.powf(1.0 / b);
        if x + y <= 1.0 {
            if x + y > 0.0 {
                return x / (x + y);
            }
            // Both powers underflowed: scale by the larger one, in logarithms.
            let log_x = u.ln() / a;
            let log_y = v.ln() / b;
            let log_m = if log_x > log_y { log_x } else { log_y };
            let (log_x, log_y) = (log_x - log_m, log_y - log_m);
            return (log_x - (log_x.exp() + log_y.exp()).ln()).exp();
        }
    }
}

/// Von Mises variate on `[-pi, pi]`. A NaN `kappa` returns NaN without drawing.
pub fn vonmises<B: BitSource + ?Sized>(bits: &mut B, mu: f64, kappa: f64) -> f64 {
    continuous::vonmises_rejection(bits, mu, kappa)
}

/// Number of successes in `n` trials of probability `p`. Draws even if `n` or `p` is 0.
pub fn binomial<B: BitSource + ?Sized>(bits: &mut B, p: f64, n: i64, cache: &mut Binomial) -> i64 {
    draw::<true, B>(bits, p, n, cache)
}

/// One multinomial variate; see [`multinomial`](super::multinomial).
///
/// # Panics
/// If `out` and `pvals` differ in length.
pub fn multinomial<B: BitSource + ?Sized>(
    bits: &mut B,
    n: i64,
    out: &mut [i64],
    pvals: &[f64],
    cache: &mut Binomial,
) {
    multinomial_with(n, out, pvals, |p, n| binomial(bits, p, n, cache));
}

/// Number of failures before `n` successes of probability `p`.
pub fn negative_binomial<B: BitSource + ?Sized>(
    bits: &mut B,
    saved: &mut SavedGauss,
    n: f64,
    p: f64,
) -> i64 {
    let mean = gamma(bits, saved, n, (1.0 - p) / p);
    poisson(bits, mean)
}

/// Number of good items among `sample` drawn without replacement.
///
/// # Panics
/// If an argument is negative, `good + bad` overflows or `sample > good + bad`.
pub fn hypergeometric<B: BitSource + ?Sized>(
    bits: &mut B,
    good: i64,
    bad: i64,
    sample: i64,
) -> i64 {
    check_urn(good, bad, sample);
    match sample {
        0 => 0,
        1..=10 => hypergeometric_hyp(bits, good, bad, sample),
        _ => hypergeometric_hrua(bits, good, bad, sample),
    }
}

fn hypergeometric_hyp<B: BitSource + ?Sized>(
    bits: &mut B,
    good: i64,
    bad: i64,
    sample: i64,
) -> i64 {
    let d1 = bad + good - sample;
    let d2 = bad.min(good) as f64;
    let mut y = d2;
    let mut k = sample;
    while y > 0.0 {
        let u = bits.next_double();
        y -= (u + y / (d1 + k) as f64).floor();
        k -= 1;
        if k == 0 {
            break;
        }
    }
    let z = to_i64(d2 - y);
    if good > bad { sample - z } else { z }
}

fn hypergeometric_hrua<B: BitSource + ?Sized>(
    bits: &mut B,
    good: i64,
    bad: i64,
    sample: i64,
) -> i64 {
    let min_good_bad = good.min(bad);
    let max_good_bad = good.max(bad);
    let popsize = good + bad;
    let m = sample.min(popsize - sample);
    let d4 = min_good_bad as f64 / popsize as f64;
    let d5 = 1.0 - d4;
    let d6 = m as f64 * d4 + 0.5;
    let d7 = ((popsize - m) as f64 * sample as f64 * d4 * d5 / (popsize - 1) as f64 + 0.5).sqrt();
    let d8 = D1 * d7 + D2;
    let d9 = mode(m, min_good_bad, popsize);
    let log_weight = |z: i64| {
        loggam((z + 1) as f64)
            + loggam((min_good_bad - z + 1) as f64)
            + loggam((m - z + 1) as f64)
            // Unsigned, because the largest argument is 2**63.
            + loggam(((max_good_bad - m + z) as u64 + 1) as f64)
    };
    let d10 = log_weight(d9);
    let d11 = min(m.min(min_good_bad) as f64 + 1.0, (d6 + 16.0 * d7).floor());
    let mut z = loop {
        let x = bits.next_double();
        let y = bits.next_double();
        let w = d6 + d8 * (y - 0.5) / x;
        // Also rejects the NaN of 0 / 0, which C converts to an integer.
        if !(0.0..d11).contains(&w) {
            continue;
        }
        let z = to_i64(w.floor());
        let t = d10 - log_weight(z);
        if x * (4.0 - x) - 3.0 <= t {
            break z;
        }
        if x * (x - t) >= 1.0 {
            continue;
        }
        if 2.0 * x.ln() <= t {
            break z;
        }
    };
    if good > bad {
        z = m - z;
    }
    if m < sample {
        z = good - z;
    }
    z
}

/// Zipf variate with exponent `a > 1`. Does not end if `2**(a - 1)` overflows.
pub fn zipf<B: BitSource + ?Sized>(bits: &mut B, a: f64) -> i64 {
    zipf_with(bits, a, |u| 1.0 - u)
}

/// Number of trials up to the first success of probability `p`.
pub fn geometric<B: BitSource + ?Sized>(bits: &mut B, p: f64) -> i64 {
    if p >= 0.333333333333333333333333 {
        geometric_search(bits, p)
    } else {
        to_i64(((-bits.next_double()).ln_1p() / (1.0 - p).ln()).ceil())
    }
}

/// Logarithmic series variate.
pub fn logseries<B: BitSource + ?Sized>(bits: &mut B, p: f64) -> i64 {
    let r = (1.0 - p).ln();
    logseries_with(bits, p, |u| 1.0 - (r * u).exp())
}
