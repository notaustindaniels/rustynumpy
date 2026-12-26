//! The distributions behind `numpy.random.RandomState`.
//!
//! Ported from `numpy/random/src/legacy/legacy-distributions.c`. `RandomState`
//! guarantees its streams forever, so these are the algorithms of NumPy 1.16,
//! kept together with their known defects. Like the functions of
//! [`distributions`](crate::distributions), they do not check their parameters.

use crate::bitgen::BitGen;
use crate::cmath::{floor_to_int64, pow, to_int64};
use crate::distributions::{
    BinomialCache, binomial_btpe, binomial_inversion_search, multinomial_with,
    random_geometric_search, random_loggam, random_poisson, reduce_angle, vonmises_rejection,
    vonmises_s, zipf_accept,
};
use crate::hypergeometric::{D1, D2};

/// A bit generator together with the spare normal variate of the polar method
/// (`aug_bitgen_t`).
///
/// Functions that never use the spare variate take the bit generator alone, so
/// pass them `&mut aug.bit_generator`.
#[derive(Clone, Debug)]
pub struct AugBitGen<B: ?Sized> {
    /// Non-zero if `gauss` holds the next result of [`legacy_gauss`].
    pub has_gauss: i32,
    /// The spare variate, or zero.
    pub gauss: f64,
    /// The source of random bits.
    pub bit_generator: B,
}

impl<B> AugBitGen<B> {
    /// Wraps a bit generator, without a spare variate.
    pub fn new(bit_generator: B) -> AugBitGen<B> {
        AugBitGen {
            has_gauss: 0,
            gauss: 0.0,
            bit_generator,
        }
    }
}

impl<B: ?Sized> AugBitGen<B> {
    /// Drops the spare variate, as seeding does.
    pub fn reset_gauss(&mut self) {
        self.has_gauss = 0;
        self.gauss = 0.0;
    }
}

impl<B: BitGen + ?Sized> AugBitGen<B> {
    #[inline]
    fn next_f64(&mut self) -> f64 {
        self.bit_generator.next_f64()
    }
}

/// The standard normal distribution by the polar method, which produces two
/// variates at a time and keeps one of them.
pub fn legacy_gauss<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>) -> f64 {
    if aug.has_gauss != 0 {
        let gauss = aug.gauss;
        aug.reset_gauss();
        return gauss;
    }
    loop {
        let x1 = 2.0 * aug.next_f64() - 1.0;
        let x2 = 2.0 * aug.next_f64() - 1.0;
        let r2 = x1 * x1 + x2 * x2;
        if r2 < 1.0 && r2 != 0.0 {
            // A more efficient version of the Box-Muller approach.
            let f = (-2.0 * r2.ln() / r2).sqrt();
            // Keep for the next call.
            aug.gauss = f * x1;
            aug.has_gauss = 1;
            return f * x2;
        }
    }
}

/// The standard exponential distribution by inversion.
#[inline]
pub fn legacy_standard_exponential<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>) -> f64 {
    // -log(1 - U) since U is in [0, 1).
    -(1.0 - aug.next_f64()).ln()
}

/// The exponential distribution, `scale >= 0`.
pub fn legacy_exponential<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>, scale: f64) -> f64 {
    scale * legacy_standard_exponential(aug)
}

/// The standard gamma distribution, `shape >= 0`.
pub fn legacy_standard_gamma<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>, shape: f64) -> f64 {
    if shape == 1.0 {
        legacy_standard_exponential(aug)
    } else if shape == 0.0 {
        0.0
    } else if shape < 1.0 {
        loop {
            let u = aug.next_f64();
            let v = legacy_standard_exponential(aug);
            if u <= 1.0 - shape {
                let x = pow(u, 1.0 / shape);
                if x <= v {
                    return x;
                }
            } else {
                let y = -((1.0 - u) / shape).ln();
                let x = pow(1.0 - shape + shape * y, 1.0 / shape);
                if x <= v + y {
                    return x;
                }
            }
        }
    } else {
        let b = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * b).sqrt();
        loop {
            let mut x = legacy_gauss(aug);
            let mut v = 1.0 + c * x;
            while v <= 0.0 {
                x = legacy_gauss(aug);
                v = 1.0 + c * x;
            }
            v = v * v * v;
            let u = aug.next_f64();
            if u < 1.0 - 0.0331 * (x * x) * (x * x) {
                return b * v;
            }
            if u.ln() < 0.5 * x * x + b * (1.0 - v + v.ln()) {
                return b * v;
            }
        }
    }
}

/// The gamma distribution, `shape >= 0` and `scale >= 0`.
pub fn legacy_gamma<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>, shape: f64, scale: f64) -> f64 {
    scale * legacy_standard_gamma(aug, shape)
}

/// The Pareto II or Lomax distribution, `a > 0`.
pub fn legacy_pareto<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>, a: f64) -> f64 {
    (legacy_standard_exponential(aug) / a).exp() - 1.0
}

/// The Weibull distribution, `a >= 0`.
pub fn legacy_weibull<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>, a: f64) -> f64 {
    if a == 0.0 {
        return 0.0;
    }
    pow(legacy_standard_exponential(aug), 1.0 / a)
}

/// The power distribution on `[0, 1]`, `a > 0`.
pub fn legacy_power<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>, a: f64) -> f64 {
    pow(1.0 - (-legacy_standard_exponential(aug)).exp(), 1.0 / a)
}

/// The chi-square distribution, `df > 0`.
pub fn legacy_chisquare<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>, df: f64) -> f64 {
    2.0 * legacy_standard_gamma(aug, df / 2.0)
}

/// The Rayleigh distribution, `mode >= 0`.
pub fn legacy_rayleigh<B: BitGen + ?Sized>(bitgen: &mut B, mode: f64) -> f64 {
    mode * (-2.0 * (-bitgen.next_f64()).ln_1p()).sqrt()
}

/// The noncentral chi-square distribution, `df > 0` and `nonc >= 0`.
pub fn legacy_noncentral_chisquare<B: BitGen + ?Sized>(
    aug: &mut AugBitGen<B>,
    df: f64,
    nonc: f64,
) -> f64 {
    if nonc == 0.0 {
        return legacy_chisquare(aug, df);
    }
    if 1.0 < df {
        let chi2 = legacy_chisquare(aug, df - 1.0);
        let n = legacy_gauss(aug) + nonc.sqrt();
        chi2 + n * n
    } else {
        let i = random_poisson(&mut aug.bit_generator, nonc / 2.0);
        let out = legacy_chisquare(aug, df + i.wrapping_mul(2) as f64);
        // The NaN guard comes last to avoid changing the stream.
        if nonc.is_nan() { f64::NAN } else { out }
    }
}

/// The noncentral F distribution, `dfnum > 0`, `dfden > 0` and `nonc >= 0`.
pub fn legacy_noncentral_f<B: BitGen + ?Sized>(
    aug: &mut AugBitGen<B>,
    dfnum: f64,
    dfden: f64,
    nonc: f64,
) -> f64 {
    let t = legacy_noncentral_chisquare(aug, dfnum, nonc) * dfden;
    t / (legacy_chisquare(aug, dfden) * dfnum)
}

/// The Wald or inverse Gaussian distribution, `mean > 0` and `scale > 0`.
pub fn legacy_wald<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>, mean: f64, scale: f64) -> f64 {
    let mu_2l = mean / (2.0 * scale);
    let y = legacy_gauss(aug);
    let y = mean * y * y;
    let x = mean + mu_2l * (y - (4.0 * scale * y + y * y).sqrt());
    let u = aug.next_f64();
    if u <= mean / (mean + x) {
        x
    } else {
        mean * mean / x
    }
}

/// The normal distribution, `scale >= 0`.
pub fn legacy_normal<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>, loc: f64, scale: f64) -> f64 {
    loc + scale * legacy_gauss(aug)
}

/// The log-normal distribution, `sigma >= 0`.
pub fn legacy_lognormal<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>, mean: f64, sigma: f64) -> f64 {
    legacy_normal(aug, mean, sigma).exp()
}

/// Student's t distribution, `df > 0`.
pub fn legacy_standard_t<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>, df: f64) -> f64 {
    let num = legacy_gauss(aug);
    let denom = legacy_standard_gamma(aug, df / 2.0);
    (df / 2.0).sqrt() * num / denom.sqrt()
}

/// The standard Cauchy distribution.
pub fn legacy_standard_cauchy<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>) -> f64 {
    let numerator = legacy_gauss(aug);
    numerator / legacy_gauss(aug)
}

/// The beta distribution, `a > 0` and `b > 0`.
pub fn legacy_beta<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>, a: f64, b: f64) -> f64 {
    if a <= 1.0 && b <= 1.0 {
        // Johnk's algorithm.
        loop {
            let u = aug.next_f64();
            let v = aug.next_f64();
            let x = pow(u, 1.0 / a);
            let y = pow(v, 1.0 / b);
            if x + y <= 1.0 {
                if x + y > 0.0 {
                    return x / (x + y);
                }
                let log_x = u.ln() / a;
                let log_y = v.ln() / b;
                let log_m = if log_x > log_y { log_x } else { log_y };
                let log_x = log_x - log_m;
                let log_y = log_y - log_m;
                return (log_x - (log_x.exp() + log_y.exp()).ln()).exp();
            }
        }
    }
    let ga = legacy_standard_gamma(aug, a);
    let gb = legacy_standard_gamma(aug, b);
    ga / (ga + gb)
}

/// The F distribution, `dfnum > 0` and `dfden > 0`.
pub fn legacy_f<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>, dfnum: f64, dfden: f64) -> f64 {
    let numerator = legacy_chisquare(aug, dfnum) * dfden;
    numerator / (legacy_chisquare(aug, dfden) * dfnum)
}

/// The von Mises distribution on `[-pi, pi]`, `kappa >= 0`.
///
/// If `kappa` is so large that every proposal of the rejection method fails, for
/// some values from `6e15` and for all from `1.9e16`, the C function never
/// returns. This one returns `mu`, reduced to `[-pi, pi]`, to which the
/// distribution has collapsed by then.
pub fn legacy_vonmises<B: BitGen + ?Sized>(bitgen: &mut B, mu: f64, kappa: f64) -> f64 {
    if kappa.is_nan() {
        return f64::NAN;
    }
    if kappa < 1e-8 {
        return std::f64::consts::PI * (2.0 * bitgen.next_f64() - 1.0);
    }
    // With double precision rho is zero until 1.4e-8.
    let s = if kappa < 1e-5 {
        // Second order Taylor expansion around kappa = 0, precise until
        // relatively large kappas as the second order is 0.
        1.0 / kappa + kappa
    } else {
        vonmises_s(kappa)
    };
    if s == 1.0 || s.is_nan() {
        // Every proposal would be rejected.
        return reduce_angle(mu);
    }
    vonmises_rejection(bitgen, mu, kappa, s)
}

/// The binomial distribution, `n >= 0` and `0 <= p <= 1`.
///
/// `cache` speeds up a sequence of draws with the same parameters and never
/// changes a result; start with `BinomialCache::default()` and do not share it
/// with [`random_binomial`](crate::distributions::random_binomial).
pub fn legacy_random_binomial<B: BitGen + ?Sized>(
    bitgen: &mut B,
    p: f64,
    n: i64,
    cache: &mut BinomialCache,
) -> i64 {
    let mut draw = |p: f64| {
        if p * n as f64 <= 30.0 {
            if cache.is_stale(n, p) {
                let q = 1.0 - p;
                cache.prepare_inversion(n, p, q, (n as f64 * q.ln()).exp());
            }
            binomial_inversion_search(bitgen, n, p, cache)
        } else {
            binomial_btpe::<true, B>(bitgen, n, p, cache)
        }
    };
    if p <= 0.5 {
        draw(p)
    } else {
        n.wrapping_sub(draw(1.0 - p))
    }
}

/// The multinomial distribution, see
/// [`random_multinomial`](crate::distributions::random_multinomial).
pub fn legacy_random_multinomial<B: BitGen + ?Sized>(
    bitgen: &mut B,
    n: i64,
    mnix: &mut [i64],
    pix: &[f64],
    cache: &mut BinomialCache,
) {
    multinomial_with(n, mnix, pix, |p, n| {
        legacy_random_binomial(bitgen, p, n, cache)
    });
}

/// The negative binomial distribution, `n > 0` and `0 <= p <= 1`.
pub fn legacy_negative_binomial<B: BitGen + ?Sized>(aug: &mut AugBitGen<B>, n: f64, p: f64) -> i64 {
    let y = legacy_gamma(aug, n, (1.0 - p) / p);
    random_poisson(&mut aug.bit_generator, y)
}

/// The Poisson distribution, `0 <= lam <= POISSON_LAM_MAX`. The same algorithm
/// as [`random_poisson`].
pub fn legacy_random_poisson<B: BitGen + ?Sized>(bitgen: &mut B, lam: f64) -> i64 {
    random_poisson(bitgen, lam)
}

/// The inversion algorithm for small samples.
fn hypergeometric_hyp<B: BitGen + ?Sized>(bitgen: &mut B, good: i64, bad: i64, sample: i64) -> i64 {
    let d1 = bad.wrapping_add(good).wrapping_sub(sample);
    let d2 = bad.min(good) as f64;
    let mut y = d2;
    let mut k = sample;
    while y > 0.0 {
        let u = bitgen.next_f64();
        y -= floor_to_int64(u + y / d1.wrapping_add(k) as f64) as f64;
        k -= 1;
        if k == 0 {
            break;
        }
    }
    let z = to_int64(d2 - y);
    if good > bad { sample - z } else { z }
}

/// The ratio-of-uniforms method, algorithm HRUA.
fn hypergeometric_hrua<B: BitGen + ?Sized>(
    bitgen: &mut B,
    good: i64,
    bad: i64,
    sample: i64,
) -> i64 {
    // good + bad may be as large as the maximum. If one of the sums below
    // overflows then, the C function never returns; saturation avoids that.
    let loggam = |k: i64| random_loggam(k.saturating_add(1) as f64);

    let mingoodbad = good.min(bad);
    let maxgoodbad = good.max(bad);
    let popsize = good.wrapping_add(bad);
    let m = sample.min(popsize.wrapping_sub(sample));
    let d4 = mingoodbad as f64 / popsize as f64;
    let d5 = 1.0 - d4;
    let d6 = m as f64 * d4 + 0.5;
    let d7 = (popsize.wrapping_sub(m) as f64 * sample as f64 * d4 * d5
        / popsize.wrapping_sub(1) as f64
        + 0.5)
        .sqrt();
    let d8 = D1 * d7 + D2;
    let d9 = floor_to_int64(
        m.wrapping_add(1) as f64 * mingoodbad.wrapping_add(1) as f64
            / popsize.saturating_add(2) as f64,
    );
    let log_weight = |k: i64| {
        loggam(k)
            + loggam(mingoodbad.wrapping_sub(k))
            + loggam(m.wrapping_sub(k))
            + loggam(maxgoodbad.wrapping_sub(m).wrapping_add(k))
    };
    let d10 = log_weight(d9);
    // 16 for 16-decimal-digit precision in D1 and D2.
    let support = m.min(mingoodbad) as f64 + 1.0;
    let far_out = floor_to_int64(d6 + 16.0 * d7) as f64;
    let d11 = if support < far_out { support } else { far_out };

    let mut z = loop {
        let x = bitgen.next_f64();
        let y = bitgen.next_f64();
        let w = d6 + d8 * (y - 0.5) / x;

        // Fast rejection.
        if w < 0.0 || w >= d11 {
            continue;
        }
        let z = floor_to_int64(w);
        let t = d10 - log_weight(z);

        // Fast acceptance.
        if x * (4.0 - x) - 3.0 <= t {
            break z;
        }
        // Fast rejection.
        if x * (x - t) >= 1.0 {
            continue;
        }
        // log(0.0) is ok here, since it always accepts.
        if 2.0 * x.ln() <= t {
            break z;
        }
    };

    // This is a correction to HRUA* by Ivan Frohne in rv.py.
    if good > bad {
        z = m.wrapping_sub(z);
    }
    // Another fix from rv.py to allow sample to exceed popsize/2.
    if m < sample {
        z = good.wrapping_sub(z);
    }
    z
}

/// The hypergeometric distribution. The arguments must be non-negative and
/// `sample` must not exceed `good + bad`.
pub fn legacy_random_hypergeometric<B: BitGen + ?Sized>(
    bitgen: &mut B,
    good: i64,
    bad: i64,
    sample: i64,
) -> i64 {
    if sample > 10 {
        hypergeometric_hrua(bitgen, good, bad, sample)
    } else if sample > 0 {
        hypergeometric_hyp(bitgen, good, bad, sample)
    } else {
        0
    }
}

/// The logarithmic series distribution, `0 <= p < 1`.
pub fn legacy_logseries<B: BitGen + ?Sized>(bitgen: &mut B, p: f64) -> i64 {
    let r = (1.0 - p).ln();
    loop {
        let v = bitgen.next_f64();
        if v >= p {
            return 1;
        }
        let u = bitgen.next_f64();
        let q = 1.0 - (r * u).exp();
        if v <= q * q {
            let result = floor_to_int64(1.0 + v.ln() / q.ln());
            if result < 1 || v == 0.0 {
                continue;
            }
            return result;
        }
        return if v >= q { 1 } else { 2 };
    }
}

/// The Zipf distribution, `a > 1`, truncated to the range of `i64`.
///
/// Returns 1 if `a >= 1025`, like the corresponding function of `Generator`,
/// where the C function loops forever.
pub fn legacy_random_zipf<B: BitGen + ?Sized>(bitgen: &mut B, a: f64) -> i64 {
    legacy_random_zipf_up_to(bitgen, a, i64::MAX)
}

/// The Zipf distribution truncated to another range. In NumPy it is that of a C `long`.
pub fn legacy_random_zipf_up_to<B: BitGen + ?Sized>(bitgen: &mut B, a: f64, max: i64) -> i64 {
    let am1 = a - 1.0;
    let b = pow(2.0, am1);
    if b == f64::INFINITY {
        return 1;
    }
    loop {
        let u = 1.0 - bitgen.next_f64();
        let v = bitgen.next_f64();
        let x = pow(u, -1.0 / am1).floor();
        if let Some(x) = zipf_accept(x, v, am1, b, max) {
            return x;
        }
    }
}

/// The geometric distribution, `0 < p <= 1`.
pub fn legacy_random_geometric<B: BitGen + ?Sized>(bitgen: &mut B, p: f64) -> i64 {
    if p >= 0.333333333333333333333333 {
        random_geometric_search(bitgen, p)
    } else {
        to_int64(((-bitgen.next_f64()).ln_1p() / (1.0 - p).ln()).ceil())
    }
}
