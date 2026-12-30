//! The distributions behind `numpy.random.Generator`.
//!
//! Ported from `numpy/random/src/distributions/distributions.c`. The functions
//! keep their C names. They do not check their parameters; NumPy's Python layer
//! does so first, see the [`constraints`](crate::constraints) module. Outside
//! the documented domain they return meaningless values or, like the C code,
//! may not return at all.

use std::f64::consts::PI;
use std::hint::black_box;

use crate::bitgen::BitGen;
use crate::cmath::{floor_to_int64, mul_add, mul_add_f32, pow, powf, to_int64};
use crate::ziggurat::*;

// ---------------------------------------------------------------------------
// Uniform
// ---------------------------------------------------------------------------

/// A double, uniform on `[0, 1)`.
#[inline]
pub fn random_standard_uniform<B: BitGen + ?Sized>(bitgen: &mut B) -> f64 {
    bitgen.next_f64()
}

/// A float, uniform on `[0, 1)`, from 24 random bits.
#[inline]
pub fn random_standard_uniform_f<B: BitGen + ?Sized>(bitgen: &mut B) -> f32 {
    // The shifted value fits i32, whose conversion is a single instruction.
    (bitgen.next_u32() >> 8) as i32 as f32 * (1.0 / 16777216.0)
}

/// Fills `out` with [`random_standard_uniform`].
pub fn random_standard_uniform_fill<B: BitGen + ?Sized>(bitgen: &mut B, out: &mut [f64]) {
    for x in out {
        *x = bitgen.next_f64();
    }
}

/// Fills `out` with [`random_standard_uniform_f`].
pub fn random_standard_uniform_fill_f<B: BitGen + ?Sized>(bitgen: &mut B, out: &mut [f32]) {
    for x in out {
        *x = random_standard_uniform_f(bitgen);
    }
}

/// Uniform on `[lower, lower + range)`.
#[inline]
pub fn random_uniform<B: BitGen + ?Sized>(bitgen: &mut B, lower: f64, range: f64) -> f64 {
    lower + range * bitgen.next_f64()
}

/// A non-negative 64-bit integer from 63 random bits.
#[inline]
pub fn random_positive_int64<B: BitGen + ?Sized>(bitgen: &mut B) -> i64 {
    (bitgen.next_u64() >> 1) as i64
}

/// A non-negative 32-bit integer from 31 random bits.
#[inline]
pub fn random_positive_int32<B: BitGen + ?Sized>(bitgen: &mut B) -> i32 {
    (bitgen.next_u32() >> 1) as i32
}

/// A non-negative C `long`, taken to have 64 bits.
#[inline]
pub fn random_positive_int<B: BitGen + ?Sized>(bitgen: &mut B) -> i64 {
    random_positive_int64(bitgen)
}

/// A C `unsigned long`, taken to have 64 bits.
#[inline]
pub fn random_uint<B: BitGen + ?Sized>(bitgen: &mut B) -> u64 {
    bitgen.next_u64()
}

// ---------------------------------------------------------------------------
// Exponential
// ---------------------------------------------------------------------------

/// Decides the draws that fall outside the ziggurat's layers proper.
#[cold]
#[inline(never)]
fn standard_exponential_unlikely<B: BitGen + ?Sized>(
    bitgen: &mut B,
    idx: usize,
    x: f64,
) -> Option<f64> {
    if idx == 0 {
        // 1.0 - U avoids log(0.0), see GH 13361.
        return Some(ZIGGURAT_EXP_R - (-bitgen.next_f64()).ln_1p());
    }
    let y = (FE_DOUBLE[idx - 1] - FE_DOUBLE[idx]) * bitgen.next_f64() + FE_DOUBLE[idx];
    (y < (-x).exp()).then_some(x)
}

/// The standard exponential distribution, by the ziggurat method.
#[inline]
pub fn random_standard_exponential<B: BitGen + ?Sized>(bitgen: &mut B) -> f64 {
    loop {
        let r = bitgen.next_u64() >> 3;
        let idx = r as u8 as usize;
        let ri = r >> 8;
        let x = ri as i64 as f64 * WE_DOUBLE[idx];
        if ri < KE_DOUBLE[idx] {
            return x; // 98.9% of the time we return here at the first try.
        }
        if let Some(x) = standard_exponential_unlikely(bitgen, idx, x) {
            return x;
        }
    }
}

/// Fills `out` with [`random_standard_exponential`].
pub fn random_standard_exponential_fill<B: BitGen + ?Sized>(bitgen: &mut B, out: &mut [f64]) {
    for x in out {
        *x = random_standard_exponential(bitgen);
    }
}

#[cold]
#[inline(never)]
fn standard_exponential_unlikely_f<B: BitGen + ?Sized>(
    bitgen: &mut B,
    idx: usize,
    x: f32,
) -> Option<f32> {
    if idx == 0 {
        return Some(ZIGGURAT_EXP_R_F - (-random_standard_uniform_f(bitgen)).ln_1p());
    }
    let y = (FE_FLOAT[idx - 1] - FE_FLOAT[idx]) * random_standard_uniform_f(bitgen) + FE_FLOAT[idx];
    (y < (-x).exp()).then_some(x)
}

/// The standard exponential distribution in single precision, by the ziggurat
/// method.
#[inline]
pub fn random_standard_exponential_f<B: BitGen + ?Sized>(bitgen: &mut B) -> f32 {
    loop {
        let r = bitgen.next_u32() >> 1;
        let idx = r as u8 as usize;
        let ri = r >> 8;
        let x = ri as i32 as f32 * WE_FLOAT[idx];
        if ri < KE_FLOAT[idx] {
            return x;
        }
        if let Some(x) = standard_exponential_unlikely_f(bitgen, idx, x) {
            return x;
        }
    }
}

/// Fills `out` with [`random_standard_exponential_f`].
pub fn random_standard_exponential_fill_f<B: BitGen + ?Sized>(bitgen: &mut B, out: &mut [f32]) {
    for x in out {
        *x = random_standard_exponential_f(bitgen);
    }
}

/// Fills `out` with standard exponentials by inversion.
pub fn random_standard_exponential_inv_fill<B: BitGen + ?Sized>(bitgen: &mut B, out: &mut [f64]) {
    for x in out {
        *x = -(-bitgen.next_f64()).ln_1p();
    }
}

/// Fills `out` with single precision standard exponentials by inversion.
pub fn random_standard_exponential_inv_fill_f<B: BitGen + ?Sized>(bitgen: &mut B, out: &mut [f32]) {
    for x in out {
        // NumPy calls the double precision log1p here.
        *x = -(-random_standard_uniform_f(bitgen) as f64).ln_1p() as f32;
    }
}

/// The exponential distribution, `scale >= 0`.
#[inline]
pub fn random_exponential<B: BitGen + ?Sized>(bitgen: &mut B, scale: f64) -> f64 {
    scale * random_standard_exponential(bitgen)
}

// ---------------------------------------------------------------------------
// Normal
// ---------------------------------------------------------------------------

/// Decides the draws that fall outside the ziggurat's layers proper.
#[cold]
#[inline(never)]
fn standard_normal_unlikely<B: BitGen + ?Sized>(
    bitgen: &mut B,
    idx: usize,
    rabs: u64,
    x: f64,
) -> Option<f64> {
    if idx == 0 {
        loop {
            // 1.0 - U avoids log(0.0), see GH 13361.
            let xx = -ZIGGURAT_NOR_INV_R * (-bitgen.next_f64()).ln_1p();
            let yy = -(-bitgen.next_f64()).ln_1p();
            if yy + yy > xx * xx {
                return Some(if (rabs >> 8) & 1 != 0 {
                    -(ZIGGURAT_NOR_R + xx)
                } else {
                    ZIGGURAT_NOR_R + xx
                });
            }
        }
    }
    let y = (FI_DOUBLE[idx - 1] - FI_DOUBLE[idx]) * bitgen.next_f64() + FI_DOUBLE[idx];
    (y < (-0.5 * x * x).exp()).then_some(x)
}

/// The standard normal distribution, by the ziggurat method.
#[inline]
pub fn random_standard_normal<B: BitGen + ?Sized>(bitgen: &mut B) -> f64 {
    loop {
        // From the low end: 8 bits for the layer, the sign, 52 bits for x.
        let r = bitgen.next_u64();
        let idx = r as u8 as usize;
        let rabs = (r >> 9) & 0x000fffffffffffff;
        let x = rabs as i64 as f64 * WI_DOUBLE[idx];
        let x = f64::from_bits(x.to_bits() ^ (r & 0x100) << 55);
        if rabs < KI_DOUBLE[idx] {
            return x; // 99.3% of the time we return here.
        }
        if let Some(x) = standard_normal_unlikely(bitgen, idx, rabs, x) {
            return x;
        }
    }
}

/// Fills `out` with [`random_standard_normal`].
pub fn random_standard_normal_fill<B: BitGen + ?Sized>(bitgen: &mut B, out: &mut [f64]) {
    for x in out {
        *x = random_standard_normal(bitgen);
    }
}

#[cold]
#[inline(never)]
fn standard_normal_unlikely_f<B: BitGen + ?Sized>(
    bitgen: &mut B,
    idx: usize,
    rabs: u32,
    x: f32,
) -> Option<f32> {
    if idx == 0 {
        loop {
            let xx = -ZIGGURAT_NOR_INV_R_F * (-random_standard_uniform_f(bitgen)).ln_1p();
            let yy = -(-random_standard_uniform_f(bitgen)).ln_1p();
            if yy + yy > xx * xx {
                return Some(if (rabs >> 8) & 1 != 0 {
                    -(ZIGGURAT_NOR_R_F + xx)
                } else {
                    ZIGGURAT_NOR_R_F + xx
                });
            }
        }
    }
    let y = (FI_FLOAT[idx - 1] - FI_FLOAT[idx]) * random_standard_uniform_f(bitgen) + FI_FLOAT[idx];
    // The right-hand side is evaluated in double precision in C, too.
    let x64 = x as f64;
    ((y as f64) < (-0.5 * x64 * x64).exp()).then_some(x)
}

/// The standard normal distribution in single precision, by the ziggurat
/// method.
#[inline]
pub fn random_standard_normal_f<B: BitGen + ?Sized>(bitgen: &mut B) -> f32 {
    loop {
        // From the low end: 8 bits for the layer, the sign, 23 bits for x.
        let r = bitgen.next_u32();
        let idx = r as u8 as usize;
        let rabs = r >> 9;
        let x = rabs as i32 as f32 * WI_FLOAT[idx];
        let x = f32::from_bits(x.to_bits() ^ (r & 0x100) << 23);
        if rabs < KI_FLOAT[idx] {
            return x;
        }
        if let Some(x) = standard_normal_unlikely_f(bitgen, idx, rabs, x) {
            return x;
        }
    }
}

/// Fills `out` with [`random_standard_normal_f`].
pub fn random_standard_normal_fill_f<B: BitGen + ?Sized>(bitgen: &mut B, out: &mut [f32]) {
    for x in out {
        *x = random_standard_normal_f(bitgen);
    }
}

/// The normal distribution, `scale >= 0`.
#[inline]
pub fn random_normal<B: BitGen + ?Sized>(bitgen: &mut B, loc: f64, scale: f64) -> f64 {
    mul_add(scale, random_standard_normal(bitgen), loc)
}

/// The log-normal distribution, `sigma >= 0`.
#[inline]
pub fn random_lognormal<B: BitGen + ?Sized>(bitgen: &mut B, mean: f64, sigma: f64) -> f64 {
    random_normal(bitgen, mean, sigma).exp()
}

/// The standard Cauchy distribution.
#[inline]
pub fn random_standard_cauchy<B: BitGen + ?Sized>(bitgen: &mut B) -> f64 {
    let numerator = random_standard_normal(bitgen);
    let denominator = random_standard_normal(bitgen);
    numerator / denominator
}

// ---------------------------------------------------------------------------
// Gamma and its relatives
// ---------------------------------------------------------------------------

/// The standard gamma distribution, `shape >= 0`. Uses the method of Marsaglia
/// and Tsang for `shape > 1`.
pub fn random_standard_gamma<B: BitGen + ?Sized>(bitgen: &mut B, shape: f64) -> f64 {
    if shape == 1.0 {
        random_standard_exponential(bitgen)
    } else if shape == 0.0 {
        0.0
    } else if shape < 1.0 {
        loop {
            let u = bitgen.next_f64();
            let v = random_standard_exponential(bitgen);
            if u <= 1.0 - shape {
                let x = pow(u, 1.0 / shape);
                if x <= v {
                    return x;
                }
            } else {
                let y = -((1.0 - u) / shape).ln();
                let x = pow(mul_add(shape, y, 1.0 - shape), 1.0 / shape);
                if x <= v + y {
                    return x;
                }
            }
        }
    } else {
        let b = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * b).sqrt();
        loop {
            let mut x = random_standard_normal(bitgen);
            let mut v = mul_add(c, x, 1.0);
            while v <= 0.0 {
                x = random_standard_normal(bitgen);
                v = mul_add(c, x, 1.0);
            }
            v = v * v * v;
            let u = bitgen.next_f64();
            if u < mul_add(-0.0331 * (x * x), x * x, 1.0) {
                return b * v;
            }
            // log(0.0) is fine here.
            if u.ln() < mul_add(b, 1.0 - v + v.ln(), 0.5 * x * x) {
                return b * v;
            }
        }
    }
}

/// The standard gamma distribution in single precision, `shape >= 0`.
pub fn random_standard_gamma_f<B: BitGen + ?Sized>(bitgen: &mut B, shape: f32) -> f32 {
    if shape == 1.0 {
        random_standard_exponential_f(bitgen)
    } else if shape == 0.0 {
        0.0
    } else if shape < 1.0 {
        loop {
            let u = random_standard_uniform_f(bitgen);
            let v = random_standard_exponential_f(bitgen);
            if u <= 1.0 - shape {
                let x = powf(u, 1.0 / shape);
                if x <= v {
                    return x;
                }
            } else {
                let y = -((1.0 - u) / shape).ln();
                let x = powf(mul_add_f32(shape, y, 1.0 - shape), 1.0 / shape);
                if x <= v + y {
                    return x;
                }
            }
        }
    } else {
        let b = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * b).sqrt();
        loop {
            let mut x = random_standard_normal_f(bitgen);
            let mut v = mul_add_f32(c, x, 1.0);
            while v <= 0.0 {
                x = random_standard_normal_f(bitgen);
                v = mul_add_f32(c, x, 1.0);
            }
            v = v * v * v;
            let u = random_standard_uniform_f(bitgen);
            if u < mul_add_f32(-0.0331 * (x * x), x * x, 1.0) {
                return b * v;
            }
            if u.ln() < mul_add_f32(b, 1.0 - v + v.ln(), 0.5 * x * x) {
                return b * v;
            }
        }
    }
}

/// The gamma distribution, `shape >= 0` and `scale >= 0`.
#[inline]
pub fn random_gamma<B: BitGen + ?Sized>(bitgen: &mut B, shape: f64, scale: f64) -> f64 {
    scale * random_standard_gamma(bitgen, shape)
}

/// The gamma distribution in single precision, `shape >= 0` and `scale >= 0`.
#[inline]
pub fn random_gamma_f<B: BitGen + ?Sized>(bitgen: &mut B, shape: f32, scale: f32) -> f32 {
    scale * random_standard_gamma_f(bitgen, shape)
}

const BETA_TINY_THRESHOLD: f64 = 3e-103;

/// The beta distribution, `a > 0` and `b > 0`.
pub fn random_beta<B: BitGen + ?Sized>(bitgen: &mut B, a: f64, b: f64) -> f64 {
    if a <= 1.0 && b <= 1.0 {
        if a < BETA_TINY_THRESHOLD && b < BETA_TINY_THRESHOLD {
            // When a and b are this small, the probability that the sample
            // would be a double other than 0 or 1 is less than approximately
            // 1e-100. So the proportion a/(a + b) and a single uniform decide.
            let u = bitgen.next_f64();
            return if (a + b) * u < a { 1.0 } else { 0.0 };
        }
        // Johnk's algorithm.
        loop {
            let u = bitgen.next_f64();
            let v = bitgen.next_f64();
            let x = pow(u, 1.0 / a);
            let y = pow(v, 1.0 / b);
            let xpy = x + y;
            // Reject if both u and v are 0.0, which is approx 1 in 10^106.
            if xpy <= 1.0 && u + v > 0.0 {
                if x > 0.0 && y > 0.0 {
                    return x / xpy;
                }
                // x or y underflowed to 0. Compute x/(x + y) with logarithms
                // as far as possible to avoid that.
                let delta = u.ln() / a - v.ln() / b;
                return if delta > 0.0 {
                    (-(-delta).exp().ln_1p()).exp()
                } else {
                    (delta - delta.exp().ln_1p()).exp()
                };
            }
        }
    }
    let ga = random_standard_gamma(bitgen, a);
    let gb = random_standard_gamma(bitgen, b);
    ga / (ga + gb)
}

/// The chi-square distribution, `df > 0`.
#[inline]
pub fn random_chisquare<B: BitGen + ?Sized>(bitgen: &mut B, df: f64) -> f64 {
    2.0 * random_standard_gamma(bitgen, df / 2.0)
}

/// The F distribution, `dfnum > 0` and `dfden > 0`.
pub fn random_f<B: BitGen + ?Sized>(bitgen: &mut B, dfnum: f64, dfden: f64) -> f64 {
    let numerator = random_chisquare(bitgen, dfnum) * dfden;
    let denominator = random_chisquare(bitgen, dfden) * dfnum;
    numerator / denominator
}

/// Student's t distribution, `df > 0`.
pub fn random_standard_t<B: BitGen + ?Sized>(bitgen: &mut B, df: f64) -> f64 {
    let num = random_standard_normal(bitgen);
    let denom = random_standard_gamma(bitgen, df / 2.0);
    (df / 2.0).sqrt() * num / denom.sqrt()
}

/// The noncentral chi-square distribution, `df > 0` and `nonc >= 0`.
pub fn random_noncentral_chisquare<B: BitGen + ?Sized>(bitgen: &mut B, df: f64, nonc: f64) -> f64 {
    if nonc.is_nan() {
        return f64::NAN;
    }
    if nonc == 0.0 {
        return random_chisquare(bitgen, df);
    }
    if 1.0 < df {
        let chi2 = random_chisquare(bitgen, df - 1.0);
        let n = random_standard_normal(bitgen) + nonc.sqrt();
        mul_add(n, n, chi2)
    } else {
        let i = random_poisson(bitgen, nonc / 2.0);
        random_chisquare(bitgen, df + i.wrapping_mul(2) as f64)
    }
}

/// The noncentral F distribution, `dfnum > 0`, `dfden > 0` and `nonc >= 0`.
pub fn random_noncentral_f<B: BitGen + ?Sized>(
    bitgen: &mut B,
    dfnum: f64,
    dfden: f64,
    nonc: f64,
) -> f64 {
    let t = random_noncentral_chisquare(bitgen, dfnum, nonc) * dfden;
    t / (random_chisquare(bitgen, dfden) * dfnum)
}

// ---------------------------------------------------------------------------
// Other continuous distributions
// ---------------------------------------------------------------------------

/// The Pareto II or Lomax distribution, `a > 0`.
#[inline]
pub fn random_pareto<B: BitGen + ?Sized>(bitgen: &mut B, a: f64) -> f64 {
    (random_standard_exponential(bitgen) / a).exp_m1()
}

/// The Weibull distribution, `a >= 0`.
#[inline]
pub fn random_weibull<B: BitGen + ?Sized>(bitgen: &mut B, a: f64) -> f64 {
    if a == 0.0 {
        return 0.0;
    }
    pow(random_standard_exponential(bitgen), 1.0 / a)
}

/// The power distribution on `[0, 1]`, `a > 0`.
#[inline]
pub fn random_power<B: BitGen + ?Sized>(bitgen: &mut B, a: f64) -> f64 {
    pow(-(-random_standard_exponential(bitgen)).exp_m1(), 1.0 / a)
}

/// The Laplace distribution, `scale >= 0`.
pub fn random_laplace<B: BitGen + ?Sized>(bitgen: &mut B, loc: f64, scale: f64) -> f64 {
    loop {
        let u = bitgen.next_f64();
        if u >= 0.5 {
            return mul_add(-scale, (2.0 - u - u).ln(), loc);
        } else if u > 0.0 {
            return mul_add(scale, (u + u).ln(), loc);
        }
        // Reject u == 0.0 and get the next value.
    }
}

/// The Gumbel distribution, `scale >= 0`.
pub fn random_gumbel<B: BitGen + ?Sized>(bitgen: &mut B, loc: f64, scale: f64) -> f64 {
    loop {
        let u = 1.0 - bitgen.next_f64();
        if u < 1.0 {
            return mul_add(-scale, (-u.ln()).ln(), loc);
        }
        // Reject u == 1.0 and get the next value.
    }
}

/// The logistic distribution, `scale >= 0`.
pub fn random_logistic<B: BitGen + ?Sized>(bitgen: &mut B, loc: f64, scale: f64) -> f64 {
    loop {
        let u = bitgen.next_f64();
        if u > 0.0 {
            return mul_add(scale, (u / (1.0 - u)).ln(), loc);
        }
        // Reject u == 0.0 and get the next value.
    }
}

/// The Rayleigh distribution, `mode >= 0`.
#[inline]
pub fn random_rayleigh<B: BitGen + ?Sized>(bitgen: &mut B, mode: f64) -> f64 {
    mode * (2.0 * random_standard_exponential(bitgen)).sqrt()
}

/// The Wald or inverse Gaussian distribution, `mean > 0` and `scale > 0`.
pub fn random_wald<B: BitGen + ?Sized>(bitgen: &mut B, mean: f64, scale: f64) -> f64 {
    let y = random_standard_normal(bitgen);
    let y = mean * y * y;
    let d = 1.0 + (1.0 + 4.0 * scale / y).sqrt();
    let x = mean * (1.0 - 2.0 / d);
    let u = bitgen.next_f64();
    if u <= mean / (mean + x) {
        x
    } else {
        mean * mean / x
    }
}

/// The rejection loop shared by [`random_vonmises`] and its legacy version,
/// followed by the reduction of the angle to `[-pi, pi]`.
pub(crate) fn vonmises_rejection<B: BitGen + ?Sized>(
    bitgen: &mut B,
    mu: f64,
    kappa: f64,
    s: f64,
) -> f64 {
    let w = loop {
        let u = bitgen.next_f64();
        let z = (PI * u).cos();
        let w = mul_add(s, z, 1.0) / (s + z);
        let y = kappa * (s - w);
        let v = bitgen.next_f64();
        // v == 0.0 is ok here since y >= 0 always leads to accept, while y < 0
        // always rejects.
        if y * (2.0 - y) - v >= 0.0 || (y / v).ln() + 1.0 - y >= 0.0 {
            break w;
        }
    };
    let u = bitgen.next_f64();
    let mut result = w.acos();
    if u < 0.5 {
        result = -result;
    }
    reduce_angle(result + mu)
}

/// Reduces an angle to `[-pi, pi]`.
pub(crate) fn reduce_angle(angle: f64) -> f64 {
    let reduced = (angle.abs() + PI) % (2.0 * PI) - PI;
    if angle < 0.0 { -reduced } else { reduced }
}

/// The parameter `s` of the von Mises rejection method for `1e-5 <= kappa`.
pub(crate) fn vonmises_s(kappa: f64) -> f64 {
    let r = 1.0 + mul_add(4.0 * kappa, kappa, 1.0).sqrt();
    let rho = (r - (2.0 * r).sqrt()) / (2.0 * kappa);
    mul_add(rho, rho, 1.0) / (2.0 * rho)
}

/// The von Mises distribution on `[-pi, pi]`, `kappa >= 0`.
pub fn random_vonmises<B: BitGen + ?Sized>(bitgen: &mut B, mu: f64, kappa: f64) -> f64 {
    if kappa.is_nan() {
        return f64::NAN;
    }
    if kappa < 1e-8 {
        // Use a uniform for very small values of kappa.
        return PI * (2.0 * bitgen.next_f64() - 1.0);
    }
    // With double precision rho is zero until 1.4e-8.
    let s = if kappa < 1e-5 {
        // Second order Taylor expansion around kappa = 0, precise until
        // relatively large kappas as the second order is 0.
        1.0 / kappa + kappa
    } else if kappa <= 1e6 {
        vonmises_s(kappa)
    } else {
        // Fall back to a wrapped normal distribution for kappa > 1e6.
        let mut result = mul_add((1.0 / kappa).sqrt(), random_standard_normal(bitgen), mu);
        if result < -PI {
            result += 2.0 * PI;
        }
        if result > PI {
            result -= 2.0 * PI;
        }
        return result;
    };
    vonmises_rejection(bitgen, mu, kappa, s)
}

/// The triangular distribution, `left <= mode <= right` and `left != right`.
pub fn random_triangular<B: BitGen + ?Sized>(
    bitgen: &mut B,
    left: f64,
    mode: f64,
    right: f64,
) -> f64 {
    let base = right - left;
    let leftbase = mode - left;
    let ratio = leftbase / base;
    let leftprod = leftbase * base;
    let rightprod = (right - mode) * base;

    let u = bitgen.next_f64();
    if u <= ratio {
        left + (u * leftprod).sqrt()
    } else {
        right - ((1.0 - u) * rightprod).sqrt()
    }
}

// ---------------------------------------------------------------------------
// Poisson and negative binomial
// ---------------------------------------------------------------------------

/// The logarithm of the gamma function for `x > 0`.
///
/// The algorithm comes from SPECFUN by Shanjie Zhang and Jianming Jin and their
/// book "Computation of Special Functions", 1996, John Wiley & Sons, Inc. For
/// `log(k!)` of an integer prefer [`logfactorial`](crate::logfactorial).
pub fn random_loggam(x: f64) -> f64 {
    const A: [f64; 10] = [
        8.333333333333333e-02,
        -2.777777777777778e-03,
        7.936507936507937e-04,
        -5.952380952380952e-04,
        8.417508417508418e-04,
        -1.917526917526918e-03,
        6.410256410256410e-03,
        -2.955065359477124e-02,
        1.796443723688307e-01,
        -1.39243221690590e+00,
    ];
    /// `log(2 * pi)`
    const LG2PI: f64 = 1.8378770664093453e+00;

    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    let n = if x < 7.0 { to_int64(7.0 - x) } else { 0 };
    let mut x0 = x + n as f64;
    let x2 = (1.0 / x0) * (1.0 / x0);
    let mut gl0 = A[9];
    for &a in A[..9].iter().rev() {
        gl0 *= x2;
        gl0 += a;
    }
    let mut gl = mul_add(x0 - 0.5, x0.ln(), gl0 / x0 + 0.5 * LG2PI) - x0;
    for _ in 0..n {
        gl -= (x0 - 1.0).ln();
        x0 -= 1.0;
    }
    gl
}

fn random_poisson_mult<B: BitGen + ?Sized>(bitgen: &mut B, lam: f64) -> i64 {
    let enlam = (-lam).exp();
    let mut x = 0;
    let mut prod = 1.0;
    loop {
        prod *= bitgen.next_f64();
        if prod > enlam {
            x += 1;
        } else {
            return x;
        }
    }
}

/// The transformed rejection method for generating Poisson random variables:
/// W. Hoermann, Insurance: Mathematics and Economics 12, 39-45 (1993).
fn random_poisson_ptrs<B: BitGen + ?Sized>(bitgen: &mut B, lam: f64) -> i64 {
    let slam = lam.sqrt();
    let loglam = lam.ln();
    let b = 0.931 + 2.53 * slam;
    let a = -0.059 + 0.02483 * b;
    let invalpha = 1.1239 + 1.1328 / (b - 3.4);
    let vr = 0.9277 - 3.6224 / (b - 2.0);

    loop {
        let u = bitgen.next_f64() - 0.5;
        let v = bitgen.next_f64();
        let us = 0.5 - u.abs();
        let k = floor_to_int64((2.0 * a / us + b) * u + lam + 0.43);
        if us >= 0.07 && v <= vr {
            return k;
        }
        if k < 0 || (us < 0.013 && v > us) {
            continue;
        }
        // Most draws return above. Without `black_box`, the compiler moves this
        // logarithm out of the loop and computes it for all of them.
        let log_invalpha = black_box(invalpha).ln();
        // log(v) == log(0.0) is ok here. If u == 0.0 so that us == 0.0, log is
        // ok since it always returns.
        if (v.ln() + log_invalpha - (a / (us * us) + b).ln())
            <= (-lam + k as f64 * loglam - random_loggam(k as f64 + 1.0))
        {
            return k;
        }
    }
}

/// The Poisson distribution, `0 <= lam <= POISSON_LAM_MAX`.
pub fn random_poisson<B: BitGen + ?Sized>(bitgen: &mut B, lam: f64) -> i64 {
    if lam >= 10.0 {
        random_poisson_ptrs(bitgen, lam)
    } else if lam == 0.0 {
        0
    } else {
        random_poisson_mult(bitgen, lam)
    }
}

/// The negative binomial distribution, `n > 0` and `0 < p <= 1`.
pub fn random_negative_binomial<B: BitGen + ?Sized>(bitgen: &mut B, n: f64, p: f64) -> i64 {
    let y = random_gamma(bitgen, n, (1.0 - p) / p);
    random_poisson(bitgen, y)
}

// ---------------------------------------------------------------------------
// Binomial and multinomial
// ---------------------------------------------------------------------------

/// Set-up work of [`random_binomial`] kept for the next call with the same
/// parameters.
///
/// The layout is that of C's `binomial_t`, and every bit pattern is valid. A
/// value must not be shared between [`random_binomial`] and its legacy version,
/// which cache different numbers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BinomialCache {
    pub(crate) has_binomial: i32,
    pub(crate) psave: f64,
    pub(crate) nsave: i64,
    pub(crate) r: f64,
    pub(crate) q: f64,
    pub(crate) fm: f64,
    pub(crate) m: i64,
    pub(crate) p1: f64,
    pub(crate) xm: f64,
    pub(crate) xl: f64,
    pub(crate) xr: f64,
    pub(crate) c: f64,
    pub(crate) laml: f64,
    pub(crate) lamr: f64,
    pub(crate) p2: f64,
    pub(crate) p3: f64,
    pub(crate) p4: f64,
}

impl BinomialCache {
    /// Whether the cache was filled for other parameters or not at all.
    pub(crate) fn is_stale(&self, n: i64, p: f64) -> bool {
        self.has_binomial == 0 || self.nsave != n || self.psave != p
    }

    /// Set-up of the BTPE algorithm.
    fn prepare_btpe(&mut self, n: i64, p: f64) {
        let nf = n as f64;
        self.nsave = n;
        self.psave = p;
        self.has_binomial = 1;
        self.r = if p < 1.0 - p { p } else { 1.0 - p };
        self.q = 1.0 - self.r;
        self.fm = nf * self.r + self.r;
        self.m = floor_to_int64(self.fm);
        self.p1 = (2.195 * (nf * self.r * self.q).sqrt() - 4.6 * self.q).floor() + 0.5;
        self.xm = self.m as f64 + 0.5;
        self.xl = self.xm - self.p1;
        self.xr = self.xm + self.p1;
        self.c = 0.134 + 20.5 / (15.3 + self.m as f64);
        let a = (self.fm - self.xl) / (self.fm - self.xl * self.r);
        self.laml = a * (1.0 + a / 2.0);
        let a = (self.xr - self.fm) / (self.xr * self.q);
        self.lamr = a * (1.0 + a / 2.0);
        self.p2 = self.p1 * (1.0 + 2.0 * self.c);
        self.p3 = self.p2 + self.c / self.laml;
        self.p4 = self.p3 + self.c / self.lamr;
    }

    /// Set-up of the inversion algorithm, given `exp(n * log(1 - p))`.
    pub(crate) fn prepare_inversion(&mut self, n: i64, p: f64, q: f64, qn: f64) {
        let nf = n as f64;
        self.nsave = n;
        self.psave = p;
        self.has_binomial = 1;
        self.q = q;
        self.r = qn;
        self.c = nf * p;
        let bound = self.c + 10.0 * (self.c * q + 1.0).sqrt();
        self.m = to_int64(if nf < bound { nf } else { bound });
    }
}

/// Error term of Stirling's approximation in the final test of BTPE.
#[inline]
fn btpe_stirling(first: f64, x: f64) -> f64 {
    let x2 = x * x;
    (first - (462.0 - (132.0 - (99.0 - 140.0 / x2) / x2) / x2) / x2) / x / 166320.0
}

/// The BTPE algorithm of Kachitvichyanukul and Schmeiser, "Binomial Random
/// Variate Generation", Communications of the ACM 31 (1988).
///
/// `LEGACY` selects the version preserved for `RandomState`, which adds the last
/// two terms of the Stirling approximation, as the paper does by mistake, and
/// uses a different constant.
pub(crate) fn binomial_btpe<const LEGACY: bool, B: BitGen + ?Sized>(
    bitgen: &mut B,
    n: i64,
    p: f64,
    cache: &mut BinomialCache,
) -> i64 {
    if cache.is_stale(n, p) {
        cache.prepare_btpe(n, p);
    }
    let &mut BinomialCache {
        r,
        q,
        m,
        p1,
        xm,
        xl,
        xr,
        c,
        laml,
        lamr,
        p2,
        p3,
        p4,
        ..
    } = cache;
    let nf = n as f64;
    let mf = m as f64;
    let nrq = nf * r * q;

    let y = loop {
        let u = bitgen.next_f64() * p4;
        let mut v = bitgen.next_f64();
        let y;
        if u <= p1 {
            // The triangle.
            break floor_to_int64(xm - p1 * v + u);
        } else if u <= p2 {
            // The parallelograms.
            let x = xl + (u - p1) / c;
            v = v * c + 1.0 - (mf - x + 0.5).abs() / p1;
            if v > 1.0 {
                continue;
            }
            y = floor_to_int64(x);
        } else if u <= p3 {
            // The left tail.
            y = floor_to_int64(xl + v.ln() / laml);
            // Reject if v == 0.0 since the previous cast is undefined.
            if y < 0 || v == 0.0 {
                continue;
            }
            v = v * (u - p2) * laml;
        } else {
            // The right tail.
            y = floor_to_int64(xr - v.ln() / lamr);
            if y > n || v == 0.0 {
                continue;
            }
            v = v * (u - p3) * lamr;
        }

        let k = y.wrapping_sub(m).wrapping_abs();
        let kf = k as f64;
        if !(k > 20 && kf < nrq / 2.0 - 1.0) {
            // Evaluate the ratio of densities recursively.
            let s = r / q;
            let a = s * n.wrapping_add(1) as f64;
            let mut f = 1.0;
            if m < y {
                for i in m + 1..=y {
                    f *= a / i as f64 - s;
                }
            } else if m > y {
                for i in y + 1..=m {
                    f /= a / i as f64 - s;
                }
            }
            if v > f {
                continue;
            }
            break y;
        }

        // Squeeze the ratio.
        let rho = (kf / nrq) * ((kf * (kf / 3.0 + 0.625) + 0.16666666666666666) / nrq + 0.5);
        let t = k.wrapping_neg().wrapping_mul(k) as f64 / (2.0 * nrq);
        // log(0.0) is ok here.
        let a = v.ln();
        if a < t - rho {
            break y;
        }
        if a > t + rho {
            continue;
        }

        // The final test uses Stirling's approximation.
        let yf = y as f64;
        let x1 = yf + 1.0;
        let f1 = mf + 1.0;
        let z = nf + 1.0 - mf;
        let w = nf - yf + 1.0;
        let bound = xm * (f1 / x1).ln()
            + (n.wrapping_sub(m) as f64 + 0.5) * (z / w).ln()
            + y.wrapping_sub(m) as f64 * (w * r / (x1 * q)).ln();
        let bound = if LEGACY {
            bound
                + btpe_stirling(13680.0, f1)
                + btpe_stirling(13680.0, z)
                + btpe_stirling(13680.0, x1)
                + btpe_stirling(13680.0, w)
        } else {
            // The third and fourth error terms are subtracted. This is a
            // correction of the original paper, which erroneously adds them.
            bound + btpe_stirling(13860.0, f1) + btpe_stirling(13860.0, z)
                - btpe_stirling(13860.0, x1)
                - btpe_stirling(13860.0, w)
        };
        if a > bound {
            continue;
        }
        break y;
    };
    if p > 0.5 { n.wrapping_sub(y) } else { y }
}

/// Sequential search from zero, for a prepared cache.
pub(crate) fn binomial_inversion_search<B: BitGen + ?Sized>(
    bitgen: &mut B,
    n: i64,
    p: f64,
    cache: &BinomialCache,
) -> i64 {
    let &BinomialCache {
        q, r: qn, m: bound, ..
    } = cache;
    let mut x = 0i64;
    let mut px = qn;
    let mut u = bitgen.next_f64();
    while u > px {
        x += 1;
        if x > bound {
            x = 0;
            px = qn;
            u = bitgen.next_f64();
        } else {
            u -= px;
            px = (n.wrapping_sub(x).wrapping_add(1) as f64 * p * px) / (x as f64 * q);
        }
    }
    x
}

/// The binomial distribution by the BTPE algorithm, `0 < p < 1` and
/// `n * min(p, 1 - p) > 30`. See [`random_binomial`].
pub fn random_binomial_btpe<B: BitGen + ?Sized>(
    bitgen: &mut B,
    n: i64,
    p: f64,
    cache: &mut BinomialCache,
) -> i64 {
    binomial_btpe::<false, B>(bitgen, n, p, cache)
}

/// The binomial distribution by inversion, `0 < p < 1` and small `n * p`. See
/// [`random_binomial`].
pub fn random_binomial_inversion<B: BitGen + ?Sized>(
    bitgen: &mut B,
    n: i64,
    p: f64,
    cache: &mut BinomialCache,
) -> i64 {
    if cache.is_stale(n, p) {
        cache.prepare_inversion(n, p, 1.0 - p, (n as f64 * (-p).ln_1p()).exp());
    }
    binomial_inversion_search(bitgen, n, p, cache)
}

/// The binomial distribution, `n >= 0` and `0 <= p <= 1`.
///
/// `cache` speeds up a sequence of draws with the same parameters and never
/// changes a result; start with `BinomialCache::default()`.
pub fn random_binomial<B: BitGen + ?Sized>(
    bitgen: &mut B,
    p: f64,
    n: i64,
    cache: &mut BinomialCache,
) -> i64 {
    if n == 0 || p == 0.0 {
        return 0;
    }
    if p <= 0.5 {
        if p * n as f64 <= 30.0 {
            random_binomial_inversion(bitgen, n, p, cache)
        } else {
            random_binomial_btpe(bitgen, n, p, cache)
        }
    } else {
        let q = 1.0 - p;
        n.wrapping_sub(if q * n as f64 <= 30.0 {
            random_binomial_inversion(bitgen, n, q, cache)
        } else {
            random_binomial_btpe(bitgen, n, q, cache)
        })
    }
}

/// Draws the counts of a multinomial experiment one category after the other,
/// each conditional on the ones before, with the given binomial generator.
pub(crate) fn multinomial_with(
    n: i64,
    mnix: &mut [i64],
    pix: &[f64],
    mut binomial: impl FnMut(f64, i64) -> i64,
) {
    mnix.fill(0);
    let Some(last) = mnix.len().checked_sub(1) else {
        return;
    };
    let mut remaining_p = 1.0;
    let mut dn = n;
    for (count, &p) in mnix[..last].iter_mut().zip(pix) {
        *count = binomial(p / remaining_p, dn);
        dn = dn.wrapping_sub(*count);
        if dn <= 0 {
            break;
        }
        remaining_p -= p;
    }
    if dn > 0 {
        mnix[last] = dn;
    }
}

/// The multinomial distribution: `n` experiments with `mnix.len()` outcomes of
/// probabilities `pix`. The last outcome gets the remaining probability,
/// whatever `pix` says about it.
pub fn random_multinomial<B: BitGen + ?Sized>(
    bitgen: &mut B,
    n: i64,
    mnix: &mut [i64],
    pix: &[f64],
    cache: &mut BinomialCache,
) {
    multinomial_with(n, mnix, pix, |p, n| random_binomial(bitgen, p, n, cache));
}

// ---------------------------------------------------------------------------
// Other discrete distributions
// ---------------------------------------------------------------------------

/// The logarithmic series distribution, `0 <= p < 1`.
pub fn random_logseries<B: BitGen + ?Sized>(bitgen: &mut B, p: f64) -> i64 {
    let r = (-p).ln_1p();
    loop {
        let v = bitgen.next_f64();
        if v >= p {
            return 1;
        }
        let u = bitgen.next_f64();
        let q = -(r * u).exp_m1();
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

/// The geometric distribution by sequential search. Used for
/// `1/3 <= p <= 1`.
pub fn random_geometric_search<B: BitGen + ?Sized>(bitgen: &mut B, p: f64) -> i64 {
    let mut x = 1i64;
    let mut sum = p;
    let mut prod = p;
    let q = 1.0 - p;
    let u = bitgen.next_f64();
    while u > sum {
        prod *= q;
        sum += prod;
        x = x.wrapping_add(1);
    }
    x
}

/// The geometric distribution by inversion. Used for `0 < p < 1/3`.
pub fn random_geometric_inversion<B: BitGen + ?Sized>(bitgen: &mut B, p: f64) -> i64 {
    let z = (-random_standard_exponential(bitgen) / (-p).ln_1p()).ceil();
    // The smallest double that is larger than i64::MAX.
    if z >= 9.223372036854776e+18 {
        return i64::MAX;
    }
    to_int64(z)
}

/// The geometric distribution, `0 < p <= 1`.
pub fn random_geometric<B: BitGen + ?Sized>(bitgen: &mut B, p: f64) -> i64 {
    if p >= 0.333333333333333333333333 {
        random_geometric_search(bitgen, p)
    } else {
        random_geometric_inversion(bitgen, p)
    }
}

/// The Zipf distribution, `a > 1`, truncated to the range of `i64`.
pub fn random_zipf<B: BitGen + ?Sized>(bitgen: &mut B, a: f64) -> i64 {
    if a >= 1025.0 {
        // The calculation of b would overflow and the loop would not
        // terminate. Returning 1 is safe, because the probability of a value
        // greater than 1 is less than 3e-309 here.
        return 1;
    }
    let am1 = a - 1.0;
    let b = pow(2.0, am1);
    // Uniforms below u_min would lead to an x that is rejected because it is
    // too large, so they are left out from the start.
    let u_min = pow(i64::MAX as f64, -am1);
    loop {
        // u is sampled from (u_min, 1]. Note that u_min might be 0, and we
        // don't want u to be 0.
        let u01 = bitgen.next_f64();
        let u = u01 * u_min + (1.0 - u01);
        let v = bitgen.next_f64();
        let x = pow(u, -1.0 / am1).floor();
        if let Some(x) = zipf_accept(x, v, am1, b, i64::MAX) {
            return x;
        }
    }
}

/// The acceptance test of the Zipf rejection method.
#[inline]
pub(crate) fn zipf_accept(x: f64, v: f64, am1: f64, b: f64, max: i64) -> Option<i64> {
    // The real result may be above what can be represented in an integer. Since
    // this is a straightforward rejection algorithm, this value can just be
    // rejected.
    if x > max as f64 || x < 1.0 {
        return None;
    }
    let t = pow(1.0 + 1.0 / x, am1);
    (v * x * (t - 1.0) / (b - 1.0) <= t / b).then(|| to_int64(x))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compared with NumPy's C function.
    #[test]
    fn log_gamma() {
        for (x, expected) in [
            (0.5, 0.5723649429246992),
            (1.0, 0.0),
            (2.0, 0.0),
            (2.5, 0.2846828704729183),
            (3.0, 0.6931471805599458),
            (6.999, 6.577378504451512),
            (7.0, 6.579251212010101),
            (10.0, 12.80182748008147),
            (1e3, 5905.220423209181),
            (1e15, 3.3538776394910668e+16),
        ] {
            let value = random_loggam(x);
            assert!((value - expected).abs() <= 1e-14 * expected, "{x}: {value}");
        }
    }
}
