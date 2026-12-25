//! Continuous distributions of `Generator` (`distributions.c`).

use std::f64::consts::PI;

use super::discrete::poisson;
use super::uniform::standard_uniform_f32;
use super::ziggurat::{
    standard_exponential, standard_exponential_f32, standard_normal, standard_normal_f32,
};
use crate::BitSource;

/// The three primitives that the shared algorithms are built on. `Generator` and
/// `RandomState` differ in how they produce the last two.
pub(super) trait Primitives {
    fn uniform(&mut self) -> f64;
    fn exponential(&mut self) -> f64;
    fn normal(&mut self) -> f64;
}

/// Ziggurat normals and exponentials.
struct Modern<'a, B: ?Sized>(&'a mut B);

impl<B: BitSource + ?Sized> Primitives for Modern<'_, B> {
    #[inline]
    fn uniform(&mut self) -> f64 {
        self.0.next_double()
    }
    #[inline]
    fn exponential(&mut self) -> f64 {
        standard_exponential(self.0)
    }
    #[inline]
    fn normal(&mut self) -> f64 {
        standard_normal(self.0)
    }
}

pub(super) fn gamma_from<P: Primitives>(p: &mut P, shape: f64) -> f64 {
    if shape == 1.0 {
        p.exponential()
    } else if shape == 0.0 {
        0.0
    } else if shape < 1.0 {
        loop {
            let u = p.uniform();
            let v = p.exponential();
            if u <= 1.0 - shape {
                let x = u.powf(1.0 / shape);
                if x <= v {
                    return x;
                }
            } else {
                let y = -((1.0 - u) / shape).ln();
                let x = (1.0 - shape + shape * y).powf(1.0 / shape);
                if x <= v + y {
                    return x;
                }
            }
        }
    } else {
        let b = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * b).sqrt();
        loop {
            let (x, v) = loop {
                let x = p.normal();
                let v = 1.0 + c * x;
                // Written so that a NaN shape leaves the loop, as in C.
                if v <= 0.0 {
                    continue;
                }
                break (x, v);
            };
            let v = v * v * v;
            let u = p.uniform();
            if u < 1.0 - 0.0331 * (x * x) * (x * x) {
                return b * v;
            }
            // log(0) is fine here.
            if u.ln() < 0.5 * x * x + b * (1.0 - v + v.ln()) {
                return b * v;
            }
        }
    }
}

pub(super) fn chisquare_from<P: Primitives>(p: &mut P, df: f64) -> f64 {
    2.0 * gamma_from(p, df / 2.0)
}

pub(super) fn f_from<P: Primitives>(p: &mut P, dfnum: f64, dfden: f64) -> f64 {
    let numerator = chisquare_from(p, dfnum) * dfden;
    let denominator = chisquare_from(p, dfden) * dfnum;
    numerator / denominator
}

pub(super) fn standard_t_from<P: Primitives>(p: &mut P, df: f64) -> f64 {
    let numerator = p.normal();
    let denominator = gamma_from(p, df / 2.0);
    (df / 2.0).sqrt() * numerator / denominator.sqrt()
}

/// Gamma variate with the given shape and scale 1.
pub fn standard_gamma<B: BitSource + ?Sized>(bits: &mut B, shape: f64) -> f64 {
    gamma_from(&mut Modern(bits), shape)
}

/// Gamma variate with scale 1, single precision.
pub fn standard_gamma_f32<B: BitSource + ?Sized>(bits: &mut B, shape: f32) -> f32 {
    if shape == 1.0 {
        standard_exponential_f32(bits)
    } else if shape == 0.0 {
        0.0
    } else if shape < 1.0 {
        loop {
            let u = standard_uniform_f32(bits);
            let v = standard_exponential_f32(bits);
            if u <= 1.0 - shape {
                let x = u.powf(1.0 / shape);
                if x <= v {
                    return x;
                }
            } else {
                let y = -((1.0 - u) / shape).ln();
                let x = (1.0 - shape + shape * y).powf(1.0 / shape);
                if x <= v + y {
                    return x;
                }
            }
        }
    } else {
        let b = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * b).sqrt();
        loop {
            let (x, v) = loop {
                let x = standard_normal_f32(bits);
                let v = 1.0 + c * x;
                if v <= 0.0 {
                    continue;
                }
                break (x, v);
            };
            let v = v * v * v;
            let u = standard_uniform_f32(bits);
            if u < 1.0 - 0.0331 * (x * x) * (x * x) {
                return b * v;
            }
            if u.ln() < 0.5 * x * x + b * (1.0 - v + v.ln()) {
                return b * v;
            }
        }
    }
}

/// Gamma variate.
pub fn gamma<B: BitSource + ?Sized>(bits: &mut B, shape: f64, scale: f64) -> f64 {
    scale * standard_gamma(bits, shape)
}

/// Gamma variate, single precision.
pub fn gamma_f32<B: BitSource + ?Sized>(bits: &mut B, shape: f32, scale: f32) -> f32 {
    scale * standard_gamma_f32(bits, shape)
}

/// Normal variate with mean `loc` and standard deviation `scale`.
pub fn normal<B: BitSource + ?Sized>(bits: &mut B, loc: f64, scale: f64) -> f64 {
    loc + scale * standard_normal(bits)
}

/// Exponential variate with mean `scale`.
pub fn exponential<B: BitSource + ?Sized>(bits: &mut B, scale: f64) -> f64 {
    scale * standard_exponential(bits)
}

/// Beta variate. `a` and `b` must be positive.
pub fn beta<B: BitSource + ?Sized>(bits: &mut B, a: f64, b: f64) -> f64 {
    if !(a <= 1.0 && b <= 1.0) {
        let ga = standard_gamma(bits, a);
        let gb = standard_gamma(bits, b);
        return ga / (ga + gb);
    }
    const TINY: f64 = 3e-103;
    if a < TINY && b < TINY {
        // Practically all of the mass is at 0 and 1.
        let u = bits.next_double();
        return if (a + b) * u < a { 1.0 } else { 0.0 };
    }
    // Johnk's algorithm.
    loop {
        let u = bits.next_double();
        let v = bits.next_double();
        let x = u.powf(1.0 / a);
        let y = v.powf(1.0 / b);
        let sum = x + y;
        if sum <= 1.0 && u + v > 0.0 {
            if x > 0.0 && y > 0.0 {
                return x / sum;
            }
            // One power underflowed: compute x / (x + y) from logarithms.
            let delta = u.ln() / a - v.ln() / b;
            return if delta > 0.0 {
                (-(-delta).exp().ln_1p()).exp()
            } else {
                (delta - delta.exp().ln_1p()).exp()
            };
        }
    }
}

/// Chi-square variate with `df` degrees of freedom.
pub fn chisquare<B: BitSource + ?Sized>(bits: &mut B, df: f64) -> f64 {
    chisquare_from(&mut Modern(bits), df)
}

/// F variate (`random_f`).
pub fn f<B: BitSource + ?Sized>(bits: &mut B, dfnum: f64, dfden: f64) -> f64 {
    f_from(&mut Modern(bits), dfnum, dfden)
}

/// Standard Cauchy variate.
pub fn standard_cauchy<B: BitSource + ?Sized>(bits: &mut B) -> f64 {
    let numerator = standard_normal(bits);
    let denominator = standard_normal(bits);
    numerator / denominator
}

/// Pareto II (Lomax) variate.
pub fn pareto<B: BitSource + ?Sized>(bits: &mut B, a: f64) -> f64 {
    (standard_exponential(bits) / a).exp_m1()
}

/// Weibull variate with scale 1.
pub fn weibull<B: BitSource + ?Sized>(bits: &mut B, a: f64) -> f64 {
    if a == 0.0 { 0.0 } else { standard_exponential(bits).powf(1.0 / a) }
}

/// Variate on `[0, 1]` with density `a * x**(a - 1)`.
pub fn power<B: BitSource + ?Sized>(bits: &mut B, a: f64) -> f64 {
    (-(-standard_exponential(bits)).exp_m1()).powf(1.0 / a)
}

/// Laplace variate.
pub fn laplace<B: BitSource + ?Sized>(bits: &mut B, loc: f64, scale: f64) -> f64 {
    loop {
        let u = bits.next_double();
        if u >= 0.5 {
            return loc - scale * (2.0 - u - u).ln();
        } else if u > 0.0 {
            return loc + scale * (u + u).ln();
        }
    }
}

/// Gumbel variate.
pub fn gumbel<B: BitSource + ?Sized>(bits: &mut B, loc: f64, scale: f64) -> f64 {
    loop {
        let u = 1.0 - bits.next_double();
        if u < 1.0 {
            return loc - scale * (-u.ln()).ln();
        }
    }
}

/// Logistic variate.
pub fn logistic<B: BitSource + ?Sized>(bits: &mut B, loc: f64, scale: f64) -> f64 {
    loop {
        let u = bits.next_double();
        if u > 0.0 {
            return loc + scale * (u / (1.0 - u)).ln();
        }
    }
}

/// Log-normal variate; `mean` and `sigma` belong to the underlying normal.
pub fn lognormal<B: BitSource + ?Sized>(bits: &mut B, mean: f64, sigma: f64) -> f64 {
    normal(bits, mean, sigma).exp()
}

/// Rayleigh variate.
pub fn rayleigh<B: BitSource + ?Sized>(bits: &mut B, mode: f64) -> f64 {
    mode * (2.0 * standard_exponential(bits)).sqrt()
}

/// Student's t variate with `df` degrees of freedom.
pub fn standard_t<B: BitSource + ?Sized>(bits: &mut B, df: f64) -> f64 {
    standard_t_from(&mut Modern(bits), df)
}

/// Noncentral chi-square variate. A NaN `nonc` returns NaN without drawing.
pub fn noncentral_chisquare<B: BitSource + ?Sized>(bits: &mut B, df: f64, nonc: f64) -> f64 {
    if nonc.is_nan() {
        f64::NAN
    } else if nonc == 0.0 {
        chisquare(bits, df)
    } else if 1.0 < df {
        let chi2 = chisquare(bits, df - 1.0);
        let n = standard_normal(bits) + nonc.sqrt();
        chi2 + n * n
    } else {
        let i = poisson(bits, nonc / 2.0);
        chisquare(bits, df + i.wrapping_mul(2) as f64)
    }
}

/// Noncentral F variate.
pub fn noncentral_f<B: BitSource + ?Sized>(bits: &mut B, dfnum: f64, dfden: f64, nonc: f64) -> f64 {
    let t = noncentral_chisquare(bits, dfnum, nonc) * dfden;
    t / (chisquare(bits, dfden) * dfnum)
}

/// Wald (inverse Gaussian) variate.
pub fn wald<B: BitSource + ?Sized>(bits: &mut B, mean: f64, scale: f64) -> f64 {
    let y = standard_normal(bits);
    let y = mean * y * y;
    let d = 1.0 + (1.0 + 4.0 * scale / y).sqrt();
    let x = mean * (1.0 - 2.0 / d);
    let u = bits.next_double();
    if u <= mean / (mean + x) { x } else { mean * mean / x }
}

/// Von Mises variate on `[-pi, pi]`. A NaN `kappa` returns NaN without drawing.
pub fn vonmises<B: BitSource + ?Sized>(bits: &mut B, mu: f64, kappa: f64) -> f64 {
    if kappa > 1e6 {
        // A wrapped normal distribution, brought back into range once.
        let mut result = mu + (1.0 / kappa).sqrt() * standard_normal(bits);
        if result < -PI {
            result += 2.0 * PI;
        }
        if result > PI {
            result -= 2.0 * PI;
        }
        return result;
    }
    vonmises_rejection(bits, mu, kappa)
}

/// The rejection method, which `RandomState` uses for every `kappa`.
pub(super) fn vonmises_rejection<B: BitSource + ?Sized>(bits: &mut B, mu: f64, kappa: f64) -> f64 {
    if kappa.is_nan() {
        return f64::NAN;
    }
    if kappa < 1e-8 {
        return PI * (2.0 * bits.next_double() - 1.0);
    }
    let s = if kappa < 1e-5 {
        // Second order expansion around 0: rho would lose all its digits.
        1.0 / kappa + kappa
    } else {
        let r = 1.0 + (1.0 + 4.0 * kappa * kappa).sqrt();
        let rho = (r - (2.0 * r).sqrt()) / (2.0 * kappa);
        (1.0 + rho * rho) / (2.0 * rho)
    };
    let w = loop {
        let u = bits.next_double();
        let z = (PI * u).cos();
        let w = (1.0 + s * z) / (s + z);
        let y = kappa * (s - w);
        let v = bits.next_double();
        // v == 0 is fine: y >= 0 then always accepts, y < 0 always rejects.
        if y * (2.0 - y) - v >= 0.0 || (y / v).ln() + 1.0 - y >= 0.0 {
            break w;
        }
    };
    let u = bits.next_double();
    let mut result = w.acos();
    if u < 0.5 {
        result = -result;
    }
    result += mu;
    let wrapped = (result.abs() + PI) % (2.0 * PI) - PI;
    if result < 0.0 { -wrapped } else { wrapped }
}

/// Triangular variate on `[left, right]`.
pub fn triangular<B: BitSource + ?Sized>(bits: &mut B, left: f64, mode: f64, right: f64) -> f64 {
    let base = right - left;
    let left_base = mode - left;
    let ratio = left_base / base;
    let left_product = left_base * base;
    let right_product = (right - mode) * base;
    let u = bits.next_double();
    if u <= ratio {
        left + (u * left_product).sqrt()
    } else {
        right - ((1.0 - u) * right_product).sqrt()
    }
}
