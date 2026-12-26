//! The distributions of `Generator`, with the names, limits and default values of their parameters.

use rustynumpy_core::array::NdArray;
use rustynumpy_core::error::Result;

use super::argument::{Argument, SizeArg};
use super::constraint::Constraint as C;
use super::draws::{Drawn, Float, Param, Stream, draws, fill, fills, float_draws};
use super::related;
use crate::dist::{self, Binomial};

/// A function for each distribution. A parameter with a default value is optional.
macro_rules! distributions {
    ($(
        $(#[$doc:meta])*
        $name:ident($($param:ident $(= $default:literal)?: $limit:ident),*);
    )*) => {$(
        $(#[$doc])*
        pub fn $name<S: Stream>(
            stream: &S,
            $($param: distributions!(@type $($default)?),)*
            size: Option<&dyn SizeArg>,
        ) -> Result<Drawn> {
            let params = [$(distributions!(@param $param $limit $($default)?)),*];
            draws(stream, params, size, None, |bits, [$($param),*]| {
                dist::$name(bits, $($param.f()),*)
            })
        }
    )*};
    (@type) => { &dyn Argument };
    (@type $default:literal) => { Option<&dyn Argument> };
    (@param $param:ident $limit:ident) => { Param::new($param, stringify!($param), C::$limit) };
    (@param $param:ident $limit:ident $default:literal) => {
        Param::or($param, $default, stringify!($param), C::$limit)
    };
}

distributions! {
    /// `Generator.beta`
    beta(a: Positive, b: Positive);
    /// `Generator.exponential`
    exponential(scale = 1.0: NonNegative);
    /// `Generator.normal`
    normal(loc = 0.0: None, scale = 1.0: NonNegative);
    /// `Generator.gamma`
    gamma(shape: NonNegative, scale = 1.0: NonNegative);
    /// `Generator.f`
    f(dfnum: Positive, dfden: Positive);
    /// `Generator.noncentral_f`
    noncentral_f(dfnum: Positive, dfden: Positive, nonc: NonNegative);
    /// `Generator.chisquare`
    chisquare(df: Positive);
    /// `Generator.noncentral_chisquare`
    noncentral_chisquare(df: Positive, nonc: NonNegative);
    /// `Generator.standard_cauchy`
    standard_cauchy();
    /// `Generator.standard_t`
    standard_t(df: Positive);
    /// `Generator.vonmises`
    vonmises(mu: None, kappa: NonNegative);
    /// `Generator.pareto`
    pareto(a: Positive);
    /// `Generator.weibull`
    weibull(a: NonNegative);
    /// `Generator.power`
    power(a: Positive);
    /// `Generator.laplace`
    laplace(loc = 0.0: None, scale = 1.0: NonNegative);
    /// `Generator.gumbel`
    gumbel(loc = 0.0: None, scale = 1.0: NonNegative);
    /// `Generator.logistic`
    logistic(loc = 0.0: None, scale = 1.0: NonNegative);
    /// `Generator.lognormal`
    lognormal(mean = 0.0: None, sigma = 1.0: NonNegative);
    /// `Generator.rayleigh`
    rayleigh(scale = 1.0: NonNegative);
    /// `Generator.wald`
    wald(mean: Positive, scale: Positive);
    /// `Generator.poisson`
    poisson(lam = 1.0: Poisson);
    /// `Generator.zipf`
    zipf(a: Gt1);
    /// `Generator.geometric`
    geometric(p: BoundedGt01);
    /// `Generator.logseries`
    logseries(p: BoundedLt01);
}

/// `Generator.binomial`
pub fn binomial<S: Stream>(
    stream: &S,
    n: &dyn Argument,
    p: &dyn Argument,
    size: Option<&dyn SizeArg>,
    cache: &mut Binomial,
) -> Result<Drawn> {
    let params = [Param::new(p, "p", C::Bounded01), Param::new(n, "n", C::NonNegative).integer()];
    draws(stream, params, size, None, |bits, [p, n]| dist::binomial(bits, p.f(), n.i(), cache))
}

/// `Generator.hypergeometric`
pub fn hypergeometric<S: Stream>(
    stream: &S,
    [ngood, nbad, nsample]: [&dyn Argument; 3],
    size: Option<&dyn SizeArg>,
) -> Result<Drawn> {
    related::hypergeometric(
        stream,
        [ngood, nbad, nsample],
        size,
        Some(1_000_000_000),
        [C::NonNegative; 3],
        dist::hypergeometric,
    )
}

/// `Generator.standard_gamma`
pub fn standard_gamma<S: Stream>(
    stream: &S,
    shape: &dyn Argument,
    size: Option<&dyn SizeArg>,
    float: Float,
    out: Option<&NdArray>,
) -> Result<Drawn> {
    match float {
        Float::Double => {
            let params = [Param::new(shape, "shape", C::NonNegative)];
            draws(stream, params, size, out, |bits, [shape]| dist::standard_gamma(bits, shape.f()))
        }
        Float::Single => float_draws(
            stream,
            (shape, "shape", C::NonNegative),
            size,
            out,
            dist::standard_gamma_f32,
        ),
    }
}

/// `Generator.random`
pub fn random<S: Stream>(
    stream: &S,
    size: Option<&dyn SizeArg>,
    float: Float,
    out: Option<&NdArray>,
) -> Result<Drawn> {
    match float {
        Float::Double => fill(stream, size, out, fills::Uniform),
        Float::Single => fill(stream, size, out, fills::UniformF32),
    }
}

/// `Generator.standard_normal`
pub fn standard_normal<S: Stream>(
    stream: &S,
    size: Option<&dyn SizeArg>,
    float: Float,
    out: Option<&NdArray>,
) -> Result<Drawn> {
    match float {
        Float::Double => fill(stream, size, out, fills::Normal),
        Float::Single => fill(stream, size, out, fills::NormalF32),
    }
}

/// `Generator.standard_exponential`, by inversion or else by the ziggurat method.
pub fn standard_exponential<S: Stream>(
    stream: &S,
    size: Option<&dyn SizeArg>,
    float: Float,
    inversion: bool,
    out: Option<&NdArray>,
) -> Result<Drawn> {
    match (float, inversion) {
        (Float::Double, false) => fill(stream, size, out, fills::Exponential),
        (Float::Double, true) => fill(stream, size, out, fills::ExponentialInv),
        (Float::Single, false) => fill(stream, size, out, fills::ExponentialF32),
        (Float::Single, true) => fill(stream, size, out, fills::ExponentialInvF32),
    }
}
