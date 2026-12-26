//! The distributions of `Generator`, from `_generator.pyx`.

use super::bit_generators::Bits;
use super::draw::{
    Drawn, Outcome, Param, ParameterType, Size, Values, all_single, broadcast, draw, draw_each,
    fill, filled, is_single_precision,
};
use super::kernel::constraints::{self, Constraint};
use super::kernel::distributions as kernels;
use super::kernel::random_hypergeometric;
use super::{ExponentialMethod, Generator, IntoDraw, Parameter};
use crate::args::Operand;
use crate::error::Result;
use crate::{Array, Element};
use rustynumpy_core as engine;
use rustynumpy_core::dims::{Dims, broadcast_shapes};

/// Calculates with the parameters, like NumPy does for its checks. If the shapes do not fit
/// together, the error is that of a ufunc.
fn calculate<P: ParameterType, T: Element, const N: usize>(
    params: [Param<'_, P>; N],
    f: impl FnMut([P; N]) -> T,
) -> engine::Result<Array> {
    let params = params.map(Param::into_array);
    let mut shape = Dims::new();
    for param in &params {
        shape = broadcast_shapes(&[&shape, &param.raw().shape])?;
    }
    draw_each(params.map(Param::Each), None, f)
}

/// The parameters of each result, for checks that need all of them.
fn combinations<P: ParameterType, const N: usize>(
    params: &[Param<'_, P>; N],
) -> engine::Result<Vec<[P; N]>> {
    if let Some(numbers) = all_single(params) {
        return Ok(vec![numbers]);
    }
    let mut all = Vec::new();
    calculate(params.clone(), |numbers| {
        all.push(numbers);
        false
    })?;
    Ok(all)
}

/// `uniform`, where `RandomState` also takes a `high` below `low`.
pub(super) fn uniform(
    rng: &mut Bits,
    low: Operand<'_>,
    high: Operand<'_>,
    size: impl Size,
    legacy: bool,
) -> engine::Result<Values> {
    let bounds = [Param::<f64>::new(low)?, Param::new(high)?];
    let range = if let Some([low, high]) = all_single(&bounds) {
        Param::One(match legacy {
            true => constraints::check_legacy_uniform(low, high)?,
            false => constraints::check_uniform(low, high)?,
        })
    } else {
        let [low, high] = bounds.clone();
        let ranges = calculate([high, low], |[high, low]| high - low)?;
        constraints::check_uniform_ranges(ranges.to_vec::<f64>()?)?;
        Param::Each(ranges.into())
    };
    let [low, _] = bounds;
    let for_range = match legacy {
        true => Constraint::None,
        false => Constraint::NonNegative,
    };
    let constraints = [("", Constraint::None), ("high - low", for_range)];
    draw(
        [low, range],
        constraints,
        size.into_size(),
        |[low, range]| kernels::random_uniform(rng, low, range),
    )
}

/// `triangular`
pub(super) fn triangular(
    rng: &mut Bits,
    params: [Operand<'_>; 3],
    size: impl Size,
) -> engine::Result<Values> {
    let [left, mode, right] = params;
    let params = [
        Param::<f64>::new(left)?,
        Param::new(mode)?,
        Param::new(right)?,
    ];
    constraints::check_triangular(combinations(&params)?.into_iter().map(Into::into))?;
    let unchecked = [("", Constraint::None); 3];
    draw(
        params,
        unchecked,
        size.into_size(),
        |[left, mode, right]| kernels::random_triangular(rng, left, mode, right),
    )
}

/// `binomial`, as a function `f` of `p` and `n`, which are checked and drawn in this order.
pub(super) fn binomial(
    n: Operand<'_>,
    p: Operand<'_>,
    for_n: Constraint,
    size: impl Size,
    mut f: impl FnMut(f64, i64) -> i64,
) -> engine::Result<Values> {
    let (p, n) = (Param::<f64>::new(p)?, Param::<i64>::new(n)?);
    let size = size.into_size();
    if let (&Param::One(p), &Param::One(n)) = (&p, &n) {
        Constraint::Bounded01.check("p", p)?;
        for_n.check("n", n as f64)?;
        return draw::<f64, _, 0>([], [], size, |[]| f(p, n));
    }
    p.check_all("p", Constraint::Bounded01)?;
    n.check_all("n", for_n)?;
    let (mut result, [p, n]) = broadcast::<i64, 2>([&p.into_array(), &n.into_array()], size)?;
    let (p, n) = (p.typed_view::<f64>()?, n.typed_view::<i64>()?);
    let mut elements = result.elements_mut()?;
    for (number, (&p, &n)) in elements
        .typed_mut::<i64>()?
        .iter_mut()
        .zip(p.iter().zip(&n))
    {
        *number = f(p, n);
    }
    Ok(Values::Array(result))
}

/// Checks the parameters of `hypergeometric`, and draws with `f`.
pub(super) fn hypergeometric(
    params: [Operand<'_>; 3],
    size: impl Size,
    legacy: bool,
    f: impl FnMut([i64; 3]) -> i64,
) -> engine::Result<Values> {
    let [good, bad, sample] = params;
    let params = [
        Param::<i64>::new(good)?,
        Param::new(bad)?,
        Param::new(sample)?,
    ];
    let all = combinations(&params)?.into_iter().map(Into::into);
    let (for_good, for_sample) = if legacy {
        constraints::check_legacy_hypergeometric_total(all)?;
        (Constraint::LegacyNonNegativeInboundsLong, Constraint::Gte1)
    } else {
        constraints::check_hypergeometric(all)?;
        (Constraint::NonNegative, Constraint::NonNegative)
    };
    let constraints = [
        ("ngood", for_good),
        ("nbad", Constraint::NonNegative),
        ("nsample", for_sample),
    ];
    draw(params, constraints, size.into_size(), f)
}

/// Checks `n` and `p` of `negative_binomial`.
fn check_negative_binomial([n, p]: &[Param<'_, f64>; 2]) -> engine::Result<()> {
    n.check_all("n", Constraint::PositiveNotNan)?;
    p.check_all("p", Constraint::BoundedGt01)?;
    let all = combinations(&[p.clone(), n.clone()])?.into_iter();
    let all = all.map(|[p, n]| (n, p));
    Ok(constraints::check_negative_binomial_lam(all)?)
}

/// Defines distributions whose parameters are only checked one by one.
macro_rules! distributions {
    ($(
        $(#[$doc:meta])*
        $name:ident($($param:ident: $P:ident is $constraint:ident),*) -> $t:ty = $f:path;
    )*) => {
        impl Generator {$(
            $(#[$doc])*
            ///
            /// # Errors
            /// If a parameter is outside of its range, or if its shape does not fit to the size or
            /// to the other parameters.
            #[track_caller]
            pub fn $name<$($P: Parameter,)* S: Size>(
                &mut self,
                $($param: $P,)*
                size: S,
            ) -> Result<Drawn<$t, S, $($P),*>> {
                let params = [$(Param::<f64>::new($param.operand())?),*];
                let constraints = [$((stringify!($param), Constraint::$constraint)),*];
                let rng = &mut self.bits;
                let values = draw::<f64, _, _>(params, constraints, size.into_size(), |[$($param),*]| -> $t {
                    $f(rng, $($param),*)
                })?;
                Ok(Outcome::of(values))
            }
        )*}
    };
}

distributions! {
    /// `rng.beta(a, b, size)`: the Beta distribution, for probabilities that are not known
    /// exactly. Both parameters are positive.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// // After four successes and one failure.
    /// let p = rng.beta(5.0, 2.0, 100_000)?;
    /// assert_eq!(p.mean(())?.round(2)?, 0.71);
    /// # Ok::<(), np::Error>(())
    /// ```
    beta(a: A is Positive, b: B is Positive) -> f64 = kernels::random_beta;

    /// `rng.exponential(scale, size)`: the exponential distribution, like the time until the next
    /// event if there is one every `scale` seconds on average.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.exponential(10.0, 3)?.round(2)?, [10.73, 3.08, 53.75]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// The `scale` is the inverse of the rate λ.
    exponential(scale: A is NonNegative) -> f64 = kernels::random_exponential;

    /// `rng.normal(loc, scale, size)`: the normal distribution with the mean `loc` and the standard
    /// deviation `scale`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// let heights = rng.normal(170.0, 10.0, 4)?;
    /// assert_eq!(heights.round(1)?, [173.5, 178.2, 173.3, 157.0]);
    ///
    /// // A number instead of an array:
    /// let height = rng.normal(170.0, 10.0, ())?;
    /// assert!(height > 100.0 && height < 240.0);
    ///
    /// // Another mean for each column:
    /// let table = rng.normal([1.0, 10.0, 100.0], 1.0, (50, 3))?;
    /// assert_eq!(table.mean(0)?.round(0)?, [1.0, 10.0, 100.0]);
    /// # Ok::<(), np::Error>(())
    /// ```
    normal(loc: A is None, scale: B is NonNegative) -> f64 = kernels::random_normal;

    /// `rng.gamma(shape, scale, size)`: the Gamma distribution, whose mean is `shape * scale`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.gamma(2.0, 3.0, 3)?.round(2)?, [6.46, 6.39, 9.39]);
    /// # Ok::<(), np::Error>(())
    /// ```
    gamma(shape: A is NonNegative, scale: B is NonNegative) -> f64 = kernels::random_gamma;

    /// `rng.f(dfnum, dfden, size)`: the F distribution, with the degrees of freedom of the
    /// numerator and of the denominator. It is what the analysis of variance compares with.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// // The value that only one of a hundred exceeds.
    /// let limit = np::sort(rng.f(1.0, 48.0, 10_000)?, ())?.get(-100)?.into_owned();
    /// assert_eq!(limit.round(1)?, 7.0);
    /// # Ok::<(), np::Error>(())
    /// ```
    f(dfnum: A is Positive, dfden: B is Positive) -> f64 = kernels::random_f;

    /// `rng.noncentral_f(dfnum, dfden, nonc, size)`: the F distribution with the non-centrality
    /// `nonc`, to calculate the power of a test.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.noncentral_f(3.0, 20.0, 3.0, 3)?.round(2)?, [2.69, 2.26, 1.78]);
    /// # Ok::<(), np::Error>(())
    /// ```
    noncentral_f(dfnum: A is Positive, dfden: B is Positive, nonc: C is NonNegative) -> f64 =
        kernels::random_noncentral_f;

    /// `rng.chisquare(df, size)`: the chi-square distribution with `df` degrees of freedom, the sum
    /// of so many squared standard normal numbers.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.chisquare(2.0, 3)?.round(2)?, [2.15, 0.62, 10.75]);
    /// # Ok::<(), np::Error>(())
    /// ```
    chisquare(df: A is Positive) -> f64 = kernels::random_chisquare;

    /// `rng.noncentral_chisquare(df, nonc, size)`: the chi-square distribution with the
    /// non-centrality `nonc`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.noncentral_chisquare(3.0, 20.0, 3)?.round(1)?, [30.2, 10.2, 24.9]);
    /// # Ok::<(), np::Error>(())
    /// ```
    noncentral_chisquare(df: A is Positive, nonc: B is NonNegative) -> f64 =
        kernels::random_noncentral_chisquare;

    /// `rng.standard_cauchy(size)`: the Cauchy distribution around zero, which has no mean.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.standard_cauchy(3)?.round(2)?, [0.42, -0.25, 2.03]);
    /// # Ok::<(), np::Error>(())
    /// ```
    standard_cauchy() -> f64 = kernels::random_standard_cauchy;

    /// `rng.standard_t(df, size)`: Student's t distribution with `df` degrees of freedom.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// let t = rng.standard_t(10.0, 100_000)?;
    /// let extreme = t.abs().greater(2.228).mean(())?;
    /// assert_eq!(extreme.round(2)?, 0.05);
    /// # Ok::<(), np::Error>(())
    /// ```
    standard_t(df: A is Positive) -> f64 = kernels::random_standard_t;

    /// `rng.vonmises(mu, kappa, size)`: the von Mises distribution, a normal distribution on a
    /// circle: angles from -π to π around `mu`, which are the closer to it the larger `kappa` is.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.vonmises(0.0, 4.0, 3)?.round(3)?, [-0.507, -0.386, 0.568]);
    /// # Ok::<(), np::Error>(())
    /// ```
    vonmises(mu: A is None, kappa: B is NonNegative) -> f64 = kernels::random_vonmises;

    /// `rng.pareto(a, size)`: the Pareto II or Lomax distribution with the shape `a`.
    ///
    /// The classical Pareto distribution begins at a smallest value `m`:
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// let m = 1000.0;
    /// let incomes = (rng.pareto(3.0, 100)? + 1) * m;
    /// assert!(incomes.min(())?.item::<f64>()? >= m);
    /// # Ok::<(), np::Error>(())
    /// ```
    pareto(a: A is Positive) -> f64 = kernels::random_pareto;

    /// `rng.weibull(a, size)`: the Weibull distribution with the shape `a` and the scale 1, for the
    /// time until something breaks.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// let years = 20.0 * rng.weibull(5.0, 3)?;
    /// assert_eq!(years.round(1)?, [20.3, 15.8, 28.0]);
    /// # Ok::<(), np::Error>(())
    /// ```
    weibull(a: A is NonNegative) -> f64 = kernels::random_weibull;

    /// `rng.power(a, size)`: numbers between 0 and 1 with the density `a * x**(a - 1)`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.power(5.0, 3)?.round(3)?, [0.92, 0.767, 0.999]);
    /// # Ok::<(), np::Error>(())
    /// ```
    power(a: A is Positive) -> f64 = kernels::random_power;

    /// `rng.laplace(loc, scale, size)`: the Laplace or double exponential distribution. It has a
    /// sharper peak at `loc` than a normal distribution, and more of the large values.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.laplace(0.0, 1.0, 3)?.round(3)?, [0.024, 2.312, -1.244]);
    /// # Ok::<(), np::Error>(())
    /// ```
    laplace(loc: A is None, scale: B is NonNegative) -> f64 = kernels::random_laplace;

    /// `rng.gumbel(loc, scale, size)`: the Gumbel distribution, for the largest of many values,
    /// like the highest flood of a year.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.gumbel(0.0, 1.0, 3)?.round(3)?, [0.333, -1.1, 1.86]);
    /// # Ok::<(), np::Error>(())
    /// ```
    gumbel(loc: A is None, scale: B is NonNegative) -> f64 = kernels::random_gumbel;

    /// `rng.logistic(loc, scale, size)`: the logistic distribution around `loc`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.logistic(10.0, 1.0, 3)?.round(3)?, [10.047, 12.954, 8.219]);
    /// # Ok::<(), np::Error>(())
    /// ```
    logistic(loc: A is None, scale: B is NonNegative) -> f64 = kernels::random_logistic;

    /// `rng.lognormal(mean, sigma, size)`: numbers whose logarithm has a normal distribution. The
    /// parameters are the mean and the standard deviation of that logarithm.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// let x = rng.lognormal(3.0, 1.0, 3)?;
    /// assert_eq!(x.round(1)?, [28.4, 45.7, 28.0]);
    /// # Ok::<(), np::Error>(())
    /// ```
    lognormal(mean: A is None, sigma: B is NonNegative) -> f64 = kernels::random_lognormal;

    /// `rng.rayleigh(scale, size)`: the Rayleigh distribution, the length of a vector whose two
    /// components are normal with the standard deviation `scale`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.rayleigh(3.0, 3)?.round(3)?, [4.395, 2.356, 9.837]);
    /// # Ok::<(), np::Error>(())
    /// ```
    rayleigh(scale: A is NonNegative) -> f64 = kernels::random_rayleigh;

    /// `rng.wald(mean, scale, size)`: the Wald or inverse Gaussian distribution.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.wald(3.0, 2.0, 3)?.round(3)?, [4.567, 4.484, 1.041]);
    /// # Ok::<(), np::Error>(())
    /// ```
    wald(mean: A is Positive, scale: B is Positive) -> f64 = kernels::random_wald;

    /// `rng.poisson(lam, size)`: the Poisson distribution, how often something happens in a time in
    /// which it happens `lam` times on average.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.poisson(5.0, 10)?, [7, 3, 4, 4, 8, 5, 5, 5, 6, 5]);
    /// // The brightness of the pixels of an image, with the noise of the camera.
    /// let noisy = rng.poisson([[10.0, 100.0], [200.0, 0.0]], ())?;
    /// assert_eq!(noisy.shape(), [2, 2]);
    /// # Ok::<(), np::Error>(())
    /// ```
    poisson(lam: A is Poisson) -> i64 = kernels::random_poisson;

    /// `rng.zipf(a, size)`: the Zipf or zeta distribution: `k` has a probability proportional to
    /// `k**-a`, with `a` above 1. This is how often the `k`-th word of a language is used.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.zipf(2.0, 10)?, [1, 1, 5, 2, 4, 1, 1, 1, 1, 4]);
    /// # Ok::<(), np::Error>(())
    /// ```
    zipf(a: A is Gt1) -> i64 = kernels::random_zipf;

    /// `rng.geometric(p, size)`: how many attempts it takes until the first success, if each one
    /// has the probability `p`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.geometric(0.35, 10)?, [2, 7, 1, 7, 1, 2, 5, 2, 2, 1]);
    /// # Ok::<(), np::Error>(())
    /// ```
    geometric(p: A is BoundedGt01) -> i64 = kernels::random_geometric;

    /// `rng.logseries(p, size)`: the logarithmic series distribution: `k` has a probability
    /// proportional to `p**k / k`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.logseries(0.6, 10)?, [2, 4, 2, 1, 1, 6, 1, 1, 2, 2]);
    /// # Ok::<(), np::Error>(())
    /// ```
    logseries(p: A is BoundedLt01) -> i64 = kernels::random_logseries;
}

/// A distribution with a function for each precision that fills a slice.
macro_rules! fill_with_precision {
    ($self:ident, $size:ident, $function:literal, $accepted:expr, $f64:expr, $f32:expr) => {{
        let options = $size.into_draw();
        options.only($function, $accepted)?;
        let rng = &mut $self.bits;
        match is_single_precision(&options.dtype, $function)? {
            false => fill(options.size, |out: &mut [f64]| $f64(rng, out))?,
            true => {
                let size = options.size.unwrap_or_default();
                filled(&size, |out: &mut [f32]| $f32(rng, out))?
            }
        }
    }};
}

impl Generator {
    /// `rng.random(size, dtype)`: numbers from 0 up to 1, without the 1, that all have the same
    /// probability.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::random::Draw;
    /// let mut rng = np::random::default_rng(1)?;
    /// let x: f64 = rng.random(())?;
    /// assert_eq!(x, 0.5118216247002567);
    /// let a = rng.random((2, 3))?;
    /// assert_eq!(a.shape(), [2, 3]);
    /// let b = rng.random(Draw::new().size(1000).dtype(np::float32))?;
    /// assert_eq!(b.dtype(), np::float32);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// For other bounds, there is [`uniform`](Generator::uniform).
    ///
    /// # Errors
    /// If the size is negative or too large, or for other dtypes than `float64` and `float32`.
    #[track_caller]
    pub fn random<S: IntoDraw>(&mut self, size: S) -> Result<Drawn<f64, S>> {
        let values = fill_with_precision!(
            self,
            size,
            "random",
            &[],
            kernels::random_standard_uniform_fill,
            kernels::random_standard_uniform_fill_f
        );
        Ok(Outcome::of(values))
    }

    /// `rng.standard_normal(size, dtype)`: the normal distribution with the mean 0 and the standard
    /// deviation 1.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.standard_normal(3)?.round(3)?, [0.346, 0.822, 0.33]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the size is negative or too large, or for other dtypes than `float64` and `float32`.
    #[track_caller]
    pub fn standard_normal<S: IntoDraw>(&mut self, size: S) -> Result<Drawn<f64, S>> {
        let values = fill_with_precision!(
            self,
            size,
            "standard_normal",
            &[],
            kernels::random_standard_normal_fill,
            kernels::random_standard_normal_fill_f
        );
        Ok(Outcome::of(values))
    }

    /// `rng.standard_exponential(size, dtype, method)`: the exponential distribution with the
    /// scale 1.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::random::{Draw, ExponentialMethod};
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.standard_exponential(3)?.round(3)?, [1.073, 0.308, 5.375]);
    /// let slower = Draw::new().size(3).method(ExponentialMethod::Inv);
    /// assert_eq!(rng.standard_exponential(slower)?.shape(), [3]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the size is negative or too large, or for other dtypes than `float64` and `float32`.
    #[track_caller]
    pub fn standard_exponential<S: IntoDraw>(&mut self, size: S) -> Result<Drawn<f64, S>> {
        let size = size.into_draw();
        let values = match size.method.unwrap_or_default() {
            ExponentialMethod::Zig => fill_with_precision!(
                self,
                size,
                "standard_exponential",
                &["method"],
                kernels::random_standard_exponential_fill,
                kernels::random_standard_exponential_fill_f
            ),
            ExponentialMethod::Inv => fill_with_precision!(
                self,
                size,
                "standard_exponential",
                &["method"],
                kernels::random_standard_exponential_inv_fill,
                kernels::random_standard_exponential_inv_fill_f
            ),
        };
        Ok(Outcome::of(values))
    }

    /// `rng.standard_gamma(shape, size, dtype)`: the Gamma distribution with the scale 1.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.standard_gamma(2.0, 3)?.round(3)?, [2.154, 2.131, 3.13]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the shape is negative, or does not fit to the size, or for other dtypes than `float64`
    /// and `float32`.
    #[track_caller]
    pub fn standard_gamma<A: Parameter, S: IntoDraw>(
        &mut self,
        shape: A,
        size: S,
    ) -> Result<Drawn<f64, S, A>> {
        let options = size.into_draw();
        options.only("standard_gamma", &[])?;
        let rng = &mut self.bits;
        let shape = Param::<f64>::new(shape.operand())?;
        let constraint = ("shape", Constraint::NonNegative);
        let values = if is_single_precision(&options.dtype, "standard_gamma")? {
            let shape = Param::Each(shape.into_array());
            shape.check_all(constraint.0, constraint.1)?;
            Values::Array(draw_each([shape], options.size, |[shape]: [f64; 1]| {
                kernels::random_standard_gamma_f(rng, shape as f32)
            })?)
        } else {
            draw([shape], [constraint], options.size, |[shape]| {
                kernels::random_standard_gamma(rng, shape)
            })?
        };
        Ok(Outcome::of(values))
    }

    /// `rng.uniform(low, high, size)`: numbers from `low` up to `high`, without `high`, that all
    /// have the same probability.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.uniform(-1.0, 1.0, 3)?.round(3)?, [0.024, 0.901, -0.712]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If `high` is below `low`, one of them is not finite, or the shapes do not fit together.
    #[track_caller]
    pub fn uniform<A: Parameter, B: Parameter, S: Size>(
        &mut self,
        low: A,
        high: B,
        size: S,
    ) -> Result<Drawn<f64, S, A, B>> {
        let values = uniform(&mut self.bits, low.operand(), high.operand(), size, false)?;
        Ok(Outcome::of(values))
    }

    /// `rng.triangular(left, mode, right, size)`: numbers between `left` and `right`, whose density
    /// has the form of a triangle with the peak at `mode`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// // At least 2 days, probably 3, at most 10.
    /// let days = rng.triangular(2.0, 3.0, 10.0, 100_000)?;
    /// assert_eq!(days.mean(())?.round(1)?, 5.0);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the parameters are not in this order, or the shapes do not fit together.
    #[track_caller]
    pub fn triangular<A: Parameter, B: Parameter, C: Parameter, S: Size>(
        &mut self,
        left: A,
        mode: B,
        right: C,
        size: S,
    ) -> Result<Drawn<f64, S, A, B, C>> {
        let params = [left.operand(), mode.operand(), right.operand()];
        Ok(Outcome::of(triangular(&mut self.bits, params, size)?))
    }

    /// `rng.binomial(n, p, size)`: the binomial distribution, how many of `n` attempts succeed if
    /// each one has the probability `p`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.binomial(10, 0.5, 10)?, [5, 8, 3, 8, 4, 5, 6, 5, 5, 2]);
    /// // The probability that all of nine attempts fail:
    /// let failed = rng.binomial(9, 0.1, 20_000)?.equal(0).mean(())?;
    /// assert_eq!(failed.round(2)?, 0.39);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If `n` is no integer or negative, `p` is no probability, or the shapes do not fit together.
    #[track_caller]
    pub fn binomial<A: Parameter, B: Parameter, S: Size>(
        &mut self,
        n: A,
        p: B,
        size: S,
    ) -> Result<Drawn<i64, S, A, B>> {
        let Generator { bits, binomial } = self;
        let for_n = Constraint::NonNegative;
        let values = self::binomial(n.operand(), p.operand(), for_n, size, |p, n| {
            kernels::random_binomial(bits, p, n, binomial)
        })?;
        Ok(Outcome::of(values))
    }

    /// `rng.negative_binomial(n, p, size)`: the negative binomial distribution, how many attempts
    /// fail before the `n`-th one succeeds, if each one has the probability `p`. `n` can be a
    /// fraction, too.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.negative_binomial(1, 0.1, 10)?, [10, 2, 1, 8, 64, 18, 0, 15, 8, 1]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If `n` is not positive, `p` is not above 0 and up to 1, the numbers would become too large,
    /// or the shapes do not fit together.
    #[track_caller]
    pub fn negative_binomial<A: Parameter, B: Parameter, S: Size>(
        &mut self,
        n: A,
        p: B,
        size: S,
    ) -> Result<Drawn<i64, S, A, B>> {
        let params = [Param::<f64>::new(n.operand())?, Param::new(p.operand())?];
        check_negative_binomial(&params)?;
        let rng = &mut self.bits;
        let unchecked = [("", Constraint::None); 2];
        let values = draw(params, unchecked, size.into_size(), |[n, p]| {
            kernels::random_negative_binomial(rng, n, p)
        })?;
        Ok(Outcome::of(values))
    }

    /// `rng.hypergeometric(ngood, nbad, nsample, size)`: the hypergeometric distribution, how many
    /// good ones there are among `nsample` that are taken from `ngood` good and `nbad` bad ones.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// // Aces in a hand of five cards.
    /// let aces = rng.hypergeometric(4, 48, 5, 10_000)?;
    /// assert_eq!(aces.mean(())?.round(2)?, 0.39);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If a parameter is negative, there are less than `nsample` in all, there are 10⁹ good or bad
    /// ones or more, or the shapes do not fit together.
    #[track_caller]
    pub fn hypergeometric<A: Parameter, B: Parameter, C: Parameter, S: Size>(
        &mut self,
        ngood: A,
        nbad: B,
        nsample: C,
        size: S,
    ) -> Result<Drawn<i64, S, A, B, C>> {
        let params = [ngood.operand(), nbad.operand(), nsample.operand()];
        let rng = &mut self.bits;
        let values = hypergeometric(params, size, false, |[good, bad, sample]| {
            random_hypergeometric(rng, good, bad, sample)
        })?;
        Ok(Outcome::of(values))
    }
}
