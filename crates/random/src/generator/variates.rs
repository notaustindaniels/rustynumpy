//! The methods of `Generator` that draw from a distribution.

use rustynumpy_core::args::Casting;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::bail;
use rustynumpy_core::dtype::DType;
use rustynumpy_core::error::Result;
use rustynumpy_core::operand::{Operand, WeakScalar};
use rustynumpy_core::umath::ufuncs;

use super::{
    Generator, MultivariateHypergeometricMethod, MultivariateHypergeometricOpts,
    MultivariateNormalOpts, RandomOpts, StandardExponentialMethod, StandardExponentialOpts,
    StandardGammaOpts, StandardNormalOpts,
};
use crate::common::{
    self, Argument, Drawn, Float, Normal, Size, distributions, float_type, sample_size,
};

/// The methods for distributions with ordinary parameters.
macro_rules! variates {
    ($(
        $(#[$doc:meta])*
        $name:ident($($param:ident),*) = $function:path => $kind:ident;
    )*) => {
        impl Generator {$(
            $(#[$doc])*
            pub fn $name(
                &self,
                $($param: impl Into<Operand>,)*
                size: impl Into<Size>,
            ) -> Result<NdArray> {
                $(let $param = $param.into();)*
                let size = size.into();
                variates!(@call self $function; size; $kind; $($param),*).map(Drawn::into_array)
            }
        )*}
    };
    (@call $self:ident $function:path; $size:ident; plain; $($param:ident),*) => {
        $function(&$self.bits, $(&$param,)* $size.arg())
    };
    // Parameters with default values, which are not needed here.
    (@call $self:ident $function:path; $size:ident; optional; $($param:ident),*) => {
        $function(&$self.bits, $(Some(&$param),)* $size.arg())
    };
    (@call $self:ident $function:path; $size:ident; second; $first:ident, $second:ident) => {
        $function(&$self.bits, &$first, Some(&$second), $size.arg())
    };
    (@call $self:ident $function:path; $size:ident; array; $($param:ident),*) => {
        $function(&$self.bits, [$(&$param),*], $size.arg())
    };
}

variates! {
    /// The beta distribution on `[0, 1]`, with a density proportional to
    /// `x**(a - 1) * (1 - x)**(b - 1)`. Both parameters are positive.
    beta(a, b) = distributions::beta => plain;
    /// The exponential distribution with the mean `scale`.
    exponential(scale) = distributions::exponential => optional;
    /// The normal distribution with the mean `loc` and the standard deviation `scale`.
    ///
    /// ```
    /// use rustynumpy_random::default_rng;
    /// let x = default_rng(1)?.normal(10.0, 0.5, 1000)?.to_vec::<f64>()?;
    /// let mean = x.iter().sum::<f64>() / 1000.0;
    /// assert!((mean - 10.0).abs() < 0.1);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    normal(loc, scale) = distributions::normal => optional;
    /// The gamma distribution with the mean `shape * scale`.
    gamma(shape, scale) = distributions::gamma => second;
    /// The distribution of F with `dfnum` degrees of freedom of the numerator and `dfden` ones of
    /// the denominator. Both are positive.
    f(dfnum, dfden) = distributions::f => plain;
    /// The noncentral distribution of F. `nonc`, the sum of the squares of the means, is not
    /// negative.
    noncentral_f(dfnum, dfden, nonc) = distributions::noncentral_f => plain;
    /// The chi-square distribution with `df` degrees of freedom: the sum of as many squares of
    /// normal variates.
    chisquare(df) = distributions::chisquare => plain;
    /// The noncentral chi-square distribution with the noncentrality `nonc`.
    noncentral_chisquare(df, nonc) = distributions::noncentral_chisquare => plain;
    /// The distribution of Cauchy with the mode 0 and the scale 1.
    standard_cauchy() = distributions::standard_cauchy => plain;
    /// Student's distribution of t with `df` degrees of freedom.
    standard_t(df) = distributions::standard_t => plain;
    /// The distribution of von Mises on the circle, as angles from -pi to pi: around `mu`, and the
    /// denser the larger `kappa` is.
    vonmises(mu, kappa) = distributions::vonmises => plain;
    /// The distribution of Pareto II or Lomax with the shape `a`. Add 1 for the classical one with
    /// the mode 1.
    pareto(a) = distributions::pareto => plain;
    /// The distribution of Weibull with the shape `a` and the scale 1.
    weibull(a) = distributions::weibull => plain;
    /// The density `a * x**(a - 1)` on `[0, 1]`.
    power(a) = distributions::power => plain;
    /// The distribution of Laplace, exponential in both directions from `loc`.
    laplace(loc, scale) = distributions::laplace => optional;
    /// The distribution of Gumbel for largest values, with the mode `loc`.
    gumbel(loc, scale) = distributions::gumbel => optional;
    /// The logistic distribution with the mean `loc`.
    logistic(loc, scale) = distributions::logistic => optional;
    /// The distribution of numbers whose logarithms have a normal distribution with the mean `mean`
    /// and the standard deviation `sigma`.
    lognormal(mean, sigma) = distributions::lognormal => optional;
    /// The distribution of Rayleigh with the mode `scale`.
    rayleigh(scale) = distributions::rayleigh => optional;
    /// The distribution of Wald or inverse Gaussian distribution. Both parameters are positive.
    wald(mean, scale) = distributions::wald => plain;
    /// The triangular distribution from `left` over the peak at `mode` to `right`.
    ///
    /// ```
    /// use rustynumpy_random::default_rng;
    /// let rng = default_rng(1)?;
    /// assert!(rng.triangular(-3.0, 0.0, 8.0, None)?.item::<f64>()? < 8.0);
    /// let error = rng.triangular(1.0, 0.0, 8.0, None).unwrap_err();
    /// assert_eq!(error.to_string(), "left > mode");
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    triangular(left, mode, right) = common::triangular => array;
    /// The distribution of Poisson with the mean `lam`, as `int64`.
    poisson(lam) = distributions::poisson => optional;
    /// The distribution of Zipf, whose probabilities are proportional to `k**-a`, as `int64`. `a` is
    /// larger than 1.
    zipf(a) = distributions::zipf => plain;
    /// The number of trials until the first success, each with the probability `p`, as `int64`.
    geometric(p) = distributions::geometric => plain;
    /// The logarithmic series distribution, whose probabilities are proportional to `p**k / k`, as
    /// `int64`.
    logseries(p) = distributions::logseries => plain;
    /// The number of failures until `n` successes, each with the probability `p`, as `int64`. `n`
    /// can be any positive number.
    negative_binomial(n, p) = common::negative_binomial => array;
    /// The number of good items in a sample of `nsample` ones from `ngood` good and `nbad` bad ones,
    /// as `int64`. The first two are less than 1e9.
    hypergeometric(ngood, nbad, nsample) = distributions::hypergeometric => array;
}

/// The argument `dtype` of methods that can draw `float32`.
fn float(given: &Option<DType>, method: &str) -> Result<Float> {
    given.as_ref().map_or(Ok(Float::Double), |dtype| float_type(dtype, method))
}

impl Generator {
    /// Uniform numbers from `[0, 1)`.
    ///
    /// ```
    /// use rustynumpy_random::default_rng;
    /// assert_eq!(default_rng(12345)?.random(2)?.to_vec::<f64>()?, [
    ///     0.22733602246716966,
    ///     0.31675833970975287,
    /// ]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn random(&self, size: impl Into<Size>) -> Result<NdArray> {
        self.random_with(&RandomOpts { size: size.into(), ..Default::default() })
    }

    /// `random(size, dtype, out)`: of `float64` or `float32`, and into an array.
    ///
    /// ```
    /// use rustynumpy_core::{DType, NdArray};
    /// use rustynumpy_random::{default_rng, generator::RandomOpts};
    /// let out = NdArray::zeros((2, 3), DType::F32)?;
    /// let opts =
    ///     RandomOpts { dtype: Some(DType::F32), out: Some(out.clone()), ..Default::default() };
    /// default_rng(1)?.random_with(&opts)?;
    /// assert!(out.to_vec::<f32>()?.iter().all(|&x| 0.0 < x && x < 1.0));
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn random_with(&self, opts: &RandomOpts) -> Result<NdArray> {
        let float = float(&opts.dtype, "random")?;
        distributions::random(&self.bits, opts.size.arg(), float, opts.out.as_ref())
            .map(Drawn::into_array)
    }

    /// The normal distribution with the mean 0 and the standard deviation 1.
    pub fn standard_normal(&self, size: impl Into<Size>) -> Result<NdArray> {
        self.standard_normal_with(&StandardNormalOpts { size: size.into(), ..Default::default() })
    }

    /// `standard_normal(size, dtype, out)`
    pub fn standard_normal_with(&self, opts: &StandardNormalOpts) -> Result<NdArray> {
        let float = float(&opts.dtype, "standard_normal")?;
        distributions::standard_normal(&self.bits, opts.size.arg(), float, opts.out.as_ref())
            .map(Drawn::into_array)
    }

    /// The exponential distribution with the mean 1.
    pub fn standard_exponential(&self, size: impl Into<Size>) -> Result<NdArray> {
        let opts = StandardExponentialOpts { size: size.into(), ..Default::default() };
        self.standard_exponential_with(&opts)
    }

    /// `standard_exponential(size, dtype, method, out)`
    pub fn standard_exponential_with(&self, opts: &StandardExponentialOpts) -> Result<NdArray> {
        let float = float(&opts.dtype, "standard_exponential")?;
        let inversion = opts.method == StandardExponentialMethod::Inv;
        let (size, out) = (opts.size.arg(), opts.out.as_ref());
        distributions::standard_exponential(&self.bits, size, float, inversion, out)
            .map(Drawn::into_array)
    }

    /// The gamma distribution with the scale 1.
    pub fn standard_gamma(
        &self,
        shape: impl Into<Operand>,
        size: impl Into<Size>,
    ) -> Result<NdArray> {
        let opts = StandardGammaOpts { size: size.into(), ..Default::default() };
        self.standard_gamma_with(shape, &opts)
    }

    /// `standard_gamma(shape, size, dtype, out)`
    pub fn standard_gamma_with(
        &self,
        shape: impl Into<Operand>,
        opts: &StandardGammaOpts,
    ) -> Result<NdArray> {
        let float = float(&opts.dtype, "standard_gamma")?;
        let (shape, size, out) = (shape.into(), opts.size.arg(), opts.out.as_ref());
        distributions::standard_gamma(&self.bits, &shape, size, float, out).map(Drawn::into_array)
    }

    /// Uniform numbers from `[low, high)`. Rounding can make `high` itself possible.
    ///
    /// ```
    /// use rustynumpy_random::default_rng;
    /// let x = default_rng(1)?.uniform(-1.0, 1.0, (2, 2))?;
    /// assert!(x.to_vec::<f64>()?.iter().all(|x| x.abs() <= 1.0));
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn uniform(
        &self,
        low: impl Into<Operand>,
        high: impl Into<Operand>,
        size: impl Into<Size>,
    ) -> Result<NdArray> {
        let (low, high, size) = (low.into(), high.into(), size.into());
        common::uniform(&self.bits, [Some(&low), Some(&high)], size.arg(), true)
            .map(Drawn::into_array)
    }

    /// The number of successes in `n` trials, each with the probability `p`, as `int64`.
    ///
    /// ```
    /// use rustynumpy_random::default_rng;
    /// let heads = default_rng(1)?.binomial(10, 0.5, 100)?.to_vec::<i64>()?;
    /// assert!(heads.iter().all(|n| (0..=10).contains(n)));
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn binomial(
        &self,
        n: impl Into<Operand>,
        p: impl Into<Operand>,
        size: impl Into<Size>,
    ) -> Result<NdArray> {
        let (n, p, size) = (n.into(), p.into(), size.into());
        self.with_binomial(|cache| distributions::binomial(&self.bits, &n, &p, size.arg(), cache))
            .map(Drawn::into_array)
    }

    /// The numbers of outcomes of each kind in `n` trials, as `int64`. The last axis of `pvals` has
    /// their probabilities, of which the last one counts as what the others leave. The result has
    /// the same last axis after those of `size`.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    /// use rustynumpy_random::default_rng;
    /// let dice = default_rng(1)?.multinomial(20, NdArray::from_vec(vec![1.0 / 6.0; 6]), 3)?;
    /// assert_eq!(dice.shape(), [3, 6]);
    /// assert_eq!(dice.to_vec::<i64>()?.iter().sum::<i64>(), 60);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn multinomial(
        &self,
        n: impl Into<Operand>,
        pvals: impl Into<Operand>,
        size: impl Into<Size>,
    ) -> Result<NdArray> {
        let (n, pvals, size) = (n.into(), pvals.into(), size.into());
        self.with_binomial(|cache| {
            let rounded = || was_rounded(&pvals);
            common::multinomial(&self.bits, &n, &pvals, rounded, size.arg(), cache)
        })
        .map(Drawn::into_array)
    }

    /// The numbers of items of each color in a sample of `nsample` items, of which there are
    /// `colors[i]` ones with the color `i`. Both are integers, and the result has the type `int64`.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    /// use rustynumpy_random::default_rng;
    /// let colors = NdArray::from_vec(vec![16, 8, 4]);
    /// let sample = default_rng(1)?.multivariate_hypergeometric(colors, 6, (2, 2))?;
    /// assert_eq!(sample.shape(), [2, 2, 3]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn multivariate_hypergeometric(
        &self,
        colors: impl Into<Operand>,
        nsample: impl Into<Operand>,
        size: impl Into<Size>,
    ) -> Result<NdArray> {
        let opts = MultivariateHypergeometricOpts { size: size.into(), ..Default::default() };
        self.multivariate_hypergeometric_with(colors, nsample, &opts)
    }

    /// `multivariate_hypergeometric(colors, nsample, size, method)`
    pub fn multivariate_hypergeometric_with(
        &self,
        colors: impl Into<Operand>,
        nsample: impl Into<Operand>,
        opts: &MultivariateHypergeometricOpts,
    ) -> Result<NdArray> {
        let nsample = nsample.into();
        let Some(nsample) = super::sampling::index(&nsample)? else {
            bail!(Value, "nsample must be an integer");
        };
        let nsample = sample_size(nsample)?;
        let colors = colors.into().to_array()?;
        let count = opts.method == MultivariateHypergeometricMethod::Count;
        let size = opts.size.arg();
        common::multivariate_hypergeometric(&self.bits, Some(&colors), nsample, size, count)
            .map(Drawn::into_array)
    }

    /// The distribution of Dirichlet: numbers from `[0, 1]` that add up to 1, one for each element
    /// of the vector `alpha`. They lie on the last axis of the result, after those of `size`.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    /// use rustynumpy_random::default_rng;
    /// let alpha = NdArray::from_vec(vec![10.0, 5.0, 3.0]);
    /// let parts = default_rng(1)?.dirichlet(alpha, None)?.to_vec::<f64>()?;
    /// assert!((parts.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn dirichlet(&self, alpha: impl Into<Operand>, size: impl Into<Size>) -> Result<NdArray> {
        let (alpha, size) = (alpha.into(), size.into());
        let array = alphas(&alpha)?;
        common::dirichlet(&self.bits, &array, size.arg()).map(Drawn::into_array)
    }

    /// The normal distribution in several dimensions, with the vector `mean` of their means and the
    /// matrix `cov` of their covariances. Each variate is a row on the last axis of the result,
    /// after the axes of `size`.
    ///
    /// The variates are linear combinations of numbers from
    /// [`standard_normal`](Generator::standard_normal). Those are the same as in NumPy, but the
    /// coefficients come from a matrix decomposition, whose last digits, and for some matrices the
    /// signs or order of whole rows, depend on the linear algebra library that NumPy was built with.
    /// So the results of this method agree in distribution, but not bit for bit.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    /// use rustynumpy_random::default_rng;
    /// let mean = NdArray::from_vec(vec![1.0, 2.0]);
    /// let cov = NdArray::from_shape_vec((2, 2), vec![2.0, 0.5, 0.5, 1.0])?;
    /// let x = default_rng(1)?.multivariate_normal(&mean, &cov, (3, 4))?;
    /// assert_eq!(x.shape(), [3, 4, 2]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn multivariate_normal(
        &self,
        mean: &NdArray,
        cov: &NdArray,
        size: impl Into<Size>,
    ) -> Result<NdArray> {
        let opts = MultivariateNormalOpts { size: size.into(), ..Default::default() };
        self.multivariate_normal_with(mean, cov, &opts)
    }

    /// `multivariate_normal(mean, cov, size, check_valid, tol, method)`. See
    /// [`multivariate_normal`](Generator::multivariate_normal).
    pub fn multivariate_normal_with(
        &self,
        mean: &NdArray,
        cov: &NdArray,
        opts: &MultivariateNormalOpts,
    ) -> Result<NdArray> {
        let normal = Normal { mean, cov, method: opts.method, legacy: false };
        normal.check()?;
        let n = mean.size();
        let mut shape = opts.size.shape().unwrap_or_default().to_vec();
        shape.push(n);
        let x = self.standard_normal(&shape)?.reshape((-1, n as isize))?;
        let made = normal.transform(&x, || Ok((opts.check_valid, opts.tol)))?;
        made.reshape(&shape[..])
    }
}

/// The parameters of `dirichlet` as a vector of `float64`.
pub(crate) fn alphas(alpha: &Operand) -> Result<NdArray> {
    let array = match alpha {
        Operand::Weak(value) => {
            let class = match value {
                WeakScalar::Int(_) => "int",
                WeakScalar::Float(_) => "float",
                WeakScalar::Complex(_) => "complex",
            };
            bail!(Type, "object of type '{class}' has no len()");
        }
        Operand::Array(array) if array.ndim() == 0 => bail!(Type, "len() of unsized object"),
        Operand::Array(_) => Argument::to_array(alpha, &DType::F64, Casting::Safe)?,
    };
    if array.ndim() > 1 {
        bail!(Value, "object too deep for desired array");
    }
    Ok(array)
}

/// Is the sum of probabilities that are not of type `float64` right in their own precision?
pub(crate) fn was_rounded(pvals: &Operand) -> Result<bool> {
    let Operand::Array(pvals) = pvals else { return Ok(false) };
    if !pvals.dtype().num().is_float() || pvals.dtype().is_equivalent(&DType::F64) {
        return Ok(false);
    }
    let sum = ufuncs::ADD.reduce(&pvals.reshape(-1)?, 0)?;
    // 1.0001 works for float16 and float32.
    rustynumpy_core::umath::less(&sum, 1.0001)?.item::<bool>()
}
