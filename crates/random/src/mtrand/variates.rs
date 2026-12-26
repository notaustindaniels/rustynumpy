//! The methods of `RandomState` that draw from a distribution.

use rustynumpy_core::array::NdArray;
use rustynumpy_core::bail;
use rustynumpy_core::dtype::DType;
use rustynumpy_core::error::{Error, Result};
use rustynumpy_core::operand::{Operand, WeakScalar};

use rustynumpy_core::args::Casting;

use super::{Draws, MultivariateNormalOpts, RandomState};
use crate::common::{
    self, Argument, Constraint as C, Drawn, MultivariateNormalMethod, Normal, Param, Size,
    distributions, draws, fills,
};
use crate::dist::{self, legacy};
use crate::generator::{alphas, was_rounded};

/// The methods for distributions with ordinary parameters. The first word of each says what draws:
/// `uniform` a function of `dist::legacy` that needs only bits, `gauss` one that needs normal
/// variates, too, and `shared` one that `Generator` uses as well, with the function for the whole
/// call.
macro_rules! variates {
    ($(
        $(#[$doc:meta])*
        $kind:ident $name:ident($($param:ident $(: $limit:ident)?),*) $(= $function:path)?;
    )*) => {
        impl RandomState {$(
            $(#[$doc])*
            pub fn $name(
                &self,
                $($param: impl Into<Operand>,)*
                size: impl Into<Size>,
            ) -> Result<NdArray> {
                $(let $param = $param.into();)*
                let size = size.into();
                let stream = Draws::new(self);
                variates!(
                    @$kind stream; size; $name; $($param $(: $limit)?),*; $($function)?
                ).map(Drawn::into_array)
            }
        )*}
    };
    (@uniform $stream:ident; $size:ident; $name:ident; $($param:ident: $limit:ident),*;) => {
        draws(
            &$stream,
            [$(Param::new(&$param, stringify!($param), C::$limit)),*],
            $size.arg(),
            None,
            |bits, [$($param),*]| legacy::$name(bits, $($param.f()),*),
        )
    };
    (@gauss $stream:ident; $size:ident; $name:ident; $($param:ident: $limit:ident),*;) => {
        draws(
            &$stream,
            [$(Param::new(&$param, stringify!($param), C::$limit)),*],
            $size.arg(),
            None,
            |bits, [$($param),*]| {
                $stream.gauss(|saved| legacy::$name(bits, saved, $($param.f()),*))
            },
        )
    };
    (@shared $stream:ident; $size:ident; $name:ident; $($param:ident),*; $function:path) => {
        $function(&$stream, $(Some(&$param),)* $size.arg())
    };
}

variates! {
    /// The beta distribution on `[0, 1]`, with a density proportional to
    /// `x**(a - 1) * (1 - x)**(b - 1)`. Both parameters are positive.
    gauss beta(a: Positive, b: Positive);
    /// The exponential distribution with the mean `scale`.
    uniform exponential(scale: NonNegative);
    /// The exponential distribution with the mean 1.
    uniform standard_exponential();
    /// The normal distribution with the mean `loc` and the standard deviation `scale`.
    ///
    /// ```
    /// use rustynumpy_random::RandomState;
    /// let x = RandomState::new(1)?.normal(10.0, 0.5, 1000)?.to_vec::<f64>()?;
    /// let mean = x.iter().sum::<f64>() / 1000.0;
    /// assert!((mean - 10.0).abs() < 0.1);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    gauss normal(loc: None, scale: NonNegative);
    /// The gamma distribution with the scale 1.
    gauss standard_gamma(shape: NonNegative);
    /// The gamma distribution with the mean `shape * scale`.
    gauss gamma(shape: NonNegative, scale: NonNegative);
    /// The distribution of F with `dfnum` degrees of freedom of the numerator and `dfden` ones of
    /// the denominator. Both are positive.
    gauss f(dfnum: Positive, dfden: Positive);
    /// The noncentral distribution of F. `nonc`, the sum of the squares of the means, is not
    /// negative.
    gauss noncentral_f(dfnum: Positive, dfden: Positive, nonc: NonNegative);
    /// The chi-square distribution with `df` degrees of freedom: the sum of as many squares of
    /// normal variates.
    gauss chisquare(df: Positive);
    /// The noncentral chi-square distribution with the noncentrality `nonc`.
    gauss noncentral_chisquare(df: Positive, nonc: NonNegative);
    /// The distribution of Cauchy with the mode 0 and the scale 1.
    gauss standard_cauchy();
    /// Student's distribution of t with `df` degrees of freedom.
    gauss standard_t(df: Positive);
    /// The distribution of von Mises on the circle, as angles from -pi to pi: around `mu`, and the
    /// denser the larger `kappa` is.
    uniform vonmises(mu: None, kappa: NonNegative);
    /// The distribution of Pareto II or Lomax with the shape `a`. Add 1 for the classical one with
    /// the mode 1.
    uniform pareto(a: Positive);
    /// The distribution of Weibull with the shape `a` and the scale 1.
    uniform weibull(a: NonNegative);
    /// The density `a * x**(a - 1)` on `[0, 1]`.
    uniform power(a: Positive);
    /// The distribution of Laplace, exponential in both directions from `loc`.
    shared laplace(loc, scale) = distributions::laplace;
    /// The distribution of Gumbel for largest values, with the mode `loc`.
    shared gumbel(loc, scale) = distributions::gumbel;
    /// The logistic distribution with the mean `loc`.
    shared logistic(loc, scale) = distributions::logistic;
    /// The distribution of numbers whose logarithms have a normal distribution with the mean `mean`
    /// and the standard deviation `sigma`.
    gauss lognormal(mean: None, sigma: NonNegative);
    /// The distribution of Rayleigh with the mode `scale`.
    uniform rayleigh(scale: NonNegative);
    /// The distribution of Wald, also called inverse Gaussian. Both parameters are positive.
    gauss wald(mean: Positive, scale: Positive);
    /// The distribution of Poisson with the mean `lam`, as `int64`.
    shared poisson(lam) = distributions::poisson;
    /// The distribution of Zipf, whose probabilities are proportional to `k**-a`, as `int64`. `a` is
    /// larger than 1.
    uniform zipf(a: Gt1);
    /// The number of trials until the first success, each with the probability `p`, as `int64`.
    uniform geometric(p: BoundedGt01);
    /// The logarithmic series distribution, whose probabilities are proportional to `p**k / k`, as
    /// `int64`.
    uniform logseries(p: BoundedLt01);
    /// The number of failures until `n` successes, each with the probability `p`, as `int64`. `n`
    /// can be any positive number.
    gauss negative_binomial(n: Positive, p: Bounded01);
}

impl RandomState {
    /// Uniform numbers from `[0, 1)`.
    ///
    /// ```
    /// use rustynumpy_random::RandomState;
    /// let x = RandomState::new(1234567890)?.random_sample((3, 2))?;
    /// assert_eq!(x.get::<f64>(&[0, 0])?, 0.61879477158567997);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn random_sample(&self, size: impl Into<Size>) -> Result<NdArray> {
        let size = size.into();
        common::fill(&Draws::new(self), size.arg(), None, fills::Uniform).map(Drawn::into_array)
    }

    /// The same as [`random_sample`](RandomState::random_sample).
    pub fn random(&self, size: impl Into<Size>) -> Result<NdArray> {
        self.random_sample(size)
    }

    /// The same as [`random_sample`](RandomState::random_sample). In Python the dimensions are
    /// arguments of their own: `rand(3, 2)` is `rand((3, 2))` here, and `rand()` is `rand(None)`.
    pub fn rand(&self, size: impl Into<Size>) -> Result<NdArray> {
        self.random_sample(size)
    }

    /// The normal distribution with the mean 0 and the standard deviation 1.
    ///
    /// ```
    /// use rustynumpy_random::RandomState;
    /// let x = RandomState::new(0)?.standard_normal(2)?;
    /// assert_eq!(x.to_vec::<f64>()?, [1.764052345967664, 0.4001572083672233]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn standard_normal(&self, size: impl Into<Size>) -> Result<NdArray> {
        let (size, stream) = (size.into(), Draws::new(self));
        draws(&stream, [], size.arg(), None, |bits, []| {
            stream.gauss(|saved| legacy::gauss(bits, saved))
        })
        .map(Drawn::into_array)
    }

    /// The same as [`standard_normal`](RandomState::standard_normal). In Python the dimensions are
    /// arguments of their own: `randn(3, 2)` is `randn((3, 2))` here, and `randn()` is
    /// `randn(None)`.
    pub fn randn(&self, size: impl Into<Size>) -> Result<NdArray> {
        self.standard_normal(size)
    }

    /// Integers from 0 to the largest `int64`.
    pub fn tomaxint(&self, size: impl Into<Size>) -> Result<NdArray> {
        let size = size.into();
        draws(&Draws::new(self), [], size.arg(), None, |bits, []| dist::positive_i64(bits))
            .map(Drawn::into_array)
    }

    /// Uniform numbers from `[low, high)`. Rounding can make `high` itself possible, and with
    /// `high < low` the numbers are from `(high, low]`.
    ///
    /// Fails with an `OverflowError` if the difference is not finite.
    pub fn uniform(
        &self,
        low: impl Into<Operand>,
        high: impl Into<Operand>,
        size: impl Into<Size>,
    ) -> Result<NdArray> {
        let (low, high, size) = (low.into(), high.into(), size.into());
        common::uniform(&Draws::new(self), [Some(&low), Some(&high)], size.arg(), false)
            .map(Drawn::into_array)
    }

    /// The triangular distribution from `left` over the peak at `mode` to `right`.
    pub fn triangular(
        &self,
        left: impl Into<Operand>,
        mode: impl Into<Operand>,
        right: impl Into<Operand>,
        size: impl Into<Size>,
    ) -> Result<NdArray> {
        let (left, mode, right, size) = (left.into(), mode.into(), right.into(), size.into());
        common::triangular(&Draws::new(self), [&left, &mode, &right], size.arg())
            .map(Drawn::into_array)
    }

    /// The number of successes in `n` trials, each with the probability `p`, as `int64`.
    ///
    /// ```
    /// use rustynumpy_random::RandomState;
    /// let heads = RandomState::new(1)?.binomial(10, 0.5, 100)?.to_vec::<i64>()?;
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
        let params =
            [Param::new(&p, "p", C::Bounded01), Param::new(&n, "n", C::NonNegativeLong).integer()];
        self.with_binomial(|cache| {
            draws(&Draws::new(self), params, size.arg(), None, |bits, [p, n]| {
                legacy::binomial(bits, p.f(), n.i(), cache)
            })
        })
        .map(Drawn::into_array)
    }

    /// The number of good items in a sample of `nsample` ones from `ngood` good and `nbad` bad ones,
    /// as `int64`. The sample is not empty.
    pub fn hypergeometric(
        &self,
        ngood: impl Into<Operand>,
        nbad: impl Into<Operand>,
        nsample: impl Into<Operand>,
        size: impl Into<Size>,
    ) -> Result<NdArray> {
        let (ngood, nbad, nsample, size) = (ngood.into(), nbad.into(), nsample.into(), size.into());
        let constraints = [C::NonNegativeLong, C::NonNegative, C::Gte1];
        common::hypergeometric(
            &Draws::new(self),
            [&ngood, &nbad, &nsample],
            size.arg(),
            None,
            constraints,
            legacy::hypergeometric,
        )
        .map(Drawn::into_array)
    }

    /// The numbers of outcomes of each kind in `n` trials, as `int64`. The vector `pvals` has their
    /// probabilities, of which the last one counts as what the others leave. The outcomes lie on the
    /// last axis of the result, after those of `size`.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    /// use rustynumpy_random::RandomState;
    /// let dice = RandomState::new(1)?.multinomial(20, NdArray::from_vec(vec![1.0 / 6.0; 6]), 3)?;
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
        let n = long(&n)?;
        let array = Argument::to_array(&pvals, &DType::F64, Casting::Safe)?;
        if array.ndim() > 1 {
            bail!(Value, "object too deep for desired array");
        }
        let rounded = || was_rounded(&pvals);
        self.with_binomial(|cache| {
            let stream = Draws::new(self);
            common::legacy_multinomial(&stream, n, &array, rounded, size.arg(), cache)
        })
        .map(Drawn::into_array)
    }

    /// The distribution of Dirichlet: numbers from `[0, 1]` that add up to 1, one for each element
    /// of the vector `alpha`, which are positive. They lie on the last axis of the result, after
    /// those of `size`.
    ///
    /// If all elements of `alpha` are small, the results can be NaN;
    /// [`Generator::dirichlet`](crate::Generator::dirichlet) does not have this problem.
    pub fn dirichlet(&self, alpha: impl Into<Operand>, size: impl Into<Size>) -> Result<NdArray> {
        let (alpha, size) = (alpha.into(), size.into());
        let stream = Draws::new(self);
        common::legacy_dirichlet(&stream, &alphas(&alpha)?, size.arg(), |bits, alpha| {
            stream.gauss(|saved| legacy::standard_gamma(bits, saved, alpha))
        })
        .map(Drawn::into_array)
    }

    /// The normal distribution in several dimensions, with the vector `mean` of their means and the
    /// matrix `cov` of their covariances. Each variate is a row on the last axis of the result,
    /// after the axes of `size`.
    ///
    /// The variates are linear combinations of numbers from
    /// [`standard_normal`](RandomState::standard_normal). Those are the same as in NumPy, but the
    /// coefficients come from the singular value decomposition of `cov`, whose last digits, and for
    /// some matrices the signs or order of whole rows, depend on the linear algebra library that
    /// NumPy was built with. So the results of this method agree in distribution, but not bit for
    /// bit.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    /// use rustynumpy_random::RandomState;
    /// let mean = NdArray::from_vec(vec![1.0, 2.0]);
    /// let cov = NdArray::from_shape_vec((2, 2), vec![2.0, 0.5, 0.5, 1.0])?;
    /// let x = RandomState::new(1)?.multivariate_normal(&mean, &cov, (3, 4))?;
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

    /// `multivariate_normal(mean, cov, size, check_valid, tol)`. See
    /// [`multivariate_normal`](RandomState::multivariate_normal).
    pub fn multivariate_normal_with(
        &self,
        mean: &NdArray,
        cov: &NdArray,
        opts: &MultivariateNormalOpts,
    ) -> Result<NdArray> {
        let normal = Normal { mean, cov, method: MultivariateNormalMethod::Svd, legacy: true };
        normal.check()?;
        let n = mean.size();
        let mut shape = opts.size.shape().unwrap_or_default().to_vec();
        shape.push(n);
        let x = self.standard_normal(&shape)?.reshape((-1, n as isize))?;
        let made = normal.transform(&x, || Ok((opts.check_valid, opts.tol)))?;
        made.reshape(&shape[..])
    }
}

/// The argument of a function that Cython declares as `long`.
fn long(n: &Operand) -> Result<i64> {
    match n {
        Operand::Weak(WeakScalar::Complex(_)) => bail!(Type, "an integer is required"),
        Operand::Array(array) if array.ndim() > 0 => {
            bail!(Type, "only 0-dimensional arrays can be converted to Python scalars")
        }
        Operand::Array(array) if !n.is_number() => {
            let n = n.whole_numbers(array)?.first().copied().unwrap_or_default();
            i64::try_from(n)
                .map_err(|_| Error::overflow("Python int too large to convert to C long"))
        }
        _ => n.to_i64(),
    }
}
