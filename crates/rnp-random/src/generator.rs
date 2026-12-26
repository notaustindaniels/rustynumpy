//! `numpy.random.Generator` for Rust programs.
//!
//! Ported from the methods of `numpy/random/_generator.pyx`.

use std::ops::{Range, RangeInclusive};

use crate::bitgen::{BitGen, SeedableBitGen};
use crate::bounded::{
    BitBuffer, BoundedInt, check_integer_bounds, random_bounded, random_bytes, to_i128,
};
use crate::constraints::{
    Constraint, check_hypergeometric, check_multinomial_pvals, check_negative_binomial,
    check_triangular, check_uniform,
};
use crate::distributions::*;
use crate::error::{RandomError, Result};
use crate::hypergeometric::{
    MvhgMethod, check_multivariate_hypergeometric, random_hypergeometric,
    random_multivariate_hypergeometric_count, random_multivariate_hypergeometric_marginals,
};
use crate::multivariate::{random_dirichlet, transform_multivariate_normal};
use crate::pcg64::Pcg64;
use crate::sampling::{self, ChoiceOptions};
use crate::seed_sequence::{IntoSeedSequence, SeedSequence};
use crate::size::Size;

/// Creates a [`Generator`] with NumPy's default bit generator, PCG64, like
/// `numpy.random.default_rng`.
///
/// The seed can be any non-negative integer, a sequence of such, a
/// [`SeedSequence`], or `()` for entropy from the operating system.
///
/// ```
/// use rnp_random::default_rng;
///
/// let mut rng = default_rng(12345);
/// assert_eq!(
///     rng.random(3),
///     [0.22733602246716966, 0.31675833970975287, 0.7973654573327341]
/// );
/// ```
///
/// # Panics
/// If the seed is negative.
pub fn default_rng(seed: impl IntoSeedSequence) -> Generator<Pcg64> {
    Generator::seeded(seed)
}

/// Draws variates of many distributions from a bit generator.
///
/// The methods have the names, the parameters and the streams of
/// `numpy.random.Generator`: the same calls after the same seed yield the same
/// numbers. The last argument, a [`Size`], tells how many. Methods return an
/// error with NumPy's message if a parameter is invalid.
///
/// ```
/// use rnp_random::{ChoiceOptions, Generator, Philox, default_rng};
///
/// let mut rng = default_rng(12345);
/// assert_eq!(rng.integers(0..10, 10)?, [6, 2, 7, 3, 2, 7, 6, 6, 9, 3]);
/// let x: f64 = rng.normal(100.0, 15.0, ())?;
/// let mut buffer = [0.0; 4];
/// rng.gamma(2.5, 1.0, &mut buffer)?;
/// let hand = rng.choice(
///     &["a", "b", "c", "d"],
///     2,
///     ChoiceOptions { replace: false, ..Default::default() },
/// )?;
///
/// let mut other: Generator<Philox> = Generator::seeded([1, 2, 3]);
/// assert_eq!(other.poisson(-1.0, ()).unwrap_err().message(), "lam < 0 or lam is NaN");
/// # Ok::<(), rnp_random::RandomError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Generator<B = Pcg64> {
    bit_generator: B,
    binomial: BinomialCache,
    seed_sequence: Option<SeedSequence>,
}

/// The range of [`Generator::integers`] and
/// [`RandomState::randint`](crate::RandomState::randint): `low..high` or
/// `low..=high`.
///
/// The type of the bounds is that of the results and corresponds to the `dtype`
/// argument in NumPy, which affects the stream.
pub trait IntegerRange<T: BoundedInt> {
    /// Checks the range and returns its first and its last element.
    fn bounds(self) -> Result<(T, T)>;
}

impl<T: BoundedInt> IntegerRange<T> for Range<T> {
    fn bounds(self) -> Result<(T, T)> {
        check_integer_bounds(to_i128(self.start), to_i128(self.end), false)
    }
}

impl<T: BoundedInt> IntegerRange<T> for RangeInclusive<T> {
    fn bounds(self) -> Result<(T, T)> {
        check_integer_bounds(to_i128(*self.start()), to_i128(*self.end()), true)
    }
}

/// Defines methods that check their parameters and then call a sampler with the
/// bit generator that `$source` evaluates to.
macro_rules! distributions {
    ($self:ident => $source:expr;
     $($(#[$doc:meta])* $name:ident($($p:ident: $constraint:ident),+) -> $t:ty = $sampler:path;)*
    ) => {$(
        $(#[$doc])*
        pub fn $name<S: Size<$t>>(&mut $self, $($p: f64,)+ size: S) -> Result<S::Output> {
            $(Constraint::$constraint.check(stringify!($p), $p)?;)+
            let source = $source;
            Ok(size.generate(|| $sampler(source, $($p),+)))
        }
    )*};
}
pub(crate) use distributions;

/// The number of elements of a matrix.
pub(crate) fn matrix_len(rows: usize, columns: usize) -> usize {
    rows.checked_mul(columns).expect("the result is too large")
}

impl<B: SeedableBitGen> Generator<B> {
    /// Creates the generator `Generator(B(seed))`. See [`default_rng`] for the
    /// possible seeds.
    ///
    /// # Panics
    /// If the seed is negative.
    pub fn seeded(seed: impl IntoSeedSequence) -> Generator<B> {
        let seed_sequence = seed.into_seed_sequence();
        Generator {
            seed_sequence: Some(seed_sequence.clone()),
            ..Generator::new(B::from_seed_sequence(&seed_sequence))
        }
    }

    /// Creates `n` independent generators, for example one for each thread.
    ///
    /// Fails if this generator was not created from a seed.
    pub fn spawn(&mut self, n: usize) -> Result<Vec<Generator<B>>> {
        let Some(seed_sequence) = &mut self.seed_sequence else {
            return Err(RandomError::type_error(
                "The underlying SeedSequence does not implement spawning.",
            ));
        };
        let children = seed_sequence.spawn(n)?;
        Ok(children.into_iter().map(Generator::seeded).collect())
    }
}

impl<B> Generator<B> {
    /// Wraps a bit generator.
    pub fn new(bit_generator: B) -> Generator<B> {
        Generator {
            bit_generator,
            binomial: BinomialCache::default(),
            seed_sequence: None,
        }
    }

    /// The underlying bit generator.
    pub fn bit_generator(&self) -> &B {
        &self.bit_generator
    }

    /// The underlying bit generator, for example to change its state.
    pub fn bit_generator_mut(&mut self) -> &mut B {
        &mut self.bit_generator
    }

    /// Unwraps the bit generator.
    pub fn into_bit_generator(self) -> B {
        self.bit_generator
    }

    /// The seed sequence, if the generator was created from a seed.
    pub fn seed_sequence(&self) -> Option<&SeedSequence> {
        self.seed_sequence.as_ref()
    }
}

/// Uniform and other distributions without parameters.
impl<B: BitGen> Generator<B> {
    /// Doubles, uniform on `[0, 1)`.
    pub fn random<S: Size<f64>>(&mut self, size: S) -> S::Output {
        size.generate(|| random_standard_uniform(&mut self.bit_generator))
    }

    /// Floats, uniform on `[0, 1)`: `random(dtype=np.float32)`.
    pub fn random_f32<S: Size<f32>>(&mut self, size: S) -> S::Output {
        size.generate(|| random_standard_uniform_f(&mut self.bit_generator))
    }

    /// The normal distribution with mean 0 and standard deviation 1.
    pub fn standard_normal<S: Size<f64>>(&mut self, size: S) -> S::Output {
        size.generate(|| random_standard_normal(&mut self.bit_generator))
    }

    /// The standard normal distribution in single precision.
    pub fn standard_normal_f32<S: Size<f32>>(&mut self, size: S) -> S::Output {
        size.generate(|| random_standard_normal_f(&mut self.bit_generator))
    }

    /// The exponential distribution with mean 1.
    pub fn standard_exponential<S: Size<f64>>(&mut self, size: S) -> S::Output {
        size.generate(|| random_standard_exponential(&mut self.bit_generator))
    }

    /// The standard exponential distribution in single precision.
    pub fn standard_exponential_f32<S: Size<f32>>(&mut self, size: S) -> S::Output {
        size.generate(|| random_standard_exponential_f(&mut self.bit_generator))
    }

    /// The exponential distribution by inversion:
    /// `standard_exponential(method="inv")`.
    pub fn standard_exponential_inv<S: Size<f64>>(&mut self, size: S) -> S::Output {
        size.generate(|| {
            let mut x = [0.0];
            random_standard_exponential_inv_fill(&mut self.bit_generator, &mut x);
            x[0]
        })
    }

    /// The exponential distribution by inversion, in single precision.
    pub fn standard_exponential_inv_f32<S: Size<f32>>(&mut self, size: S) -> S::Output {
        size.generate(|| {
            let mut x = [0.0];
            random_standard_exponential_inv_fill_f(&mut self.bit_generator, &mut x);
            x[0]
        })
    }

    /// The Cauchy or Lorentz distribution with mode 0 and scale 1.
    pub fn standard_cauchy<S: Size<f64>>(&mut self, size: S) -> S::Output {
        size.generate(|| random_standard_cauchy(&mut self.bit_generator))
    }

    /// Random bytes.
    pub fn bytes(&mut self, length: usize) -> Vec<u8> {
        let mut out = vec![0; length];
        random_bytes(&mut self.bit_generator, &mut out);
        out
    }
}

/// Univariate distributions.
impl<B: BitGen> Generator<B> {
    distributions! { self => &mut self.bit_generator;
        /// The beta distribution on `[0, 1]`, `a > 0` and `b > 0`.
        beta(a: Positive, b: Positive) -> f64 = random_beta;
        /// The chi-square distribution with `df > 0` degrees of freedom.
        chisquare(df: Positive) -> f64 = random_chisquare;
        /// The exponential distribution with mean `scale >= 0`.
        exponential(scale: NonNegative) -> f64 = random_exponential;
        /// The F distribution with `dfnum > 0` and `dfden > 0` degrees of
        /// freedom.
        f(dfnum: Positive, dfden: Positive) -> f64 = random_f;
        /// The gamma distribution, `shape >= 0` and `scale >= 0`.
        gamma(shape: NonNegative, scale: NonNegative) -> f64 = random_gamma;
        /// The Gumbel distribution with mode `loc`, `scale >= 0`.
        gumbel(loc: None, scale: NonNegative) -> f64 = random_gumbel;
        /// The Laplace or double exponential distribution with mean `loc`,
        /// `scale >= 0`.
        laplace(loc: None, scale: NonNegative) -> f64 = random_laplace;
        /// The logistic distribution with mean `loc`, `scale >= 0`.
        logistic(loc: None, scale: NonNegative) -> f64 = random_logistic;
        /// The log-normal distribution; `mean` and `sigma >= 0` describe the
        /// underlying normal distribution.
        lognormal(mean: None, sigma: NonNegative) -> f64 = random_lognormal;
        /// The noncentral chi-square distribution, `df > 0` and `nonc >= 0`.
        noncentral_chisquare(df: Positive, nonc: NonNegative) -> f64 = random_noncentral_chisquare;
        /// The noncentral F distribution, `dfnum > 0`, `dfden > 0` and
        /// `nonc >= 0`.
        noncentral_f(dfnum: Positive, dfden: Positive, nonc: NonNegative) -> f64
            = random_noncentral_f;
        /// The normal distribution with mean `loc` and standard deviation
        /// `scale >= 0`.
        normal(loc: None, scale: NonNegative) -> f64 = random_normal;
        /// The Pareto II or Lomax distribution with shape `a > 0`.
        pareto(a: Positive) -> f64 = random_pareto;
        /// The power distribution on `[0, 1]` with density `a * x**(a - 1)`,
        /// `a > 0`.
        power(a: Positive) -> f64 = random_power;
        /// The Rayleigh distribution with mode `scale >= 0`.
        rayleigh(scale: NonNegative) -> f64 = random_rayleigh;
        /// The gamma distribution with `scale` 1, `shape >= 0`.
        standard_gamma(shape: NonNegative) -> f64 = random_standard_gamma;
        /// Student's t distribution with `df > 0` degrees of freedom.
        standard_t(df: Positive) -> f64 = random_standard_t;
        /// The von Mises or circular normal distribution on `[-pi, pi]` with
        /// mode `mu` and concentration `kappa >= 0`.
        vonmises(mu: None, kappa: NonNegative) -> f64 = random_vonmises;
        /// The Wald or inverse Gaussian distribution, `mean > 0` and
        /// `scale > 0`.
        wald(mean: Positive, scale: Positive) -> f64 = random_wald;
        /// The Weibull distribution with shape `a >= 0`.
        weibull(a: NonNegative) -> f64 = random_weibull;
        /// The geometric distribution: the number of trials up to the first
        /// success, which has the probability `0 < p <= 1`.
        geometric(p: BoundedGt01) -> i64 = random_geometric;
        /// The logarithmic series distribution, `0 <= p < 1`.
        logseries(p: BoundedLt01) -> i64 = random_logseries;
        /// The Poisson distribution with mean `lam >= 0`.
        poisson(lam: Poisson) -> i64 = random_poisson;
        /// The Zipf or zeta distribution with exponent `a > 1`.
        zipf(a: Gt1) -> i64 = random_zipf;
    }

    /// The gamma distribution with `scale` 1 in single precision, `shape >= 0`.
    pub fn standard_gamma_f32<S: Size<f32>>(&mut self, shape: f32, size: S) -> Result<S::Output> {
        Constraint::NonNegative.check("shape", shape as f64)?;
        Ok(size.generate(|| random_standard_gamma_f(&mut self.bit_generator, shape)))
    }

    /// The uniform distribution on `[low, high)`.
    pub fn uniform<S: Size<f64>>(&mut self, low: f64, high: f64, size: S) -> Result<S::Output> {
        let range = check_uniform(low, high)?;
        Ok(size.generate(|| random_uniform(&mut self.bit_generator, low, range)))
    }

    /// The triangular distribution with the given corners,
    /// `left <= mode <= right` and `left != right`.
    pub fn triangular<S: Size<f64>>(
        &mut self,
        left: f64,
        mode: f64,
        right: f64,
        size: S,
    ) -> Result<S::Output> {
        check_triangular([(left, mode, right)])?;
        Ok(size.generate(|| random_triangular(&mut self.bit_generator, left, mode, right)))
    }

    /// The binomial distribution: the number of successes in `n >= 0` trials
    /// with probability `0 <= p <= 1`.
    pub fn binomial<S: Size<i64>>(&mut self, n: i64, p: f64, size: S) -> Result<S::Output> {
        Constraint::Bounded01.check("p", p)?;
        Constraint::NonNegative.check("n", n as f64)?;
        Ok(size.generate(|| random_binomial(&mut self.bit_generator, p, n, &mut self.binomial)))
    }

    /// The negative binomial distribution: the number of failures before the
    /// `n`-th success, which has the probability `0 < p <= 1`. `n > 0` need not
    /// be an integer.
    pub fn negative_binomial<S: Size<i64>>(
        &mut self,
        n: f64,
        p: f64,
        size: S,
    ) -> Result<S::Output> {
        check_negative_binomial(n, p)?;
        Ok(size.generate(|| random_negative_binomial(&mut self.bit_generator, n, p)))
    }

    /// The hypergeometric distribution: the number of good items among
    /// `nsample` drawn without replacement from `ngood + nbad` items.
    pub fn hypergeometric<S: Size<i64>>(
        &mut self,
        ngood: i64,
        nbad: i64,
        nsample: i64,
        size: S,
    ) -> Result<S::Output> {
        check_hypergeometric([(ngood, nbad, nsample)])?;
        Ok(size.generate(|| random_hypergeometric(&mut self.bit_generator, ngood, nbad, nsample)))
    }

    /// Integers, uniform on a range such as `0..10` or `1..=6`. An empty range
    /// is an error unless `size` is zero.
    pub fn integers<T: BoundedInt, S: Size<T>>(
        &mut self,
        range: impl IntegerRange<T>,
        size: S,
    ) -> Result<S::Output> {
        if size.count() == 0 {
            // NumPy does not look at the range then.
            return Ok(size.generate(|| T::MIN));
        }
        let (low, high) = range.bounds()?;
        let mut buffer = BitBuffer::default();
        Ok(
            size.generate(|| {
                random_bounded(&mut self.bit_generator, low, high, false, &mut buffer)
            }),
        )
    }
}

/// Permutations and samples of a population.
impl<B: BitGen> Generator<B> {
    /// Draws elements of `items`. See [`ChoiceOptions`] for the keyword
    /// arguments.
    pub fn choice<T: Clone, S: Size<T>>(
        &mut self,
        items: &[T],
        size: S,
        options: ChoiceOptions,
    ) -> Result<S::Output> {
        if items.is_empty() && size.count() != 0 {
            return Err(RandomError::value(
                "a cannot be empty unless no samples are taken",
            ));
        }
        let mut indices = vec![0; size.count()];
        sampling::choice(&mut self.bit_generator, items.len(), &options, &mut indices)?;
        Ok(pick(items, &indices, size))
    }

    /// Draws elements of `0..pop_size`: `choice` with an integer for `a`.
    pub fn choice_indices<S: Size<i64>>(
        &mut self,
        pop_size: usize,
        size: S,
        options: ChoiceOptions,
    ) -> Result<S::Output> {
        let mut indices = vec![0; size.count()];
        sampling::choice(&mut self.bit_generator, pop_size, &options, &mut indices)?;
        let mut indices = indices.into_iter();
        Ok(size.generate(|| indices.next().unwrap_or_default()))
    }

    /// Shuffles a slice in place.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        sampling::shuffle(&mut self.bit_generator, items);
    }

    /// The integers `0..n` in random order: `permutation` of an integer.
    pub fn permutation(&mut self, n: usize) -> Vec<i64> {
        sampling::permutation(&mut self.bit_generator, n)
    }

    /// A shuffled copy: `permutation` or `permuted` of a sequence.
    pub fn permuted<T: Clone>(&mut self, items: &[T]) -> Vec<T> {
        let mut items = items.to_vec();
        self.shuffle(&mut items);
        items
    }
}

/// Clones the items at the given positions, one for each variate of `size`.
pub(crate) fn pick<T: Clone, S: Size<T>>(items: &[T], indices: &[i64], size: S) -> S::Output {
    let mut indices = indices.iter();
    size.generate(|| {
        let &index = indices.next().expect("there is one index per variate");
        items[index as usize].clone()
    })
}

/// Multivariate distributions. They return `rows` vectors, one after the other.
impl<B: BitGen> Generator<B> {
    /// The multinomial distribution: the outcomes of `n >= 0` experiments with
    /// the probabilities `pvals`. The last of them is ignored and taken to be
    /// what remains.
    pub fn multinomial(&mut self, n: i64, pvals: &[f64], rows: usize) -> Result<Vec<i64>> {
        let d = pvals.len();
        if d == 0 {
            return Err(RandomError::value(
                "pvals must have at least 1 dimension and the last dimension of pvals must be \
                 greater than 0.",
            ));
        }
        check_multinomial_pvals(pvals, d, true, false)?;
        Constraint::NonNegative.check("n", n as f64)?;
        let mut out = vec![0; matrix_len(rows, d)];
        for row in out.chunks_exact_mut(d) {
            random_multinomial(&mut self.bit_generator, n, row, pvals, &mut self.binomial);
        }
        Ok(out)
    }

    /// The multivariate hypergeometric distribution: how many items of each
    /// color are among `nsample` drawn without replacement from `colors[i]`
    /// items of color `i`.
    pub fn multivariate_hypergeometric(
        &mut self,
        colors: &[i64],
        nsample: i64,
        method: MvhgMethod,
        rows: usize,
    ) -> Result<Vec<i64>> {
        check_multivariate_hypergeometric(colors, nsample, method)?;
        let mut out = vec![0; matrix_len(rows, colors.len())];
        let bitgen = &mut self.bit_generator;
        match method {
            MvhgMethod::Marginals => {
                random_multivariate_hypergeometric_marginals(bitgen, colors, nsample, &mut out);
            }
            MvhgMethod::Count => {
                random_multivariate_hypergeometric_count(bitgen, colors, nsample, &mut out)?;
            }
        }
        Ok(out)
    }

    /// The Dirichlet distribution, `alpha >= 0`.
    pub fn dirichlet(&mut self, alpha: &[f64], rows: usize) -> Result<Vec<f64>> {
        let mut out = vec![0.0; matrix_len(rows, alpha.len())];
        random_dirichlet(&mut self.bit_generator, alpha, &mut out)?;
        Ok(out)
    }

    /// The multivariate normal distribution with covariance
    /// `factor @ factor.T`, where `factor` is a square matrix in row-major
    /// order.
    ///
    /// NumPy takes the covariance matrix instead and factors it with
    /// `numpy.linalg`. [`CovarianceFactors`](crate::CovarianceFactors) builds
    /// the same factor from the output of any linear algebra library.
    ///
    /// # Panics
    /// If `factor` is not a square matrix with the length of `mean`.
    pub fn multivariate_normal(&mut self, mean: &[f64], factor: &[f64], rows: usize) -> Vec<f64> {
        let mut out = vec![0.0; matrix_len(rows, mean.len())];
        random_standard_normal_fill(&mut self.bit_generator, &mut out);
        transform_multivariate_normal(mean, factor, &mut out);
        out
    }
}
