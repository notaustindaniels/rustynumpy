//! `numpy.random.RandomState` for Rust programs.
//!
//! Ported from the methods of `numpy/random/mtrand.pyx` and from
//! `_legacy_seeding` in `numpy/random/_mt19937.pyx`.

use crate::bitgen::BitGen;
use crate::bounded::{BitBuffer, BoundedInt, random_bounded, random_bytes};
use crate::constraints::{
    Constraint, check_legacy_hypergeometric, check_legacy_uniform, check_multinomial_pvals,
    check_triangular,
};
use crate::distributions::{
    BinomialCache, random_gumbel, random_laplace, random_logistic, random_positive_int,
    random_standard_uniform, random_triangular, random_uniform,
};
use crate::error::{RandomError, Result};
use crate::generator::{IntegerRange, distributions, matrix_len, pick};
use crate::legacy::*;
use crate::mt19937::Mt19937;
use crate::multivariate::{legacy_dirichlet, transform_multivariate_normal};
use crate::sampling::{self, ChoiceOptions};
use crate::seed_sequence::SeedSequence;
use crate::size::Size;

/// Seeds for [`RandomState`], which knows no
/// [`SeedSequence`](crate::SeedSequence): a `u32`, a non-empty sequence of `u32`,
/// or `()` for entropy from the operating system.
///
/// Not the same as seeds for [`Mt19937::new`]: the resulting streams differ.
pub trait LegacySeed {
    /// Replaces the state of `bit_generator` (`_legacy_seeding`).
    fn apply(self, bit_generator: &mut Mt19937) -> Result<()>;
}

impl LegacySeed for u32 {
    fn apply(self, bit_generator: &mut Mt19937) -> Result<()> {
        bit_generator.legacy_seed(self);
        Ok(())
    }
}

impl LegacySeed for () {
    fn apply(self, bit_generator: &mut Mt19937) -> Result<()> {
        let mut words = [0; 624];
        words.copy_from_slice(&SeedSequence::from_os_entropy().generate_state_u32(624));
        bit_generator.replace_key(&words);
        Ok(())
    }
}

impl LegacySeed for &[u32] {
    fn apply(self, bit_generator: &mut Mt19937) -> Result<()> {
        bit_generator.legacy_seed_by_array(self)
    }
}

impl<const N: usize> LegacySeed for [u32; N] {
    fn apply(self, bit_generator: &mut Mt19937) -> Result<()> {
        self.as_slice().apply(bit_generator)
    }
}

impl LegacySeed for &Vec<u32> {
    fn apply(self, bit_generator: &mut Mt19937) -> Result<()> {
        self.as_slice().apply(bit_generator)
    }
}

/// The container for the legacy distributions, `numpy.random.RandomState`.
///
/// Its streams are frozen: the same calls after the same seed yield the same
/// numbers in every version of NumPy since 1.0. New code should prefer
/// [`Generator`](crate::Generator), which is faster and more accurate. The
/// methods work alike, and return an error with NumPy's message if a parameter
/// is invalid.
///
/// ```
/// use rnp_random::RandomState;
///
/// let mut rng = RandomState::seeded(1234)?;
/// assert_eq!(rng.random_sample(2), [0.1915194503788923, 0.6221087710398319]);
/// assert_eq!(rng.standard_normal(2), [1.4327069684260973, -0.3126518960917129]);
/// # Ok::<(), rnp_random::RandomError>(())
/// ```
#[derive(Clone, Debug)]
pub struct RandomState<B = Mt19937> {
    aug: AugBitGen<B>,
    binomial: BinomialCache,
}

impl RandomState<Mt19937> {
    /// Creates `RandomState(seed)`. Fails if the seed is an empty sequence.
    pub fn seeded(seed: impl LegacySeed) -> Result<RandomState> {
        let mut state = RandomState::new(Mt19937::with_legacy_seed(0));
        state.seed(seed)?;
        Ok(state)
    }

    /// Seeds the generator again.
    pub fn seed(&mut self, seed: impl LegacySeed) -> Result<()> {
        seed.apply(&mut self.aug.bit_generator)?;
        self.aug.reset_gauss();
        Ok(())
    }
}

impl<B> RandomState<B> {
    /// Wraps a bit generator.
    pub fn new(bit_generator: B) -> RandomState<B> {
        RandomState::from(AugBitGen::new(bit_generator))
    }

    /// The bit generator together with the spare normal variate, that is, the
    /// contents of `get_state`.
    pub fn state(&self) -> &AugBitGen<B> {
        &self.aug
    }

    /// Mutable access to the contents of `get_state`, for `set_state`.
    pub fn state_mut(&mut self) -> &mut AugBitGen<B> {
        &mut self.aug
    }
}

impl<B> From<AugBitGen<B>> for RandomState<B> {
    fn from(aug: AugBitGen<B>) -> RandomState<B> {
        RandomState {
            aug,
            binomial: BinomialCache::default(),
        }
    }
}

/// Uniform and other distributions without parameters.
impl<B: BitGen> RandomState<B> {
    /// Doubles, uniform on `[0, 1)`.
    pub fn random_sample<S: Size<f64>>(&mut self, size: S) -> S::Output {
        size.generate(|| random_standard_uniform(&mut self.aug.bit_generator))
    }

    /// The same as [`random_sample`](RandomState::random_sample).
    pub fn random<S: Size<f64>>(&mut self, size: S) -> S::Output {
        self.random_sample(size)
    }

    /// The normal distribution with mean 0 and standard deviation 1.
    pub fn standard_normal<S: Size<f64>>(&mut self, size: S) -> S::Output {
        size.generate(|| legacy_gauss(&mut self.aug))
    }

    /// The exponential distribution with mean 1.
    pub fn standard_exponential<S: Size<f64>>(&mut self, size: S) -> S::Output {
        size.generate(|| legacy_standard_exponential(&mut self.aug))
    }

    /// The Cauchy or Lorentz distribution with mode 0 and scale 1.
    pub fn standard_cauchy<S: Size<f64>>(&mut self, size: S) -> S::Output {
        size.generate(|| legacy_standard_cauchy(&mut self.aug))
    }

    /// Integers, uniform on the non-negative values of the C type `long`.
    pub fn tomaxint<S: Size<i64>>(&mut self, size: S) -> S::Output {
        size.generate(|| random_positive_int(&mut self.aug.bit_generator))
    }

    /// Random bytes.
    pub fn bytes(&mut self, length: usize) -> Vec<u8> {
        let mut out = vec![0; length];
        random_bytes(&mut self.aug.bit_generator, &mut out);
        out
    }
}

/// Univariate distributions. See the methods of the same name of
/// [`Generator`](crate::Generator) for the parameters.
impl<B: BitGen> RandomState<B> {
    distributions! { self => &mut self.aug;
        /// The beta distribution, `a > 0` and `b > 0`.
        beta(a: Positive, b: Positive) -> f64 = legacy_beta;
        /// The chi-square distribution, `df > 0`.
        chisquare(df: Positive) -> f64 = legacy_chisquare;
        /// The exponential distribution, `scale >= 0`.
        exponential(scale: NonNegative) -> f64 = legacy_exponential;
        /// The F distribution, `dfnum > 0` and `dfden > 0`.
        f(dfnum: Positive, dfden: Positive) -> f64 = legacy_f;
        /// The gamma distribution, `shape >= 0` and `scale >= 0`.
        gamma(shape: NonNegative, scale: NonNegative) -> f64 = legacy_gamma;
        /// The log-normal distribution, `sigma >= 0`.
        lognormal(mean: None, sigma: NonNegative) -> f64 = legacy_lognormal;
        /// The noncentral chi-square distribution, `df > 0` and `nonc >= 0`.
        noncentral_chisquare(df: Positive, nonc: NonNegative) -> f64 = legacy_noncentral_chisquare;
        /// The noncentral F distribution, `dfnum > 0`, `dfden > 0` and
        /// `nonc >= 0`.
        noncentral_f(dfnum: Positive, dfden: Positive, nonc: NonNegative) -> f64
            = legacy_noncentral_f;
        /// The normal distribution, `scale >= 0`.
        normal(loc: None, scale: NonNegative) -> f64 = legacy_normal;
        /// The Pareto II or Lomax distribution, `a > 0`.
        pareto(a: Positive) -> f64 = legacy_pareto;
        /// The power distribution, `a > 0`.
        power(a: Positive) -> f64 = legacy_power;
        /// The gamma distribution with `scale` 1, `shape >= 0`.
        standard_gamma(shape: NonNegative) -> f64 = legacy_standard_gamma;
        /// Student's t distribution, `df > 0`.
        standard_t(df: Positive) -> f64 = legacy_standard_t;
        /// The Wald or inverse Gaussian distribution, `mean > 0` and
        /// `scale > 0`.
        wald(mean: Positive, scale: Positive) -> f64 = legacy_wald;
        /// The Weibull distribution, `a >= 0`.
        weibull(a: NonNegative) -> f64 = legacy_weibull;
        /// The negative binomial distribution, `n > 0` and `0 <= p <= 1`.
        negative_binomial(n: Positive, p: Bounded01) -> i64 = legacy_negative_binomial;
    }

    distributions! { self => &mut self.aug.bit_generator;
        /// The Gumbel distribution, `scale >= 0`.
        gumbel(loc: None, scale: NonNegative) -> f64 = random_gumbel;
        /// The Laplace or double exponential distribution, `scale >= 0`.
        laplace(loc: None, scale: NonNegative) -> f64 = random_laplace;
        /// The logistic distribution, `scale >= 0`.
        logistic(loc: None, scale: NonNegative) -> f64 = random_logistic;
        /// The Rayleigh distribution, `scale >= 0`.
        rayleigh(scale: NonNegative) -> f64 = legacy_rayleigh;
        /// The von Mises distribution on `[-pi, pi]`, `kappa >= 0`.
        vonmises(mu: None, kappa: NonNegative) -> f64 = legacy_vonmises;
        /// The geometric distribution, `0 < p <= 1`.
        geometric(p: BoundedGt01) -> i64 = legacy_random_geometric;
        /// The logarithmic series distribution, `0 <= p < 1`.
        logseries(p: BoundedLt01) -> i64 = legacy_logseries;
        /// The Poisson distribution, `lam >= 0`.
        poisson(lam: LegacyPoisson) -> i64 = legacy_random_poisson;
        /// The Zipf or zeta distribution, `a > 1`.
        zipf(a: Gt1) -> i64 = legacy_random_zipf;
    }

    /// The uniform distribution on `[low, high)`, or `(high, low]` if `high` is
    /// less than `low`.
    pub fn uniform<S: Size<f64>>(&mut self, low: f64, high: f64, size: S) -> Result<S::Output> {
        let range = check_legacy_uniform(low, high)?;
        Ok(size.generate(|| random_uniform(&mut self.aug.bit_generator, low, range)))
    }

    /// The triangular distribution, `left <= mode <= right` and
    /// `left != right`.
    pub fn triangular<S: Size<f64>>(
        &mut self,
        left: f64,
        mode: f64,
        right: f64,
        size: S,
    ) -> Result<S::Output> {
        check_triangular([(left, mode, right)])?;
        Ok(size.generate(|| random_triangular(&mut self.aug.bit_generator, left, mode, right)))
    }

    /// The binomial distribution, `n >= 0` and `0 <= p <= 1`.
    pub fn binomial<S: Size<i64>>(&mut self, n: i64, p: f64, size: S) -> Result<S::Output> {
        Constraint::Bounded01.check("p", p)?;
        Constraint::LegacyNonNegativeInboundsLong.check("n", n as f64)?;
        let bitgen = &mut self.aug.bit_generator;
        Ok(size.generate(|| legacy_random_binomial(bitgen, p, n, &mut self.binomial)))
    }

    /// The hypergeometric distribution, `1 <= nsample <= ngood + nbad`.
    pub fn hypergeometric<S: Size<i64>>(
        &mut self,
        ngood: i64,
        nbad: i64,
        nsample: i64,
        size: S,
    ) -> Result<S::Output> {
        check_legacy_hypergeometric(ngood, nbad, nsample)?;
        let bitgen = &mut self.aug.bit_generator;
        Ok(size.generate(|| legacy_random_hypergeometric(bitgen, ngood, nbad, nsample)))
    }

    /// Integers, uniform on a range such as `0..10`. An empty range is an error
    /// unless `size` is zero.
    ///
    /// `randint` has no argument `endpoint` in NumPy. A closed range stands for
    /// the half-open one that ends one later, even if that exceeds the type.
    pub fn randint<T: BoundedInt, S: Size<T>>(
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
        let bitgen = &mut self.aug.bit_generator;
        Ok(size.generate(|| random_bounded(bitgen, low, high, true, &mut buffer)))
    }
}

/// Permutations and samples of a population.
impl<B: BitGen> RandomState<B> {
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
                "'a' cannot be empty unless no samples are taken",
            ));
        }
        let indices = self.choice_indices(items.len(), size.count(), options)?;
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
        let bitgen = &mut self.aug.bit_generator;
        sampling::legacy_choice(bitgen, pop_size, &options, &mut indices)?;
        let mut indices = indices.into_iter();
        Ok(size.generate(|| indices.next().unwrap_or_default()))
    }

    /// Shuffles a slice in place.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        sampling::shuffle(&mut self.aug.bit_generator, items);
    }

    /// The integers `0..n` in random order: `permutation` of an integer.
    pub fn permutation(&mut self, n: usize) -> Vec<i64> {
        sampling::permutation(&mut self.aug.bit_generator, n)
    }

    /// A shuffled copy: `permutation` of a sequence.
    pub fn permuted<T: Clone>(&mut self, items: &[T]) -> Vec<T> {
        let mut items = items.to_vec();
        self.shuffle(&mut items);
        items
    }
}

/// Multivariate distributions. They return `rows` vectors, one after the other.
impl<B: BitGen> RandomState<B> {
    /// The multinomial distribution, `n >= 0`. The last element of `pvals` is
    /// ignored.
    pub fn multinomial(&mut self, n: i64, pvals: &[f64], rows: usize) -> Result<Vec<i64>> {
        check_multinomial_pvals(pvals, pvals.len(), true, false)?;
        Constraint::NonNegative.check("n", n as f64)?;
        let mut out = vec![0; matrix_len(rows, pvals.len())];
        let bitgen = &mut self.aug.bit_generator;
        for row in out.chunks_exact_mut(pvals.len().max(1)) {
            legacy_random_multinomial(bitgen, n, row, pvals, &mut self.binomial);
        }
        Ok(out)
    }

    /// The Dirichlet distribution, `alpha > 0`.
    pub fn dirichlet(&mut self, alpha: &[f64], rows: usize) -> Result<Vec<f64>> {
        let mut out = vec![0.0; matrix_len(rows, alpha.len())];
        legacy_dirichlet(&mut self.aug, alpha, &mut out)?;
        Ok(out)
    }

    /// The multivariate normal distribution with covariance
    /// `factor @ factor.T`, see
    /// [`Generator::multivariate_normal`](crate::Generator::multivariate_normal).
    ///
    /// [`CovarianceFactors::legacy_factor`](crate::CovarianceFactors::legacy_factor)
    /// returns the factor that `RandomState` uses.
    ///
    /// # Panics
    /// If `factor` is not a square matrix with the length of `mean`.
    pub fn multivariate_normal(&mut self, mean: &[f64], factor: &[f64], rows: usize) -> Vec<f64> {
        let mut out = self.standard_normal(matrix_len(rows, mean.len()));
        transform_multivariate_normal(mean, factor, &mut out);
        out
    }
}
