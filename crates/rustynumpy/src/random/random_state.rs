//! `np.random.RandomState` and the functions of `np.random` that use a global one, from
//! `mtrand.pyx`.

use super::bit_generators::Bits;
use super::draw::{Draw, Drawn, IntoDraw, Outcome, Param, Size, draw, fill};
use super::integers::{IntegerRange, integers};
use super::kernel::constraints::Constraint;
use super::kernel::distributions::{
    BinomialCache, random_gumbel, random_laplace, random_logistic, random_positive_int,
    random_standard_uniform_fill,
};
use super::kernel::legacy::{
    self, AugBitGen, legacy_random_binomial, legacy_random_hypergeometric,
};
use super::kernel::legacy_dirichlet;
use super::multivariate_normal::{self, MultivariateNormal};
use super::sampling::{Choice, Shuffle};
use super::seeds::LegacySeedKind;
use super::{BitGenerator, BitGeneratorState, LegacySeed, MT19937, Parameter, SeedSequence};
use super::{distributions, generator, multivariate, sampling};
use crate::args::options::unexpected;
use crate::args::{Integer, IntoInteger};
use crate::error::Result;
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayLike};
use rustynumpy_core as engine;
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

/// `np.random.RandomState`: the generator of older programs. Its numbers never change from one
/// version to the next.
///
/// New programs use [`np::random::default_rng`](super::default_rng) with a
/// [`Generator`](super::Generator), which is faster, more exact, and can do more.
///
/// ```
/// # use rustynumpy as np;
/// let mut state = np::random::RandomState::new(0)?;
/// assert_eq!(state.rand(3)?.round(4)?, [0.5488, 0.7152, 0.6028]);
/// assert_eq!(state.randint(0..10, 5)?, [3, 7, 9, 3, 5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// For each method there is also a function of the module [`np::random`](super) that uses a global
/// state.
#[derive(Clone, Debug)]
pub struct RandomState {
    /// With the second of two normal numbers, which are made at once.
    bits: AugBitGen<Bits>,
    binomial: BinomialCache,
}

/// The state of a [`RandomState`] as a value, which can be stored and set again.
///
/// ```
/// # use rustynumpy as np;
/// let mut rng = np::random::RandomState::new(1)?;
/// let state = rng.get_state();
/// let first = rng.randn(3)?;
/// rng.set_state(state)?;
/// assert_eq!(rng.randn(3)?, first);
/// # Ok::<(), np::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct LegacyState {
    /// The state of the bit generator.
    pub bit_generator: BitGeneratorState,
    /// Whether there is a normal number left over.
    pub has_gauss: bool,
    /// The normal number that is left over.
    pub gauss: f64,
}

/// The state that the functions of the module use, as `np.random.mtrand._rand`.
fn global() -> MutexGuard<'static, RandomState> {
    static GLOBAL: LazyLock<Mutex<RandomState>> = LazyLock::new(|| {
        let bit_generator = MT19937::from_sequence(SeedSequence::fresh());
        Mutex::new(RandomState::from_bit_generator(bit_generator))
    });
    // A panic while it was locked does no harm: every state is a valid one.
    GLOBAL.lock().unwrap_or_else(PoisonError::into_inner)
}

impl RandomState {
    /// `np.random.RandomState(seed)`
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::random::RandomState;
    /// let mut state = RandomState::new(42)?;
    /// assert_eq!(state.random_sample(())?, 0.3745401188473625);
    /// // Different every time:
    /// assert_ne!(RandomState::new(())?.get_state(), RandomState::new(())?.get_state());
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the seed is negative, too large, or no integer.
    #[track_caller]
    pub fn new(seed: impl LegacySeed) -> Result<RandomState> {
        let bit_generator = MT19937::from_sequence(SeedSequence::fresh());
        let mut state = RandomState::from_bit_generator(bit_generator);
        state.reseed(seed.into_legacy_seed()?)?;
        Ok(state)
    }

    /// `np.random.RandomState(bit_generator)`: with the bits of any bit generator.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::random::{PCG64, RandomState};
    /// let mut state = RandomState::from_bit_generator(PCG64::new(42)?);
    /// assert_eq!(state.rand(())?, 0.7739560485559633);
    /// # Ok::<(), np::Error>(())
    /// ```
    pub fn from_bit_generator(bit_generator: impl Into<BitGenerator>) -> RandomState {
        RandomState {
            bits: AugBitGen::new(Bits(bit_generator.into())),
            binomial: BinomialCache::default(),
        }
    }

    /// Where the bits come from.
    pub fn bit_generator(&self) -> &BitGenerator {
        &self.bits.bit_generator.0
    }

    /// `state.seed(seed)`: starts again from another seed.
    ///
    /// # Errors
    /// If the seed is negative, too large, or no integer, or if there is another bit generator than
    /// [`MT19937`].
    #[track_caller]
    pub fn seed(&mut self, seed: impl LegacySeed) -> Result<()> {
        Ok(self.reseed(seed.into_legacy_seed()?)?)
    }

    /// `MT19937._legacy_seeding`
    fn reseed(&mut self, seed: LegacySeedKind) -> engine::Result<()> {
        let BitGenerator::MT19937(mt19937) = &mut self.bits.bit_generator.0 else {
            return Err(engine::Error::type_(
                "can only re-seed a MT19937 BitGenerator",
            ));
        };
        match seed {
            LegacySeedKind::Fresh => {
                let words = SeedSequence::fresh().0.generate_state_u32(624);
                let words = words.try_into().expect("as many as there have to be");
                mt19937.bits.replace_key(&words);
            }
            LegacySeedKind::Number(seed) => mt19937.bits.legacy_seed(seed),
            LegacySeedKind::List(seed) => mt19937.bits.legacy_seed_by_array(&seed)?,
        }
        mt19937.seed_seq = None;
        self.bits.reset_gauss();
        Ok(())
    }

    /// `state.get_state()`
    pub fn get_state(&self) -> LegacyState {
        LegacyState {
            bit_generator: self.bit_generator().state(),
            has_gauss: self.bits.has_gauss != 0,
            gauss: self.bits.gauss,
        }
    }

    /// `state.set_state(state)`
    ///
    /// # Errors
    /// If this is the state of another kind of bit generator.
    #[track_caller]
    pub fn set_state(&mut self, state: LegacyState) -> Result<()> {
        self.bits.bit_generator.0.set_state(state.bit_generator)?;
        self.bits.has_gauss = state.has_gauss.into();
        self.bits.gauss = state.gauss;
        Ok(())
    }
}

/// `np.random.seed(seed)`: starts the global state again, so that the functions of this module make
/// the same numbers every time.
///
/// ```
/// # use rustynumpy as np;
/// np::random::seed(0)?;
/// let first = np::random::rand(3)?;
/// np::random::seed(0)?;
/// assert_eq!(np::random::rand(3)?, first);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Other threads use the same state. A [`Generator`](super::Generator) that the program hands on is
/// safer and faster.
///
/// # Errors
/// If the seed is negative, too large, or no integer.
#[track_caller]
pub fn seed(seed: impl LegacySeed) -> Result<()> {
    let mut state = global();
    let seed = seed.into_legacy_seed()?;
    if let BitGenerator::MT19937(_) = state.bit_generator() {
        return Ok(state.reseed(seed)?);
    }
    let sequence = match seed {
        LegacySeedKind::Fresh => SeedSequence::fresh(),
        LegacySeedKind::Number(seed) => SeedSequence::new(seed)?,
        LegacySeedKind::List(seed) => SeedSequence::new(seed)?,
    };
    let bit_generator = state.bit_generator().reseeded(sequence).state();
    state.set_state(LegacyState {
        bit_generator,
        has_gauss: false,
        gauss: 0.0,
    })
}

/// `np.random.get_state()`: a copy of the global state.
pub fn get_state() -> LegacyState {
    global().get_state()
}

/// `np.random.set_state(state)`: sets the global state.
///
/// # Errors
/// If this is the state of another kind of bit generator.
#[track_caller]
pub fn set_state(state: LegacyState) -> Result<()> {
    global().set_state(state)
}

/// `np.random.get_bit_generator()`: a copy of the bit generator of the global state.
pub fn get_bit_generator() -> BitGenerator {
    global().bit_generator().clone()
}

/// `np.random.set_bit_generator(bitgen)`: from now on, the functions of this module use this bit
/// generator.
pub fn set_bit_generator(bitgen: impl Into<BitGenerator>) {
    *global() = RandomState::from_bit_generator(bitgen);
}

/// Defines methods of [`RandomState`], and functions of the same names for the global one.
macro_rules! methods {
    ($(
        $(#[$doc:meta])*
        fn $name:ident<$($P:ident: $Bound:path),*>($self:ident, $($param:ident: $T:ty),*) -> $R:ty
        $body:block
    )*) => {
        impl RandomState {$(
            $(#[$doc])*
            #[track_caller]
            #[allow(clippy::should_implement_trait)]
            pub fn $name<$($P: $Bound),*>(&mut $self, $($param: $T),*) -> Result<$R> $body
        )*}

        $(
            #[doc = concat!(
                "`np.random.", stringify!($name), "`: the method [`RandomState::", stringify!($name),
                "`] of the global state."
            )]
            ///
            /// # Errors
            /// If a parameter is outside of its range, or the size does not fit.
            #[track_caller]
            pub fn $name<$($P: $Bound),*>($($param: $T),*) -> Result<$R> {
                global().$name($($param),*)
            }
        )*
    };
}

/// Defines distributions whose parameters are only checked one by one. `paired` ones may use the
/// normal number that was left over, `plain` ones only the bit generator.
macro_rules! distributions {
    ($(
        $source:ident $name:ident($($param:ident: $P:ident is $constraint:ident),*) -> $t:ty
            = $f:path;
    )*) => {
        methods! {$(
            #[doc = concat!(
                "`state.", stringify!($name), "(", $(stringify!($param), ", ",)*
                "size)`: like [`Generator::", stringify!($name), "`](super::Generator::",
                stringify!($name), "), with other numbers."
            )]
            ///
            /// # Errors
            /// If a parameter is outside of its range, or if its shape does not fit to the size
            /// or to the other parameters.
            fn $name<$($P: Parameter,)* S: Size>(self, $($param: $P,)* size: S)
                -> Drawn<$t, S, $($P),*>
            {
                let params = [$(Param::<f64>::new($param.operand())?),*];
                let constraints = [$((stringify!($param), Constraint::$constraint)),*];
                let rng = distributions!(@$source self);
                let values = draw::<f64, _, _>(params, constraints, size.into_size(), |[$($param),*]| -> $t {
                    $f(rng, $($param),*)
                })?;
                Ok(Outcome::of(values))
            }
        )*}
    };
    (@paired $self:ident) => { &mut $self.bits };
    (@plain $self:ident) => { &mut $self.bits.bit_generator };
}

distributions! {
    paired beta(a: A is Positive, b: B is Positive) -> f64 = legacy::legacy_beta;
    paired exponential(scale: A is NonNegative) -> f64 = legacy::legacy_exponential;
    paired standard_exponential() -> f64 = legacy::legacy_standard_exponential;
    paired standard_normal() -> f64 = legacy::legacy_gauss;
    paired normal(loc: A is None, scale: B is NonNegative) -> f64 = legacy::legacy_normal;
    paired standard_gamma(shape: A is NonNegative) -> f64 = legacy::legacy_standard_gamma;
    paired gamma(shape: A is NonNegative, scale: B is NonNegative) -> f64 = legacy::legacy_gamma;
    paired f(dfnum: A is Positive, dfden: B is Positive) -> f64 = legacy::legacy_f;
    paired noncentral_f(dfnum: A is Positive, dfden: B is Positive, nonc: C is NonNegative) -> f64
        = legacy::legacy_noncentral_f;
    paired chisquare(df: A is Positive) -> f64 = legacy::legacy_chisquare;
    paired noncentral_chisquare(df: A is Positive, nonc: B is NonNegative) -> f64
        = legacy::legacy_noncentral_chisquare;
    paired standard_cauchy() -> f64 = legacy::legacy_standard_cauchy;
    paired standard_t(df: A is Positive) -> f64 = legacy::legacy_standard_t;
    plain vonmises(mu: A is None, kappa: B is NonNegative) -> f64 = legacy::legacy_vonmises;
    paired pareto(a: A is Positive) -> f64 = legacy::legacy_pareto;
    paired weibull(a: A is NonNegative) -> f64 = legacy::legacy_weibull;
    paired power(a: A is Positive) -> f64 = legacy::legacy_power;
    plain laplace(loc: A is None, scale: B is NonNegative) -> f64 = random_laplace;
    plain gumbel(loc: A is None, scale: B is NonNegative) -> f64 = random_gumbel;
    plain logistic(loc: A is None, scale: B is NonNegative) -> f64 = random_logistic;
    paired lognormal(mean: A is None, sigma: B is NonNegative) -> f64 = legacy::legacy_lognormal;
    plain rayleigh(scale: A is NonNegative) -> f64 = legacy::legacy_rayleigh;
    paired wald(mean: A is Positive, scale: B is Positive) -> f64 = legacy::legacy_wald;
    paired negative_binomial(n: A is Positive, p: B is Bounded01) -> i64
        = legacy::legacy_negative_binomial;
    plain poisson(lam: A is LegacyPoisson) -> i64 = legacy::legacy_random_poisson;
    plain zipf(a: A is Gt1) -> i64 = legacy::legacy_random_zipf;
    plain geometric(p: A is BoundedGt01) -> i64 = legacy::legacy_random_geometric;
    plain logseries(p: A is BoundedLt01) -> i64 = legacy::legacy_logseries;
}

methods! {
    /// `state.random_sample(size)`: numbers from 0 up to 1, without the 1.
    ///
    /// # Errors
    /// If the size is negative or too large.
    fn random_sample<S: Size>(self, size: S) -> Drawn<f64, S> {
        let rng = &mut self.bits.bit_generator;
        let values = fill(size.into_size(), |out| random_standard_uniform_fill(rng, out))?;
        Ok(Outcome::of(values))
    }

    /// `state.random(size)`: another name of [`random_sample`](Self::random_sample).
    ///
    /// # Errors
    /// If the size is negative or too large.
    fn random<S: Size>(self, size: S) -> Drawn<f64, S> {
        self.random_sample(size)
    }

    /// `state.rand(d0, d1, ...)`: numbers from 0 up to 1, without the 1. The size is one argument
    /// here:
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut state = np::random::RandomState::new(0)?;
    /// let x: f64 = state.rand(())?;
    /// assert_eq!(state.rand((3, 2))?.shape(), [3, 2]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the size is negative or too large.
    fn rand<S: Size>(self, size: S) -> Drawn<f64, S> {
        self.random_sample(size)
    }

    /// `state.randn(d0, d1, ...)`: numbers of the standard normal distribution. The size is one
    /// argument here: `state.randn((3, 2))?`.
    ///
    /// # Errors
    /// If the size is negative or too large.
    fn randn<S: Size>(self, size: S) -> Drawn<f64, S> {
        self.standard_normal(size)
    }

    /// `state.randint(low, high, size, dtype)`: integers from a range, which all have the same
    /// probability.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut state = np::random::RandomState::new(0)?;
    /// assert_eq!(state.randint(0..10, 5)?, [5, 0, 3, 3, 7]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the range is empty, or does not fit into the dtype, or if the shapes do not fit
    /// together.
    fn randint<R: IntegerRange, S: IntoDraw>(self, range: R, size: S) -> R::Drawn<S::Drawn<i64>> {
        let rng = &mut self.bits.bit_generator;
        Ok(Outcome::of(integers(rng, &range, size.into_draw(), true)?))
    }

    /// `state.random_integers(low, high, size)`: integers from `low` up to and including `high`, or
    /// from 1 up to `low` if `high` is `()`.
    ///
    /// This is deprecated, and [`randint`](Self::randint) does the same with the range
    /// `low..=high`.
    ///
    /// # Errors
    /// If `high` is below `low`.
    fn random_integers<L: Integer, H: IntoInteger, S: Size>(self, low: L, high: H, size: S)
        -> Drawn<i64, S>
    {
        let (low, high) = match high.into_integer() {
            Some(high) => (low.to_isize(), high),
            None => (1, low.to_isize()),
        };
        warn(
            WarningKind::Deprecation,
            format!(
                "This function is deprecated. Please call randint({low}, {high} + 1) instead"
            ),
        );
        let options = Draw { size: size.into_size(), ..Draw::new() };
        let rng = &mut self.bits.bit_generator;
        Ok(Outcome::of(integers(rng, &(low..=high), options, true)?))
    }

    /// `state.bytes(length)`: random bytes.
    ///
    /// # Errors
    /// If the length is negative.
    fn bytes<L: Integer>(self, length: L) -> Vec<u8> {
        Ok(generator::bytes(&mut self.bits.bit_generator, length)?)
    }

    /// `state.uniform(low, high, size)`: numbers from `low` up to `high`, without `high`.
    ///
    /// # Errors
    /// If one of them is not finite, or the shapes do not fit together.
    fn uniform<A: Parameter, B: Parameter, S: Size>(self, low: A, high: B, size: S)
        -> Drawn<f64, S, A, B>
    {
        let rng = &mut self.bits.bit_generator;
        Ok(Outcome::of(distributions::uniform(rng, low.operand(), high.operand(), size, true)?))
    }

    /// `state.triangular(left, mode, right, size)`: like
    /// [`Generator::triangular`](super::Generator::triangular).
    ///
    /// # Errors
    /// If the parameters are not in this order, or the shapes do not fit together.
    fn triangular<A: Parameter, B: Parameter, C: Parameter, S: Size>(
        self, left: A, mode: B, right: C, size: S
    ) -> Drawn<f64, S, A, B, C> {
        let params = [left.operand(), mode.operand(), right.operand()];
        Ok(Outcome::of(distributions::triangular(&mut self.bits.bit_generator, params, size)?))
    }

    /// `state.binomial(n, p, size)`: like [`Generator::binomial`](super::Generator::binomial), with
    /// other numbers.
    ///
    /// # Errors
    /// If `n` is no integer or negative, `p` is no probability, or the shapes do not fit together.
    fn binomial<A: Parameter, B: Parameter, S: Size>(self, n: A, p: B, size: S)
        -> Drawn<i64, S, A, B>
    {
        let RandomState { bits, binomial: cache } = self;
        let for_n = Constraint::LegacyNonNegativeInboundsLong;
        let values = distributions::binomial(n.operand(), p.operand(), for_n, size, |p, n| {
            legacy_random_binomial(&mut bits.bit_generator, p, n, cache)
        })?;
        Ok(Outcome::of(values))
    }

    /// `state.hypergeometric(ngood, nbad, nsample, size)`: like
    /// [`Generator::hypergeometric`](super::Generator::hypergeometric), with other numbers.
    ///
    /// # Errors
    /// If a parameter is negative, `nsample` is 0, there are less than `nsample` in all, or the
    /// shapes do not fit together.
    fn hypergeometric<A: Parameter, B: Parameter, C: Parameter, S: Size>(
        self, ngood: A, nbad: B, nsample: C, size: S
    ) -> Drawn<i64, S, A, B, C> {
        let params = [ngood.operand(), nbad.operand(), nsample.operand()];
        let rng = &mut self.bits.bit_generator;
        let values = distributions::hypergeometric(params, size, true, |[good, bad, sample]| {
            legacy_random_hypergeometric(rng, good, bad, sample)
        })?;
        Ok(Outcome::of(values))
    }

    /// `state.multinomial(n, pvals, size)`: like
    /// [`Generator::multinomial`](super::Generator::multinomial), for a single `n` and a list of
    /// probabilities.
    ///
    /// # Errors
    /// If `n` is negative, a probability is not between 0 and 1, or the sum of all probabilities
    /// but the last one is above 1.
    fn multinomial<N: Integer, P: ArrayLike, S: Size>(self, n: N, pvals: P, size: S) -> Array {
        let RandomState { bits, binomial } = self;
        Ok(multivariate::legacy_multinomial(&mut bits.bit_generator, binomial, n, &pvals.asarray(), size)?)
    }

    /// `state.multivariate_normal(mean, cov, size, check_valid, tol)`: like
    /// [`Generator::multivariate_normal`](super::Generator::multivariate_normal), with other numbers
    /// and without the option `method`.
    ///
    /// # Errors
    /// If the shapes do not fit together, or the matrix cannot be factorized.
    fn multivariate_normal<A: ArrayLike, B: ArrayLike, O: Into<MultivariateNormal>>(
        self, mean: A, cov: B, options: O
    ) -> Array {
        let options = options.into();
        if options.method.is_some() {
            return Err(unexpected("multivariate_normal", "method"))?;
        }
        let (mean, cov) = (mean.asarray(), cov.asarray());
        multivariate_normal::multivariate_normal(&mean, &cov, &options, true, |shape| {
            self.standard_normal(shape)
        })
    }

    /// `state.dirichlet(alpha, size)`: like [`Generator::dirichlet`](super::Generator::dirichlet),
    /// with other numbers.
    ///
    /// # Errors
    /// If `alpha` has not one dimension, or an element that is not positive.
    fn dirichlet<A: ArrayLike, S: Size>(self, alpha: A, size: S) -> Array {
        Ok(multivariate::dirichlet(&alpha.asarray(), size, |alpha, out| {
            legacy_dirichlet(&mut self.bits, alpha, out)
        })?)
    }

    /// `state.choice(a, size, replace, p)`: elements of a list, or for a number `n` of the integers
    /// from 0 up to it.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut state = np::random::RandomState::new(0)?;
    /// assert_eq!(state.choice(["a", "b", "c"], 4)?, ["a", "b", "a", "b"]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// The options `axis` and `shuffle` of [`Choice`] are only for a
    /// [`Generator`](super::Generator).
    ///
    /// # Errors
    /// If there is nothing to choose from, there are not enough elements without `replace`, or `p`
    /// has another length than the list or does not add up to 1.
    fn choice<A: ArrayLike, O: Into<Choice>>(self, a: A, options: O) -> Array {
        let rng = &mut self.bits.bit_generator;
        Ok(sampling::choice(rng, &a.asarray(), &options.into(), true)?)
    }

    /// `state.permutation(x)`: a copy of an array with the parts along the first axis in another
    /// order, or for a number `n` the integers from 0 up to it in a random order.
    ///
    /// # Errors
    /// If this is a single number, but no integer.
    fn permutation<A: ArrayLike>(self, x: A) -> Array {
        Ok(sampling::permutation(&mut self.bits.bit_generator, &x.asarray(), 0, true)?)
    }
}

impl RandomState {
    /// `state.tomaxint(size)`: integers from 0 up to the largest `i64`.
    ///
    /// # Errors
    /// If the size is negative or too large.
    #[track_caller]
    pub fn tomaxint<S: Size>(&mut self, size: S) -> Result<Drawn<i64, S>> {
        let rng = &mut self.bits.bit_generator;
        let values = fill(size.into_size(), |out| {
            out.fill_with(|| random_positive_int(rng));
        })?;
        Ok(Outcome::of(values))
    }

    /// `state.shuffle(x)`: changes the order of the parts of an array along the first axis, or of
    /// the elements of a slice or `Vec` of any type.
    ///
    /// # Errors
    /// If this is an array without dimensions.
    #[track_caller]
    pub fn shuffle(&mut self, x: &mut (impl Shuffle + ?Sized)) -> Result<()> {
        Ok(x.shuffle(&mut self.bits.bit_generator, 0)?)
    }
}

/// `np.random.shuffle(x)`: the method [`RandomState::shuffle`] of the global state.
///
/// # Errors
/// If this is an array without dimensions.
#[track_caller]
pub fn shuffle(x: &mut (impl Shuffle + ?Sized)) -> Result<()> {
    global().shuffle(x)
}

/// `np.random.ranf(size)`: another name of [`random_sample`].
///
/// # Errors
/// If the size is negative or too large.
#[track_caller]
pub fn ranf<S: Size>(size: S) -> Result<Drawn<f64, S>> {
    random_sample(size)
}

/// `np.random.sample(size)`: another name of [`random_sample`].
///
/// # Errors
/// If the size is negative or too large.
#[track_caller]
pub fn sample<S: Size>(size: S) -> Result<Drawn<f64, S>> {
    random_sample(size)
}
