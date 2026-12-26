//! The functions of `numpy.random`, which use one global `RandomState`.

use std::sync::OnceLock;

use rustynumpy_core::array::NdArray;
use rustynumpy_core::error::Result;
use rustynumpy_core::operand::Operand;

use super::{
    ChoiceOpts, IntoLegacySeed, MultivariateNormalOpts, RandintOpts, RandomIntegersOpts,
    RandomState, SavedState,
};
use crate::bitgen::bit_generator_by_name;
use crate::common::Size;
use crate::generator::SharedBitGenerator;

/// The generator behind the functions of this module. It starts with a seed from the operating
/// system, and only fails if there is none.
pub fn global() -> Result<&'static RandomState> {
    static GLOBAL: OnceLock<RandomState> = OnceLock::new();
    if let Some(made) = GLOBAL.get() {
        return Ok(made);
    }
    let made = RandomState::new(())?;
    Ok(GLOBAL.get_or_init(|| made))
}

/// Give the functions of this module a new seed. See [`RandomState::seed`].
///
/// If [`set_bit_generator`] has chosen another type than `MT19937`, the state becomes that of a new
/// bit generator of this type with the seed.
///
/// ```
/// use rustynumpy_random::mtrand as random;
/// random::seed(42)?;
/// assert_eq!(random::randint(0, 100, 3)?.to_vec::<i64>()?, [51, 92, 14]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn seed(seed: impl IntoLegacySeed) -> Result<()> {
    let random = global()?;
    if random.lock().has_mt19937() {
        return random.seed(seed);
    }
    let bits = bit_generator_by_name(random.bit_generator().name(), seed.into_seed()?)?;
    random.set_state(bits.state())
}

/// The bit generator that the functions of this module use.
pub fn get_bit_generator() -> Result<SharedBitGenerator> {
    Ok(global()?.bit_generator())
}

/// Exchange the bit generator that the functions of this module use.
pub fn set_bit_generator(bitgen: impl Into<SharedBitGenerator>) -> Result<()> {
    global()?.attach(bitgen.into());
    Ok(())
}

macro_rules! functions {
    ($($name:ident($($param:ident: $t:ty),*) -> $made:ty $(= $method:ident)?;)*) => {$(
        functions! { @one $name($($param: $t),*) -> $made; $($method)? $name }
    )*};
    (@one $name:ident($($param:ident: $t:ty),*) -> $made:ty; $method:ident $($same:ident)?) => {
        #[doc = concat!("[`RandomState::", stringify!($method), "`] of the [global](global) generator.")]
        pub fn $name($($param: $t),*) -> Result<$made> {
            global()?.$method($($param),*)
        }
    };
}

functions! {
    get_state(legacy: bool) -> SavedState;
    set_state(state: impl Into<SavedState>) -> ();
    random_sample(size: impl Into<Size>) -> NdArray;
    random(size: impl Into<Size>) -> NdArray;
    sample(size: impl Into<Size>) -> NdArray = random_sample;
    ranf(size: impl Into<Size>) -> NdArray = random_sample;
    rand(size: impl Into<Size>) -> NdArray;
    randn(size: impl Into<Size>) -> NdArray;
    randint(low: impl Into<Operand>, high: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    randint_with(low: impl Into<Operand>, opts: &RandintOpts) -> NdArray;
    random_integers(low: impl Into<Operand>, high: impl Into<Operand>, size: impl Into<Size>)
        -> NdArray;
    random_integers_with(low: impl Into<Operand>, opts: &RandomIntegersOpts) -> NdArray;
    bytes(length: usize) -> Vec<u8>;
    choice(a: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    choice_with(a: impl Into<Operand>, opts: &ChoiceOpts) -> NdArray;
    shuffle(x: &NdArray) -> ();
    permutation(x: impl Into<Operand>) -> NdArray;
    uniform(low: impl Into<Operand>, high: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    triangular(
        left: impl Into<Operand>, mode: impl Into<Operand>, right: impl Into<Operand>,
        size: impl Into<Size>
    ) -> NdArray;
    standard_normal(size: impl Into<Size>) -> NdArray;
    normal(loc: impl Into<Operand>, scale: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    lognormal(mean: impl Into<Operand>, sigma: impl Into<Operand>, size: impl Into<Size>)
        -> NdArray;
    standard_exponential(size: impl Into<Size>) -> NdArray;
    exponential(scale: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    standard_gamma(shape: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    gamma(shape: impl Into<Operand>, scale: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    beta(a: impl Into<Operand>, b: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    f(dfnum: impl Into<Operand>, dfden: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    noncentral_f(
        dfnum: impl Into<Operand>, dfden: impl Into<Operand>, nonc: impl Into<Operand>,
        size: impl Into<Size>
    ) -> NdArray;
    chisquare(df: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    noncentral_chisquare(df: impl Into<Operand>, nonc: impl Into<Operand>, size: impl Into<Size>)
        -> NdArray;
    standard_cauchy(size: impl Into<Size>) -> NdArray;
    standard_t(df: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    vonmises(mu: impl Into<Operand>, kappa: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    pareto(a: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    weibull(a: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    power(a: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    laplace(loc: impl Into<Operand>, scale: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    gumbel(loc: impl Into<Operand>, scale: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    logistic(loc: impl Into<Operand>, scale: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    rayleigh(scale: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    wald(mean: impl Into<Operand>, scale: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    binomial(n: impl Into<Operand>, p: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    negative_binomial(n: impl Into<Operand>, p: impl Into<Operand>, size: impl Into<Size>)
        -> NdArray;
    poisson(lam: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    zipf(a: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    geometric(p: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    logseries(p: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    hypergeometric(
        ngood: impl Into<Operand>, nbad: impl Into<Operand>, nsample: impl Into<Operand>,
        size: impl Into<Size>
    ) -> NdArray;
    multinomial(n: impl Into<Operand>, pvals: impl Into<Operand>, size: impl Into<Size>)
        -> NdArray;
    dirichlet(alpha: impl Into<Operand>, size: impl Into<Size>) -> NdArray;
    multivariate_normal(mean: &NdArray, cov: &NdArray, size: impl Into<Size>) -> NdArray;
    multivariate_normal_with(mean: &NdArray, cov: &NdArray, opts: &MultivariateNormalOpts)
        -> NdArray;
}

/// [`RandomState::shuffle_slice`] of the [global](global) generator.
pub fn shuffle_slice<T>(x: &mut [T]) -> Result<()> {
    global()?.shuffle_slice(x)
}
