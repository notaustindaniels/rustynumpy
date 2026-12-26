//! The modern interface of `numpy.random`: `Generator` and `default_rng`
//! (`random/_generator.pyx`).
//!
//! ```
//! use rustynumpy_core::NdArray;
//! use rustynumpy_random::default_rng;
//! let rng = default_rng(12345)?;
//! assert_eq!(rng.random(None)?.item::<f64>()?, 0.22733602246716966);
//! assert_eq!(rng.integers(0, 10, 5)?.shape(), [5]);
//! let loc = NdArray::from_vec(vec![0.0, 100.0]);
//! assert_eq!(rng.normal(loc, 1.0, (3, 2))?.shape(), [3, 2]);
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```

mod options;
mod sampling;
mod shared;
mod state;
mod variates;

use std::fmt;
use std::sync::{Mutex, PoisonError};

use rustynumpy_core::error::Result;

use crate::bitgen::{BitGenerator, MT19937, PCG64, PCG64DXSM, Philox, SFC64, Seed};
use crate::dist::Binomial;

pub use crate::common::{CheckValid, MultivariateNormalMethod, Size};
pub use options::{
    ChoiceOpts, IntegersOpts, MultivariateHypergeometricMethod, MultivariateHypergeometricOpts,
    MultivariateNormalOpts, PermutedOpts, RandomOpts, StandardExponentialMethod,
    StandardExponentialOpts, StandardGammaOpts, StandardNormalOpts,
};
pub(crate) use sampling::{bytes, index, numbers, numbers_below};
pub use shared::SharedBitGenerator;
pub use state::StateValue;
pub(crate) use variates::{alphas, was_rounded};

/// Draws random numbers from many distributions (`numpy.random.Generator`), with the same results
/// as NumPy for the same bit generator, seed and calls.
///
/// [`default_rng`] makes one with the recommended bit generator [`PCG64`], and [`Generator::new`]
/// one with any other.
///
/// * The parameters of distributions are numbers or arrays (`impl Into<Operand>`), which are
///   broadcast. One variate is drawn for each element of the result.
/// * `size` is the shape of the result, or `None` for that of the parameters; see [`Size`].
/// * All results are arrays. A single variate is one without dimensions.
/// * Methods take `&self`, so threads can share a generator. Each call has the bit generator for
///   itself, but in which order threads get it is open. Generators from [`Generator::spawn`] make
///   the results of threads reproducible.
///
/// Invalid parameters are a `ValueError` with the message of NumPy; then nothing has been drawn.
pub struct Generator {
    bits: SharedBitGenerator,
    /// What the last draws from a binomial distribution calculated.
    binomial: Mutex<Binomial>,
}

impl Generator {
    /// A generator that gets its bits from a bit generator, such as [`PCG64`], [`MT19937`] or a
    /// [`SharedBitGenerator`].
    ///
    /// ```
    /// use rustynumpy_random::{Generator, MT19937};
    /// let rng = Generator::new(MT19937::new(1)?);
    /// assert_eq!(rng.to_string(), "Generator(MT19937)");
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn new(bit_generator: impl Into<SharedBitGenerator>) -> Generator {
        Generator { bits: bit_generator.into(), binomial: Mutex::default() }
    }

    /// The bit generator, for its state or to share it.
    ///
    /// ```
    /// use rustynumpy_random::default_rng;
    /// let rng = default_rng(1)?;
    /// let state = rng.bit_generator().state();
    /// let first = rng.random(3)?.to_vec::<f64>()?;
    /// rng.bit_generator().set_state(&state)?;
    /// assert_eq!(rng.random(3)?.to_vec::<f64>()?, first);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn bit_generator(&self) -> &SharedBitGenerator {
        &self.bits
    }

    /// `n_children` new generators whose streams are independent of each other and of this one.
    /// Another call returns other ones.
    ///
    /// Fails with a `TypeError` if the bit generator has no seed sequence.
    ///
    /// ```
    /// use rustynumpy_random::default_rng;
    /// let children = default_rng(1)?.spawn(3)?;
    /// let first: Vec<f64> =
    ///     children.iter().map(|rng| rng.random(None)?.item()).collect::<Result<_, _>>()?;
    /// assert!(first[0] != first[1] && first[1] != first[2]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn spawn(&self, n_children: usize) -> Result<Vec<Generator>> {
        let n_children = isize::try_from(n_children).unwrap_or(isize::MAX);
        let children = self.bits.lock().spawn(n_children)?;
        Ok(children.into_iter().map(Generator::new).collect())
    }

    /// Run `body` with what is remembered for the binomial distribution. Nothing is locked in the
    /// meantime: other threads calculate the values again.
    fn with_binomial<R>(&self, body: impl FnOnce(&mut Binomial) -> R) -> R {
        let place = || self.binomial.lock().unwrap_or_else(PoisonError::into_inner);
        let mut cache = std::mem::take(&mut *place());
        let result = body(&mut cache);
        *place() = cache;
        result
    }
}

/// `Generator(PCG64)`, for example.
impl fmt::Display for Generator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Generator({})", self.bits.name())
    }
}

impl fmt::Debug for Generator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// What [`default_rng`] accepts: seeds, bit generators and generators.
pub trait IntoGenerator {
    /// The generator that `np.random.default_rng` returns for the argument.
    fn into_generator(self) -> Result<Generator>;
}

/// Seeds of a new [`PCG64`].
impl<T: Into<Seed>> IntoGenerator for T {
    fn into_generator(self) -> Result<Generator> {
        Ok(Generator::new(PCG64::new(self)?))
    }
}
/// The generator itself.
impl IntoGenerator for Generator {
    fn into_generator(self) -> Result<Generator> {
        Ok(self)
    }
}
macro_rules! into_generator {
    ($($t:ty),*) => {$(
        /// A generator with this bit generator.
        impl IntoGenerator for $t {
            fn into_generator(self) -> Result<Generator> {
                Ok(Generator::new(self))
            }
        }
    )*};
}
into_generator!(
    SharedBitGenerator,
    &SharedBitGenerator,
    Box<dyn BitGenerator>,
    MT19937,
    PCG64,
    PCG64DXSM,
    Philox,
    SFC64
);

/// A new [`Generator`] with a [`PCG64`] (`numpy.random.default_rng`).
///
/// The seed is `()` or `None` for a different stream each time, an integer or a sequence of them, or
/// a [`SeedSequence`](crate::bitgen::SeedSequence). A bit generator is used as it is, and a
/// [`Generator`] returned unchanged.
///
/// ```
/// use rustynumpy_random::{MT19937, default_rng};
/// assert_eq!(default_rng(7)?.random(2)?.shape(), [2]);
/// assert_eq!(default_rng([1, 2, 3])?.to_string(), "Generator(PCG64)");
/// assert_eq!(default_rng(MT19937::new(7)?)?.to_string(), "Generator(MT19937)");
/// let (a, b) = (default_rng(())?.random(None)?, default_rng(None)?.random(None)?);
/// assert_ne!(a.item::<f64>()?, b.item::<f64>()?);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn default_rng(seed: impl IntoGenerator) -> Result<Generator> {
    seed.into_generator()
}
