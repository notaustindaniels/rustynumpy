//! `RandomState` and the functions of `numpy.random` (`random/mtrand.pyx`).
//!
//! The streams of [`RandomState`] have not changed since NumPy 1.16 and will not change any more. For
//! new programs [`Generator`](crate::Generator) is the better choice: it is faster and has fewer
//! surprises.
//!
//! The functions of this module, such as [`normal`] and [`randint`], are the methods of one
//! `RandomState` that the whole program shares; [`seed`] makes their results reproducible.
//!
//! ```
//! use rustynumpy_random::RandomState;
//! let rng = RandomState::new(12345)?;
//! assert_eq!(rng.randint(0, 10, 5)?.to_vec::<i64>()?, [2, 5, 1, 4, 9]);
//! assert_eq!(rng.normal(0.0, 1.0, (2, 3))?.shape(), [2, 3]);
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```

mod functions;
pub mod matlib;
mod options;
mod sampling;
mod state;
mod variates;

use std::cell::Cell;
use std::fmt;
use std::sync::{Mutex, MutexGuard, PoisonError};

use rustynumpy_core::array::NdArray;
use rustynumpy_core::bail;
use rustynumpy_core::error::Result;

use crate::bitgen::{BitGenerator, LegacySeed, MT19937, PCG64, PCG64DXSM, Philox, SFC64};
use crate::bitgen::{Seed, SeedValue};
use crate::common::{FillKernel, Stream};
use crate::dist::Binomial;
use crate::dist::legacy::SavedGauss;
use crate::generator::SharedBitGenerator;

pub use crate::common::{CheckValid, Size};
pub use functions::*;
pub use options::{ChoiceOpts, MultivariateNormalOpts, RandintOpts, RandomIntegersOpts};
pub use state::{LegacyState, SavedState, State};

/// The legacy generator of random numbers (`numpy.random.RandomState`), with the same results as
/// NumPy for the same seed and calls.
///
/// It usually gets its bits from an [`MT19937`]. Like those of [`Generator`](crate::Generator), its
/// methods take numbers or arrays as parameters of a distribution and a [`Size`], return arrays, and
/// can be called by several threads: each call has the state for itself.
///
/// Normal variates are made in pairs. The second one is kept for the next call that needs one, so it
/// belongs to the [state](RandomState::get_state).
pub struct RandomState {
    inner: Mutex<Inner>,
    /// What the last draws from a binomial distribution calculated.
    binomial: Mutex<Binomial>,
}

struct Inner {
    bits: SharedBitGenerator,
    /// Not 0 if `gauss` is the next normal variate. NumPy keeps whatever `set_state` got.
    has_gauss: i32,
    gauss: f64,
}

impl RandomState {
    /// A generator with a seed, or with a bit generator of its own.
    ///
    /// * The seed is an integer below `2**32`, or an array, slice or vector of them. With `()` or
    ///   `None` the stream is another one each time.
    /// * A bit generator, such as a [`PCG64`], is used as it is.
    ///
    /// Other seeds are a `ValueError`.
    ///
    /// ```
    /// use rustynumpy_random::{PCG64, RandomState};
    /// let first = RandomState::new(42)?.random_sample(None)?.item::<f64>()?;
    /// assert_eq!(first, 0.3745401188473625);
    /// assert_eq!(RandomState::new([1, 2, 3])?.to_string(), "RandomState(MT19937)");
    /// assert_eq!(RandomState::new(PCG64::new(1)?)?.to_string(), "RandomState(PCG64)");
    /// assert!(RandomState::new(-1).is_err());
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn new(seed: impl IntoRandomState) -> Result<RandomState> {
        seed.into_random_state()
    }

    fn with_bit_generator(bits: SharedBitGenerator) -> RandomState {
        let inner = Mutex::new(Inner { bits, has_gauss: 0, gauss: 0.0 });
        RandomState { inner, binomial: Mutex::default() }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        // A draw that panicked leaves a valid state.
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The bit generator, to share it with a [`Generator`](crate::Generator), for example.
    ///
    /// ```
    /// use rustynumpy_random::{Generator, RandomState};
    /// let legacy = RandomState::new(1)?;
    /// let rng = Generator::new(legacy.bit_generator());
    /// let first = rng.random(None)?.item::<f64>()?;
    /// assert_eq!(first, RandomState::new(1)?.random_sample(None)?.item::<f64>()?);
    /// assert_ne!(first, legacy.random_sample(None)?.item::<f64>()?);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn bit_generator(&self) -> SharedBitGenerator {
        self.lock().bits.clone()
    }

    /// `_initialize_bit_generator`
    fn attach(&self, bits: SharedBitGenerator) {
        *self.lock() = Inner { bits, has_gauss: 0, gauss: 0.0 };
    }

    /// Start again with another seed; see [`RandomState::new`] for what it can be.
    ///
    /// Fails with a `TypeError` if the bit generator is no [`MT19937`]. The state stays as it was if
    /// the seed is wrong.
    ///
    /// ```
    /// use rustynumpy_random::RandomState;
    /// let rng = RandomState::new(None)?;
    /// rng.seed(7)?;
    /// let first = rng.standard_normal(3)?.to_vec::<f64>()?;
    /// rng.seed(7)?;
    /// assert_eq!(rng.standard_normal(3)?.to_vec::<f64>()?, first);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn seed(&self, seed: impl IntoLegacySeed) -> Result<()> {
        if !self.lock().has_mt19937() {
            bail!(Type, "can only re-seed a MT19937 BitGenerator");
        }
        let seed = seed.into_legacy_seed()?;
        let mut inner = self.lock();
        match inner.bits.lock().downcast_mut::<MT19937>() {
            Some(bits) => bits.legacy_seeding(seed)?,
            // Another thread has exchanged it.
            None => bail!(Type, "can only re-seed a MT19937 BitGenerator"),
        }
        (inner.has_gauss, inner.gauss) = (0, 0.0);
        Ok(())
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

impl Inner {
    /// Is the bit generator an instance of `MT19937`, and no other type with such a state?
    fn has_mt19937(&self) -> bool {
        self.bits.lock().downcast_ref::<MT19937>().is_some()
    }
}

/// `RandomState(MT19937)`, for example.
impl fmt::Display for RandomState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RandomState({})", self.bit_generator().name())
    }
}

impl fmt::Debug for RandomState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// The state during one call of a method.
struct Draws<'a> {
    state: &'a RandomState,
    /// The normal variate that is left over, while the lock is held.
    saved: Cell<SavedGauss>,
}

impl<'a> Draws<'a> {
    fn new(state: &'a RandomState) -> Draws<'a> {
        Draws { state, saved: Cell::default() }
    }

    /// Run `body`, a single draw, with the normal variate that is left over.
    #[inline]
    fn gauss<R>(&self, body: impl FnOnce(&mut SavedGauss) -> R) -> R {
        let mut saved = self.saved.get();
        let result = body(&mut saved);
        self.saved.set(saved);
        result
    }
}

impl Stream for Draws<'_> {
    type Bits = dyn BitGenerator;

    #[inline]
    fn locked<R>(&self, body: impl FnOnce(&mut dyn BitGenerator) -> Result<R>) -> Result<R> {
        let mut inner = self.state.lock();
        let had_gauss = inner.has_gauss != 0;
        self.saved.set(SavedGauss { has_gauss: had_gauss, gauss: inner.gauss });
        let result = inner.bits.locked(body);
        let saved = self.saved.get();
        inner.gauss = saved.gauss;
        if saved.has_gauss != had_gauss {
            inner.has_gauss = saved.has_gauss.into();
        }
        result
    }

    fn fill<T, K: FillKernel<T>>(&self, kernel: K, out: &mut [T]) -> Result<()> {
        // These kernels use no normal variates.
        self.state.lock().bits.fill(kernel, out)
    }
}

/// What [`RandomState::seed`] accepts: integers, sequences of them, arrays, and `()` or `None`.
pub trait IntoLegacySeed: Sized {
    /// The seed for the initialisation that `RandomState` has always had.
    fn into_legacy_seed(self) -> Result<LegacySeed>;

    /// The seed for a new bit generator of any type. By default this is the same value.
    fn into_seed(self) -> Result<Seed> {
        Ok(match self.into_legacy_seed()? {
            LegacySeed::Os => ().into(),
            LegacySeed::Int(seed) => seed.into(),
            LegacySeed::Array(seed) => seed.into(),
        })
    }
}

impl<T: Into<LegacySeed>> IntoLegacySeed for T {
    fn into_legacy_seed(self) -> Result<LegacySeed> {
        Ok(self.into())
    }
}

/// An array of integers. If it has only one element, this is the seed.
impl IntoLegacySeed for &NdArray {
    fn into_legacy_seed(self) -> Result<LegacySeed> {
        LegacySeed::from_array(self)
    }
    fn into_seed(self) -> Result<Seed> {
        Ok(SeedValue::from_array(self)?.into())
    }
}

/// What [`RandomState::new`] accepts: seeds and bit generators.
pub trait IntoRandomState {
    /// The generator that `np.random.RandomState` returns for the argument.
    fn into_random_state(self) -> Result<RandomState>;
}

/// Seeds of a new [`MT19937`].
impl<T: IntoLegacySeed> IntoRandomState for T {
    fn into_random_state(self) -> Result<RandomState> {
        let bits = MT19937::from_legacy_seed(self.into_legacy_seed()?)?;
        Ok(RandomState::with_bit_generator(bits.into()))
    }
}

macro_rules! into_random_state {
    ($($t:ty),*) => {$(
        /// A generator with this bit generator.
        impl IntoRandomState for $t {
            fn into_random_state(self) -> Result<RandomState> {
                Ok(RandomState::with_bit_generator(self.into()))
            }
        }
    )*};
}
into_random_state!(
    SharedBitGenerator,
    &SharedBitGenerator,
    Box<dyn BitGenerator>,
    MT19937,
    PCG64,
    PCG64DXSM,
    Philox,
    SFC64
);
