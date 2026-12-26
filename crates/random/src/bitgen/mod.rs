//! Seeding and bit generators (`bit_generator.pyx`, `_mt19937.pyx`, `_pcg64.pyx`, `_philox.pyx`, `_sfc64.pyx`).
//!
//! A bit generator turns a [`Seed`] into a stream of random bits, exactly the stream
//! NumPy produces from the same seed. [`BitSource`] is what distributions draw from;
//! [`BitGenerator`] adds state, seeding and jumping, and works as a trait object.
//!
//! ```
//! use rustynumpy_random::bitgen::{BitGenerator, PCG64};
//! let mut bits = PCG64::new(0)?;
//! assert_eq!(bits.random_raw(2)?, [0xa30febcfd9c2825f, 0x4510bdf882d9d721]);
//! let saved = bits.state();
//! let ahead = bits.jumped(1)?;
//! assert_ne!(ahead.state(), saved);
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```

mod mt19937;
mod mt19937_jump;
mod os;
mod pcg64;
mod philox;
mod seed_sequence;
mod seed_value;
mod sfc64;

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use rustynumpy_core::element::Element;
use rustynumpy_core::{Error, NdArray, Result, bail, err};

pub use mt19937::{LegacySeed, MT19937, Mt19937State};
pub use num_bigint::{BigInt, BigUint};
pub use os::fill_os_random;
pub use pcg64::{PCG64, PCG64DXSM, Pcg64State};
pub use philox::{Philox, PhiloxOpts, PhiloxState};
pub use seed_sequence::{
    DEFAULT_POOL_SIZE, ISeedSequence, SeedSequence, SeedSequenceOpts, SeedSequenceState,
    SeedlessSeedSequence, entropy_pool, words_from_pool,
};
pub use seed_value::{Seed, SeedValue, WideInt, coerce_to_uint32_array};
pub use sfc64::{SFC64, Sfc64State};

use crate::BitSource;

/// A seedable source of random bits (`numpy.random.BitGenerator`).
///
/// The concrete types also have inherent methods `spawn`, `jumped` and `advance` that take
/// any integer type and return the concrete type; through `dyn BitGenerator` the ones
/// below are used.
pub trait BitGenerator: BitSource + Any + fmt::Debug + Send + Sync {
    /// Name of the class in NumPy, for example `"PCG64"`.
    fn name(&self) -> &'static str;

    /// A new generator of the same type.
    fn with_seed_seq(&self, seed_seq: Arc<dyn ISeedSequence>) -> Result<Box<dyn BitGenerator>>;

    /// The seed sequence this generator was built from. `None` if its state was set
    /// without one (a Philox key, or legacy seeding).
    fn seed_seq(&self) -> Option<&Arc<dyn ISeedSequence>>;

    /// Replace the seed sequence without touching the state, as unpickling does.
    fn set_seed_seq(&mut self, seed_seq: Option<Arc<dyn ISeedSequence>>);

    /// A snapshot of the complete state.
    fn state(&self) -> BitGeneratorState;

    /// Restore a snapshot. Fails with a `ValueError` if it belongs to another kind of
    /// generator or holds an impossible buffer position.
    fn set_state(&mut self, state: &BitGeneratorState) -> Result<()>;

    /// An independent generator with the same state. The seed sequence stays shared, so
    /// children spawned from either differ.
    fn clone_box(&self) -> Box<dyn BitGenerator>;

    /// `n_children` new independent generators, seeded by spawning from the seed sequence.
    ///
    /// Fails with a `TypeError` if there is no seed sequence or it cannot spawn, and with
    /// an `OverflowError` if `n_children` does not fit 32 bits.
    fn spawn(&self, n_children: isize) -> Result<Vec<Box<dyn BitGenerator>>> {
        let children = spawn_seeds(self.seed_seq(), n_children)?;
        children.into_iter().map(|s| self.with_seed_seq(s)).collect()
    }

    /// A copy whose state is moved far ahead, `jumps` times the generator's fixed jump
    /// size, giving streams that do not overlap. Its seed sequence is a fresh one.
    ///
    /// Fails with an `AttributeError` for generators without this method.
    fn jumped(&self, jumps: BigInt) -> Result<Box<dyn BitGenerator>> {
        let _ = jumps;
        Err(no_attribute(self.name(), "jumped"))
    }

    /// Move the state as if `delta` raw values had been drawn, and forget buffered
    /// values. Negative steps go back.
    ///
    /// Fails with an `AttributeError` for generators without this method.
    fn advance(&mut self, delta: BigInt) -> Result<()> {
        let _ = delta;
        Err(no_attribute(self.name(), "advance"))
    }

    /// Fill `out` with consecutive raw values.
    fn fill_raw(&mut self, out: &mut [u64]) {
        for v in out {
            *v = self.next_raw();
        }
    }

    /// The next `n` raw values.
    ///
    /// Fails with a `ValueError` or `MemoryError`, without drawing, if they do not fit in
    /// memory.
    fn random_raw(&mut self, n: usize) -> Result<Vec<u64>> {
        let mut out = zeroed(n)?;
        self.fill_raw(&mut out);
        Ok(out)
    }

    /// Draw and drop `count` values with `next_u64` (`"uint64"`) or `next_double`
    /// (`"double"`). Used by NumPy's tests and to measure speed.
    fn benchmark(&mut self, count: usize, method: &str) -> Result<()> {
        match method {
            "uint64" => (0..count).for_each(|_| {
                std::hint::black_box(self.next_u64());
            }),
            "double" => (0..count).for_each(|_| {
                std::hint::black_box(self.next_double());
            }),
            _ => bail!(Value, "Unknown method"),
        }
        Ok(())
    }
}

impl dyn BitGenerator {
    /// This object as a concrete type, for example [`MT19937`].
    pub fn downcast_ref<T: BitGenerator>(&self) -> Option<&T> {
        (self as &dyn Any).downcast_ref()
    }
    /// Mutable form of `downcast_ref`.
    pub fn downcast_mut<T: BitGenerator>(&mut self) -> Option<&mut T> {
        (self as &mut dyn Any).downcast_mut()
    }
}

impl Clone for Box<dyn BitGenerator> {
    fn clone(&self) -> Self {
        (**self).clone_box()
    }
}

impl BitSource for Box<dyn BitGenerator> {
    fn next_u64(&mut self) -> u64 {
        (**self).next_u64()
    }
    fn next_u32(&mut self) -> u32 {
        (**self).next_u32()
    }
    fn next_double(&mut self) -> f64 {
        (**self).next_double()
    }
    fn next_raw(&mut self) -> u64 {
        (**self).next_raw()
    }
}

/// The value of `BitGenerator.state` for each kind of generator. Field names are the keys
/// of NumPy's dictionaries.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BitGeneratorState {
    MT19937(Mt19937State),
    PCG64(Pcg64State),
    PCG64DXSM(Pcg64State),
    Philox(PhiloxState),
    SFC64(Sfc64State),
}

impl BitGeneratorState {
    /// The `"bit_generator"` entry of the dictionary.
    pub fn bit_generator(&self) -> &'static str {
        match self {
            BitGeneratorState::MT19937(_) => "MT19937",
            BitGeneratorState::PCG64(_) => "PCG64",
            BitGeneratorState::PCG64DXSM(_) => "PCG64DXSM",
            BitGeneratorState::Philox(_) => "Philox",
            BitGeneratorState::SFC64(_) => "SFC64",
        }
    }
}

/// Create a generator from its class name, as unpickling does. Fails with a `ValueError`
/// for unknown names.
pub fn bit_generator_by_name(name: &str, seed: impl Into<Seed>) -> Result<Box<dyn BitGenerator>> {
    let seed = seed.into();
    Ok(match name {
        "MT19937" => Box::new(MT19937::new(seed)?),
        "PCG64" => Box::new(PCG64::new(seed)?),
        "PCG64DXSM" => Box::new(PCG64DXSM::new(seed)?),
        "Philox" => Box::new(Philox::new(seed)?),
        "SFC64" => Box::new(SFC64::new(seed)?),
        _ => bail!(Value, "{name} is not a known BitGenerator module."),
    })
}

fn no_attribute(class: &str, attribute: &str) -> Error {
    let module = match class {
        "PCG64DXSM" => "pcg64".to_owned(),
        _ => class.to_ascii_lowercase(),
    };
    err!(Attribute, "'numpy.random._{module}.{class}' object has no attribute '{attribute}'")
}

fn wrong_state(class: &str, kind: &str) -> Error {
    err!(Value, "state must be for a {class} {kind}")
}

fn spawn_seeds(
    seed_seq: Option<&Arc<dyn ISeedSequence>>,
    n_children: isize,
) -> Result<Vec<Arc<dyn ISeedSequence>>> {
    // The argument is a C int in NumPy, unlike that of `SeedSequence.spawn`.
    if i32::try_from(n_children).is_err() {
        bail!(Overflow, "value too large to convert to int");
    }
    seed_sequence::child_count(n_children)?;
    seed_seq.ok_or_else(seed_sequence::not_spawnable)?.spawn(n_children)
}

fn fresh_seed_seq() -> Result<Arc<dyn ISeedSequence>> {
    Seed::Os.into_sequence()
}

/// `np.zeros(n)` as a vector, with NumPy's errors for impossible sizes.
fn zeroed<T: Element + Default>(n: usize) -> Result<Vec<T>> {
    if isize::try_from(n).is_err() {
        bail!(Value, "Maximum allowed dimension exceeded");
    }
    if n > isize::MAX as usize / size_of::<T>() {
        bail!(
            Value,
            "array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum possible size."
        );
    }
    let mut out = Vec::new();
    if out.try_reserve_exact(n).is_err() {
        // Reports the failure in NumPy's words.
        NdArray::zeros(n, T::DTYPE)?;
        bail!(Memory, "Unable to allocate {n} elements of type {}", T::DTYPE);
    }
    out.resize(n, T::default());
    Ok(out)
}

/// The first `N` of the words that a seed sequence returned. Foreign implementations may
/// return more, and fail like an index in Python if they return fewer.
fn first_words<T: Copy, const N: usize>(words: &[T]) -> Result<[T; N]> {
    words.first_chunk().copied().ok_or_else(|| {
        let n = words.len();
        err!(Index, "index {n} is out of bounds for axis 0 with size {n}")
    })
}

/// `uint64_to_double` of `_common.pxd`: the upper 53 bits scaled to `[0, 1)`.
#[inline]
fn u64_to_double(v: u64) -> f64 {
    (v >> 11) as f64 * (1.0 / 9007199254740992.0)
}

/// Hands out a 64-bit draw as two 32-bit values, the lower half first.
#[derive(Clone, Copy, Debug, Default)]
struct U32Buffer {
    // A C int in NumPy; any nonzero value means that `uinteger` is waiting.
    has_uint32: i32,
    // Kept after use because it stays visible in the state.
    uinteger: u32,
}

impl U32Buffer {
    #[inline]
    fn next(&mut self, draw: impl FnOnce() -> u64) -> u32 {
        if self.has_uint32 != 0 {
            self.has_uint32 = 0;
            return self.uinteger;
        }
        let v = draw();
        self.has_uint32 = 1;
        self.uinteger = (v >> 32) as u32;
        v as u32
    }
}

/// Seeding methods and trait boilerplate shared by all generators. Expects
/// `fn from_seed_seq(Arc<dyn ISeedSequence>) -> Result<Self>` and a field `seed_seq`.
macro_rules! seeding {
    ($t:ident) => {
        impl $t {
            /// Generator seeded by an integer or a sequence of integers of any size, a
            /// seed sequence, or (for `None`) the operating system.
            ///
            /// Fails with a `ValueError` for negative integers.
            pub fn new(seed: impl Into<$crate::bitgen::Seed>) -> Result<$t> {
                Self::from_seed_seq(seed.into().into_sequence()?)
            }

            /// `n_children` new independent generators, seeded by spawning from the seed
            /// sequence. See [`BitGenerator::spawn`].
            pub fn spawn(&self, n_children: isize) -> Result<Vec<$t>> {
                $crate::bitgen::spawn_seeds(self.seed_seq.as_ref(), n_children)?
                    .into_iter()
                    .map(Self::from_seed_seq)
                    .collect()
            }
        }
    };
}
/// The [`BitGenerator`] methods that look the same in every implementation.
macro_rules! common_methods {
    ($name:literal) => {
        fn name(&self) -> &'static str {
            $name
        }
        fn with_seed_seq(&self, seed: Arc<dyn ISeedSequence>) -> Result<Box<dyn BitGenerator>> {
            Ok(Box::new(Self::from_seed_seq(seed)?))
        }
        fn seed_seq(&self) -> Option<&Arc<dyn ISeedSequence>> {
            self.seed_seq.as_ref()
        }
        fn set_seed_seq(&mut self, seed_seq: Option<Arc<dyn ISeedSequence>>) {
            self.seed_seq = seed_seq;
        }
        fn clone_box(&self) -> Box<dyn BitGenerator> {
            Box::new(self.clone())
        }
    };
}
use {common_methods, seeding};
