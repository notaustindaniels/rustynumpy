//! The sources of random bits: `bit_generator.pyx`, `_pcg64.pyx` and so on.

use super::draw::{Drawn, Outcome, Size, fill};
use super::kernel::{BitGen, Mt19937, Pcg64, Pcg64Dxsm, SeedableBitGen, Sfc64};
use super::{Seed, SeedSequence, kernel};
use crate::args::{Integer, IntoInteger};
use crate::error::Result;
use rustynumpy_core as engine;
use std::fmt;

/// `np.random.BitGenerator`: one of the bit generators, which a
/// [`Generator`](super::Generator) can be made from.
///
/// ```
/// # use rustynumpy as np;
/// use np::random::{BitGenerator, Generator, MT19937, SFC64, default_rng};
/// let mut fast = Generator::new(SFC64::new(1)?);
/// let mut old = Generator::new(MT19937::new(1)?);
/// assert_ne!(fast.random(())?, old.random(())?);
/// assert!(matches!(default_rng(1)?.bit_generator(), BitGenerator::PCG64(_)));
/// # Ok::<(), np::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
#[allow(missing_docs)]
pub enum BitGenerator {
    MT19937(Box<MT19937>),
    PCG64(PCG64),
    PCG64DXSM(PCG64DXSM),
    Philox(Philox),
    SFC64(SFC64),
}

/// The state of a bit generator as numbers, which can be stored and set again: what
/// `bit_generator.state` is in Python, with the same names.
///
/// ```
/// # use rustynumpy as np;
/// let mut rng = np::random::default_rng(42)?;
/// let state = rng.bit_generator().state();
/// let first = rng.random(3)?;
/// rng.bit_generator_mut().set_state(state)?;
/// assert_eq!(rng.random(3)?, first);
/// # Ok::<(), np::Error>(())
/// ```
///
/// To go back within a program, a copy of the generator is enough: `rng.clone()`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[allow(missing_docs)]
pub enum BitGeneratorState {
    /// `key` has 624 numbers.
    MT19937 { key: Vec<u32>, pos: i32 },
    PCG64 {
        state: u128,
        inc: u128,
        has_uint32: bool,
        uinteger: u32,
    },
    PCG64DXSM {
        state: u128,
        inc: u128,
        has_uint32: bool,
        uinteger: u32,
    },
    Philox {
        counter: [u64; 4],
        key: [u64; 2],
        buffer: [u64; 4],
        buffer_pos: i32,
        has_uint32: bool,
        uinteger: u32,
    },
    SFC64 {
        state: [u64; 4],
        has_uint32: bool,
        uinteger: u32,
    },
}

/// A bit generator as a source of bits for the distributions.
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq)]
pub struct Bits(pub(super) BitGenerator);

/// Defines the methods that all bit generators have. `Name(Kernel)` is a class with the state
/// that it consists of, `|state|` to read it and `|bits|` to set it.
macro_rules! bit_generators {
    ($(
        $(#[$doc:meta])*
        $Name:ident($Bits:ty) {
            get: |$get:ident| $state:expr,
            set: |$set:ident, $pattern:pat_param| $restore:expr,
            word: $word:literal
        }
    )*) => {
        $(
            $(#[$doc])*
            #[derive(Clone, PartialEq)]
            pub struct $Name {
                pub(super) bits: $Bits,
                /// `None` if the state comes from elsewhere.
                pub(super) seed_seq: Option<SeedSequence>,
            }

            impl $Name {
                #[doc = concat!("`np.random.", stringify!($Name), "(seed)`")]
                ///
                /// # Errors
                /// If the seed is negative, or no integer.
                #[track_caller]
                pub fn new(seed: impl Seed) -> Result<$Name> {
                    Ok($Name::from_sequence(seed.into_seed_sequence()?))
                }

                pub(super) fn from_sequence(seed: SeedSequence) -> $Name {
                    $Name {
                        bits: <$Bits>::from_seed_sequence(&seed.0),
                        seed_seq: Some(seed),
                    }
                }

                /// `bit_generator.state`
                pub fn state(&self) -> BitGeneratorState {
                    let $get = &self.bits;
                    $state
                }

                /// `bit_generator.state = state`
                ///
                /// # Errors
                /// If this is the state of another kind of bit generator.
                #[track_caller]
                pub fn set_state(&mut self, state: BitGeneratorState) -> Result<()> {
                    let $set = &mut self.bits;
                    match state {
                        $pattern => Ok($restore),
                        _ => Err(engine::Error::value(
                            concat!("state must be for a ", stringify!($Name), " ", $word),
                        ))?,
                    }
                }

                /// `bit_generator.random_raw(size)`: the numbers as they come out of the
                /// algorithm, as `u64`.
                ///
                /// # Errors
                /// If the size is negative or too large.
                #[track_caller]
                pub fn random_raw<S: Size>(&mut self, size: S) -> Result<Drawn<u64, S>> {
                    Ok(raw(&mut self.bits, size)?)
                }

                /// `bit_generator.seed_seq`: what the state was made from, if that is known.
                pub fn seed_seq(&self) -> Option<&SeedSequence> {
                    self.seed_seq.as_ref()
                }

                /// `bit_generator.spawn(n_children)`: new bit generators that are independent
                /// of this one and of each other.
                ///
                /// # Errors
                /// If the number is negative, or this one was not made from a seed.
                #[track_caller]
                pub fn spawn(&mut self, n_children: impl Integer) -> Result<Vec<$Name>> {
                    let children = spawn(&mut self.seed_seq, n_children.to_isize())?;
                    Ok(children.into_iter().map($Name::from_sequence).collect())
                }
            }

            impl fmt::Debug for $Name {
                fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.debug_tuple(stringify!($Name)).field(&self.state()).finish()
                }
            }
        )*

        impl BitGenerator {
            /// The name of the class: `PCG64`, for example.
            pub fn name(&self) -> &'static str {
                match self {
                    $(BitGenerator::$Name(_) => stringify!($Name),)*
                }
            }

            /// `bit_generator.state`
            pub fn state(&self) -> BitGeneratorState {
                match self {
                    $(BitGenerator::$Name(this) => this.state(),)*
                }
            }

            /// `bit_generator.state = state`
            ///
            /// # Errors
            /// If this is the state of another kind of bit generator.
            #[track_caller]
            pub fn set_state(&mut self, state: BitGeneratorState) -> Result<()> {
                match self {
                    $(BitGenerator::$Name(this) => this.set_state(state),)*
                }
            }

            /// `bit_generator.random_raw(size)`: the numbers as they come out of the
            /// algorithm, as `u64`.
            ///
            /// # Errors
            /// If the size is negative or too large.
            #[track_caller]
            pub fn random_raw<S: Size>(&mut self, size: S) -> Result<Drawn<u64, S>> {
                match self {
                    $(BitGenerator::$Name(this) => this.random_raw(size),)*
                }
            }

            /// `bit_generator.seed_seq`: what the state was made from, if that is known.
            pub fn seed_seq(&self) -> Option<&SeedSequence> {
                match self {
                    $(BitGenerator::$Name(this) => this.seed_seq(),)*
                }
            }

            /// `bit_generator.spawn(n_children)`: new bit generators of the same kind that are
            /// independent of this one and of each other.
            ///
            /// # Errors
            /// If the number is negative, or this one was not made from a seed.
            #[track_caller]
            pub fn spawn(&mut self, n_children: impl Integer) -> Result<Vec<BitGenerator>> {
                match self {
                    $(BitGenerator::$Name(this) => {
                        Ok(this.spawn(n_children)?.into_iter().map(BitGenerator::from).collect())
                    })*
                }
            }

            /// The same kind of bit generator with another seed.
            pub(super) fn reseeded(&self, seed: SeedSequence) -> BitGenerator {
                match self {
                    $(BitGenerator::$Name(_) => $Name::from_sequence(seed).into(),)*
                }
            }
        }

        impl BitGen for Bits {
            #[inline]
            fn next_u64(&mut self) -> u64 {
                match &mut self.0 {
                    $(BitGenerator::$Name(this) => this.bits.next_u64(),)*
                }
            }

            #[inline]
            fn next_u32(&mut self) -> u32 {
                match &mut self.0 {
                    $(BitGenerator::$Name(this) => this.bits.next_u32(),)*
                }
            }

            #[inline]
            fn next_f64(&mut self) -> f64 {
                match &mut self.0 {
                    $(BitGenerator::$Name(this) => this.bits.next_f64(),)*
                }
            }

            #[inline]
            fn next_raw(&mut self) -> u64 {
                match &mut self.0 {
                    $(BitGenerator::$Name(this) => this.bits.next_raw(),)*
                }
            }
        }
    };
}

bit_generators! {
    /// `np.random.MT19937`: the Mersenne Twister, which
    /// [`RandomState`](super::RandomState) uses.
    ///
    /// It is slower than the others and has a large state, but is known from many other programs.
    MT19937(Mt19937) {
        get: |bits| BitGeneratorState::MT19937 { key: bits.key.to_vec(), pos: bits.pos },
        set: |bits, BitGeneratorState::MT19937 { key, pos }| {
            let key = key.try_into().map_err(|_| engine::Error::value("state must be 624 longs"))?;
            *bits = Mt19937 { key, pos };
        },
        word: "PRNG"
    }

    /// `np.random.PCG64`: the bit generator of [`np::random::default_rng`](super::default_rng).
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::random::{Generator, PCG64};
    /// let mut rng = Generator::new(PCG64::new(42)?);
    /// assert_eq!(rng.random(())?, 0.7739560485559633);
    /// # Ok::<(), np::Error>(())
    /// ```
    PCG64(Pcg64) {
        get: |bits| BitGeneratorState::PCG64 {
            state: bits.state,
            inc: bits.inc,
            has_uint32: bits.has_uint32 != 0,
            uinteger: bits.uinteger,
        },
        set: |bits, BitGeneratorState::PCG64 { state, inc, has_uint32, uinteger }| {
            *bits = Pcg64 { state, inc, has_uint32: has_uint32.into(), uinteger };
        },
        word: "RNG"
    }

    /// `np.random.PCG64DXSM`: a variant of [`PCG64`] that is better for millions of parallel
    /// streams.
    PCG64DXSM(Pcg64Dxsm) {
        get: |bits| BitGeneratorState::PCG64DXSM {
            state: bits.state,
            inc: bits.inc,
            has_uint32: bits.has_uint32 != 0,
            uinteger: bits.uinteger,
        },
        set: |bits, BitGeneratorState::PCG64DXSM { state, inc, has_uint32, uinteger }| {
            *bits = Pcg64Dxsm { state, inc, has_uint32: has_uint32.into(), uinteger };
        },
        word: "RNG"
    }

    /// `np.random.Philox`: calculates every block of numbers from a counter and a key.
    ///
    /// Generators with different keys are independent, which is another way to parallel streams:
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::random::{Generator, Philox};
    /// let mut rngs = Vec::new();
    /// for i in 0..4 {
    ///     rngs.push(Generator::new(Philox::with_key(0x1234_5678 + i)));
    /// }
    /// assert_ne!(rngs[0].random(())?, rngs[1].random(())?);
    /// # Ok::<(), np::Error>(())
    /// ```
    Philox(kernel::Philox) {
        get: |bits| BitGeneratorState::Philox {
            counter: bits.counter,
            key: bits.key,
            buffer: bits.buffer,
            buffer_pos: bits.buffer_pos,
            has_uint32: bits.has_uint32 != 0,
            uinteger: bits.uinteger,
        },
        set: |bits, BitGeneratorState::Philox {
            counter, key, buffer, buffer_pos, has_uint32, uinteger
        }| {
            let has_uint32 = has_uint32.into();
            *bits = kernel::Philox { counter, key, buffer, buffer_pos, has_uint32, uinteger };
        },
        word: "PRNG"
    }

    /// `np.random.SFC64`: small, and the fastest one.
    SFC64(Sfc64) {
        get: |bits| BitGeneratorState::SFC64 {
            state: bits.state,
            has_uint32: bits.has_uint32 != 0,
            uinteger: bits.uinteger,
        },
        set: |bits, BitGeneratorState::SFC64 { state, has_uint32, uinteger }| {
            *bits = Sfc64 { state, has_uint32: has_uint32.into(), uinteger };
        },
        word: "RNG"
    }
}

/// `random_raw`
fn raw<S: Size>(bits: &mut impl BitGen, size: S) -> engine::Result<Drawn<u64, S>> {
    let values = fill(size.into_size(), |out: &mut [u64]| {
        out.fill_with(|| bits.next_raw());
    })?;
    Ok(Outcome::of(values))
}

/// New sequences for the children of a bit generator.
fn spawn(parent: &mut Option<SeedSequence>, n: isize) -> engine::Result<Vec<SeedSequence>> {
    if n < 0 {
        return Err(engine::Error::value("n_children must be non-negative"));
    }
    match parent {
        Some(parent) => parent.children(n),
        None => Err(engine::Error::type_(
            "The underlying SeedSequence does not implement spawning.",
        )),
    }
}

impl From<MT19937> for BitGenerator {
    fn from(bit_generator: MT19937) -> BitGenerator {
        BitGenerator::MT19937(Box::new(bit_generator))
    }
}

macro_rules! from {
    ($($Name:ident)*) => {$(
        impl From<$Name> for BitGenerator {
            fn from(bit_generator: $Name) -> BitGenerator {
                BitGenerator::$Name(bit_generator)
            }
        }
    )*};
}

from!(PCG64 PCG64DXSM Philox SFC64);

impl MT19937 {
    /// `bit_generator.jumped(jumps)`: a copy that is as far ahead as if it had made
    /// 2¹²⁸ × `jumps` numbers. `()` stands for one jump.
    pub fn jumped(&self, jumps: impl IntoInteger) -> MT19937 {
        MT19937 {
            bits: self.bits.jumped(jumps.into_integer().unwrap_or(1)),
            seed_seq: Some(SeedSequence::fresh()),
        }
    }
}

macro_rules! pcg64_methods {
    ($Name:ident) => {
        impl $Name {
            /// `bit_generator.jumped(jumps)`: a copy that is as far ahead as if it had made
            /// 210306068529402873165736369884012333109 × `jumps` numbers. `()` stands for one
            /// jump.
            pub fn jumped(&self, jumps: impl IntoInteger) -> $Name {
                let jumps = jumps.into_integer().unwrap_or(1);
                $Name {
                    bits: self.bits.jumped(jumps as i128 as u128),
                    seed_seq: Some(SeedSequence::fresh()),
                }
            }

            /// `bit_generator.advance(delta)`: goes on as if it had made `delta` numbers. A
            /// negative number goes back.
            ///
            /// ```
            /// # use rustynumpy as np;
            #[doc = concat!("use np::random::", stringify!($Name), ";")]
            #[doc = concat!("let mut bits = ", stringify!($Name), "::new(1)?;")]
            /// let first = bits.random_raw(())?;
            /// bits.advance(99);
            /// bits.advance(-100);
            /// assert_eq!(bits.random_raw(())?, first);
            /// # Ok::<(), np::Error>(())
            /// ```
            pub fn advance(&mut self, delta: i128) {
                self.bits.advance(delta as u128);
            }
        }
    };
}

pcg64_methods!(PCG64);
pcg64_methods!(PCG64DXSM);

impl Philox {
    /// `np.random.Philox(key=key)`: with a key instead of a seed. If there are two numbers of 64
    /// bits, the second one belongs to the upper half.
    pub fn with_key(key: u128) -> Philox {
        Philox {
            bits: kernel::Philox::from_key([key as u64, (key >> 64) as u64], [0; 4]),
            seed_seq: None,
        }
    }

    /// `np.random.Philox(seed, counter=counter)`: a new generator with the same key that starts
    /// with this counter, a number of 256 bits. The lowest ones come first.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::random::Philox;
    /// // np.random.Philox(7, counter=1)
    /// let mut philox = Philox::new(7)?.with_counter([1, 0, 0, 0]);
    /// assert_eq!(philox.random_raw(())?, Philox::new(7)?.random_raw(5)?.at(4)?);
    /// # Ok::<(), np::Error>(())
    /// ```
    pub fn with_counter(self, counter: [u64; 4]) -> Philox {
        let bits = kernel::Philox::from_key(self.bits.key, counter);
        Philox { bits, ..self }
    }

    /// `bit_generator.jumped(jumps)`: a copy whose counter is 2¹²⁸ × `jumps` ahead. `()` stands
    /// for one jump.
    pub fn jumped(&self, jumps: impl IntoInteger) -> Philox {
        let jumps = jumps.into_integer().unwrap_or(1);
        Philox {
            bits: self.bits.jumped(jumps as i128 as u128),
            seed_seq: Some(SeedSequence::fresh()),
        }
    }

    /// `bit_generator.advance(delta)`: adds `delta` to the counter. Each step stands for four
    /// numbers. A negative number goes back.
    pub fn advance(&mut self, delta: i128) {
        let sign = (delta >> 127) as u64;
        let (low, high) = (delta as u64, (delta >> 64) as u64);
        self.bits.advance([low, high, sign, sign]);
    }
}
