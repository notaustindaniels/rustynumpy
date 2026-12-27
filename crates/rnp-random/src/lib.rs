//! NumPy's bit generators, seeding and random distributions in Rust.
//!
//! A port of the native code of `numpy.random` 2.5.3. The same seed gives the
//! same numbers as in NumPy, bit for bit.
//!
//! ```
//! use rnp_random::{ChoiceOptions, default_rng};
//!
//! // The numbers of numpy.random.default_rng(42).
//! let mut rng = default_rng(42);
//! assert_eq!(rng.integers(0..10, 5)?, [0, 7, 6, 4, 4]);
//! assert_eq!(
//!     rng.normal(0.0, 1.0, 2)?,
//!     [0.9405647163912139, -1.9510351886538364]
//! );
//!
//! let mut cards = [1, 2, 3, 4, 5];
//! rng.shuffle(&mut cards);
//! assert_eq!(cards, [4, 5, 2, 1, 3]);
//!
//! let distinct = ChoiceOptions {
//!     replace: false,
//!     ..Default::default()
//! };
//! assert_eq!(rng.choice_indices(100, 3, distinct)?, [78, 74, 71]);
//! # Ok::<(), rnp_random::RandomError>(())
//! ```
//!
//! # Overview
//!
//! * [`Generator`], made by [`default_rng`] or from any bit generator, is
//!   NumPy's current API. [`RandomState`] reproduces the frozen streams of
//!   `numpy.random.seed` and the functions of `numpy.random` itself.
//! * [`Pcg64`] (the default), [`Pcg64Dxsm`], [`Mt19937`], [`Philox`] and
//!   [`Sfc64`] implement [`BitGen`]. Their fields are their complete state.
//!   [`SeedSequence`] turns seeds into initial states and spawns independent
//!   streams.
//! * The methods are thin wrappers over functions that carry the names of
//!   NumPy's C functions and take any `BitGen`: see [`distributions`],
//!   [`bounded`], [`sampling`] and, for `RandomState`, [`legacy`].
//!   Unlike the methods, they do not check their parameters. The checks, with
//!   NumPy's error messages, are in [`constraints`].
//! * [`CBitGen`] has the layout of NumPy's `bitgen_t`, for exchanging bit
//!   generators with C and Python code.
//!
//! # Reproducibility
//!
//! Most distributions call `log`, `exp`, `pow` and other functions of the
//! platform's math library, as NumPy does. Where NumPy runs with another
//! library, or was compiled to use fused multiply-add instructions, the last
//! bits of floating point results may differ. Integers from the bit generators,
//! uniform doubles, bounded integers, shuffling and choices without
//! probabilities never depend on it.

mod bitgen;
pub mod bounded;
#[cfg(feature = "c-api")]
mod capi;
mod cmath;
pub mod constraints;
pub mod distributions;
mod error;
mod generator;
mod hypergeometric;
pub mod legacy;
mod mt19937;
mod multivariate;
mod pcg64;
mod philox;
mod random_state;
pub mod sampling;
pub mod seed_sequence;
mod sfc64;
mod size;
mod splitmix64;
mod ziggurat;

pub use bitgen::{
    BitGen, CBitGen, NextDoubleFn, NextUint32Fn, NextUint64Fn, SeedableBitGen, uint64_to_double,
};
pub use error::{ErrorKind, RandomError, Result};
pub use generator::{Generator, IntegerRange, default_rng};
pub use hypergeometric::*;
pub use mt19937::Mt19937;
pub use multivariate::*;
pub use pcg64::{Pcg64, Pcg64Dxsm};
pub use philox::Philox;
pub use random_state::{LegacySeed, RandomState};
pub use sampling::ChoiceOptions;
pub use seed_sequence::SeedSequence;
pub use sfc64::Sfc64;
pub use size::Size;
pub use splitmix64::SplitMix64;
