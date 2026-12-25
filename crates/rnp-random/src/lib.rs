//! NumPy's bit generators, seeding and random distributions in Rust.

mod bitgen;
pub mod bounded;
mod cmath;
pub mod distributions;
mod error;
mod hypergeometric;
pub mod legacy;
mod mt19937;
mod pcg64;
mod philox;
pub mod seed_sequence;
mod sfc64;
mod splitmix64;
mod ziggurat;

pub use bitgen::{
    BitGen, CBitGen, NextDoubleFn, NextUint32Fn, NextUint64Fn, SeedableBitGen, uint64_to_double,
};
pub use error::{ErrorKind, RandomError, Result};
pub use hypergeometric::*;
pub use mt19937::Mt19937;
pub use pcg64::{Pcg64, Pcg64Dxsm};
pub use philox::Philox;
pub use seed_sequence::SeedSequence;
pub use sfc64::Sfc64;
pub use splitmix64::SplitMix64;
