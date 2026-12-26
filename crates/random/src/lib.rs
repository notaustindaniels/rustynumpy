//! Random number generation: a port of `numpy.random` with identical streams.
//!
//! [`default_rng`] makes a [`Generator`], which draws from many distributions. [`mtrand`] is the
//! legacy `RandomState`. Both build on [`common`], as does the Python extension; [`bitgen`] and
//! [`dist`] are kernels without arrays.

pub mod bitgen;
pub mod common;
pub mod dist;
pub mod generator;
pub mod mtrand;
pub mod source;

pub use bitgen::{
    BitGenerator, BitGeneratorState, MT19937, PCG64, PCG64DXSM, Philox, SFC64, SeedSequence,
};
pub use generator::{Generator, SharedBitGenerator, default_rng};
pub use mtrand::RandomState;
pub use source::BitSource;
