//! Random number generation: a port of `numpy.random` with identical streams.
//!
//! `bitgen` and `dist` are kernels without arrays. [`generator`] is the modern
//! `Generator`, [`mtrand`] the legacy `RandomState`.

pub mod bitgen;
pub mod dist;
pub mod generator;
pub mod mtrand;
pub mod source;

pub use source::BitSource;
