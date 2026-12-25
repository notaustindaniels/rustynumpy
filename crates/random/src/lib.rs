//! Random number generation: a port of `numpy.random` with identical streams.

pub mod bitgen;
pub mod dist;
pub mod source;

pub use source::BitSource;
