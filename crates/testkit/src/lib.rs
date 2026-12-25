//! Golden-file differential tests: replay what real NumPy did and compare.
//!
//! * [`raw`]: plain records for kernels that know nothing about arrays.
//!
//! Golden tests live in `crates/<crate>/tests`, never in `#[cfg(test)]` modules:
//! this crate links the normal build of `rustynumpy-core`, whose types differ from
//! those of a unit-test build of the same crate.

pub mod raw;
