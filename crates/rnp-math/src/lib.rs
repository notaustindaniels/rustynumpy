//! NumPy's npymath in Rust: half precision, complex numbers, scalar math and
//! floating point status.
//!
//! This is the bottom layer of rustynumpy. It has no dependencies and knows
//! nothing about arrays; every function works on single values.

pub mod complex;
pub mod float;
pub mod fpstatus;
pub mod half;

pub use complex::{Complex, c64, c128};
pub use float::Float;
pub use half::f16;
