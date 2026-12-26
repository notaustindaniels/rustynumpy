//! What the compiled modules of NumPy's test suite hold: `_multiarray_tests`, `_umath_tests`,
//! `_rational_tests`, `_struct_ufunc_tests`, `_operand_flag_tests` and `_simd`
//! (`_core/src/multiarray/_multiarray_tests.c.src`, `_core/src/umath/_*tests.c*`, `_core/src/_simd`).
//!
//! The functions exist so that Python can reach code that has no name in NumPy's own namespace. Each
//! of them calls what took the place of the C code it is meant for. The names are listed in
//! [`module::multiarray_tests`](crate::module::multiarray_tests),
//! [`module::umath_tests`](crate::module::umath_tests) and [`module::simd`](crate::module::simd).

pub mod arrays;
pub mod casts;
pub mod converters;
pub mod extint;
pub mod identity_hash;
pub mod iterators;
pub mod math;
pub mod objects;
pub mod overlap;
pub mod rational;
pub mod scaled_float;
pub mod simd;
pub mod umath;
