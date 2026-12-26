//! The compiled modules that the library stands in for, each as a table of names.
//!
//! | module of NumPy | table |
//! |---|---|
//! | `_core._multiarray_umath` | [`multiarray_umath`] |
//! | `_core._multiarray_tests` | [`multiarray_tests`] |
//! | `_core.{_umath,_rational,_struct_ufunc,_operand_flag}_tests` | [`umath_tests`] |
//! | `_core._simd` | [`simd`] |
//! | `linalg.{_umath_linalg,lapack_lite}` | [`linalg`] |
//! | `fft._pocketfft_umath` | [`fft`] |
//! | `random.*` | [`random`] |
//!
//! A name that is not ported yet stands as `missing_function(c"arange")` (or `missing_ufunc`,
//! `missing_class`, `missing_object`). To port it, replace that one line by
//! `function(Method::fastcall_keywords(c"arange", crate::array::arange))`; see [`table`].

pub mod capi;
pub mod compiled;
pub mod cpu;
mod cpu_targets;
pub mod creation;
pub mod dates;
pub mod docstring;
pub mod fft;
pub mod functions;
pub mod linalg;
pub mod memory;
pub mod multiarray_tests;
pub mod multiarray_umath;
pub mod placeholder;
pub mod products;
pub mod random;
pub mod selftest;
mod selftest_dtypes;
pub mod simd;
pub mod strings;
pub mod table;
pub mod umath_tests;

table::export_modules! {
    PyInit__multiarray_umath => multiarray_umath::MODULE;
    PyInit__multiarray_tests => multiarray_tests::MODULE;
    PyInit__umath_tests => umath_tests::UMATH_TESTS;
    PyInit__rational_tests => umath_tests::RATIONAL_TESTS;
    PyInit__struct_ufunc_tests => umath_tests::STRUCT_UFUNC_TESTS;
    PyInit__operand_flag_tests => umath_tests::OPERAND_FLAG_TESTS;
    PyInit__simd => simd::MODULE;
    PyInit__umath_linalg => linalg::UMATH_LINALG;
    PyInit_lapack_lite => linalg::LAPACK_LITE;
    PyInit__pocketfft_umath => fft::MODULE;
    PyInit__bounded_integers => random::BOUNDED_INTEGERS;
    PyInit__common => random::COMMON;
    PyInit__generator => random::GENERATOR;
    PyInit__mt19937 => random::MT19937;
    PyInit__pcg64 => random::PCG64;
    PyInit__philox => random::PHILOX;
    PyInit__sfc64 => random::SFC64;
    PyInit_bit_generator => random::BIT_GENERATOR;
    PyInit_mtrand => random::MTRAND;
    PyInit__rustynumpy => selftest::MODULE;
}
