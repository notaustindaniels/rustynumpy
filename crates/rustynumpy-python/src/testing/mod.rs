//! The compiled modules that only NumPy's own tests use. They get to what Python code
//! cannot reach: how extensions define ufuncs, and parts of the library that have no
//! interface of their own.

mod multiarray_tests;
mod operand_flag_tests;
mod rational;
mod scaled_float;
mod simd;
mod struct_ufunc_tests;
mod umath_tests;

pub use multiarray_tests::multiarray_tests;
pub use operand_flag_tests::operand_flag_tests;
pub use rational::rational_tests;
pub use scaled_float::get_sfloat_dtype;
pub use simd::simd;
pub use struct_ufunc_tests::struct_ufunc_tests;
pub use umath_tests::umath_tests;

/// Returns its argument. Tests of `np.ctypeslib` call it from Python.
#[unsafe(no_mangle)]
pub extern "C" fn forward_pointer(pointer: *mut std::ffi::c_void) -> *mut std::ffi::c_void {
    pointer
}
