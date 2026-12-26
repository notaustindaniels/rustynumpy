//! The modules with ufuncs and dtypes for NumPy's tests (`_core/src/umath/_umath_tests.c.src`,
//! `_rational_tests.c`, `_struct_ufunc_tests.c`, `_operand_flag_tests.c`).

use super::table::{Entry, Module, missing_class, missing_function, missing_ufunc, text};
use crate::dtype::DTYPE_META;

/// `numpy._core._umath_tests`
pub static UMATH_TESTS: Module =
    Module::new(c"numpy._core._umath_tests", &[UMATH_TESTS_ENTRIES]).before(super::cpu::init);

#[rustfmt::skip]
static UMATH_TESTS_ENTRIES: &[Entry] = &[
    missing_function(c"test_signature"),
    missing_function(c"test_dispatch"),
    missing_function(c"replace_loop"),
    missing_function(c"restore_loop"),
    text(c"__version__", "0.1"),
    missing_ufunc(c"always_error", 2, 1),
    missing_ufunc(c"always_error_unary", 1, 1),
    missing_ufunc(c"always_error_gufunc", 2, 1),
    missing_ufunc(c"inner1d", 2, 1),
    missing_ufunc(c"innerwt", 3, 1),
    missing_ufunc(c"matrix_multiply", 2, 1),
    missing_ufunc(c"matmul", 2, 1),
    missing_ufunc(c"euclidean_pdist", 1, 1),
    missing_ufunc(c"cumsum", 1, 1),
    missing_ufunc(c"inner1d_no_doc", 2, 1),
    missing_ufunc(c"cross1d", 2, 1),
    missing_ufunc(c"_pickleable_module_global_ufunc", 0, 0),
    missing_ufunc(c"indexed_negative", 1, 1),
    missing_ufunc(c"conv1d_full", 2, 1),
];

/// `numpy._core._rational_tests`
pub static RATIONAL_TESTS: Module =
    Module::new(c"numpy._core._rational_tests", &[RATIONAL_TESTS_ENTRIES]);

#[rustfmt::skip]
static RATIONAL_TESTS_ENTRIES: &[Entry] = &[
    missing_class(c"rational", c"numpy._core._rational_tests.rational").base("numpy._core._multiarray_umath:generic").subclassable(),
    missing_class(c"rational2", c"numpy._core._rational_tests.rational2").base("rational"),
    missing_class(c"Rational2DType", c"numpy._core._rational_tests.Rational2DType").base("numpy._core._multiarray_umath:dtype").metaclass(&DTYPE_META),
    missing_ufunc(c"matrix_multiply", 2, 1),
    missing_ufunc(c"test_add", 2, 1),
    missing_ufunc(c"test_add_rationals", 2, 1),
    missing_ufunc(c"numerator", 1, 1),
    missing_ufunc(c"denominator", 1, 1),
    missing_ufunc(c"gcd", 2, 1),
    missing_ufunc(c"lcm", 2, 1),
];

/// `numpy._core._struct_ufunc_tests`
pub static STRUCT_UFUNC_TESTS: Module =
    Module::new(c"numpy._core._struct_ufunc_tests", &[STRUCT_UFUNC_TESTS_ENTRIES]);

#[rustfmt::skip]
static STRUCT_UFUNC_TESTS_ENTRIES: &[Entry] = &[
    missing_function(c"register_fail"),
    missing_ufunc(c"add_triplet", 2, 1),
];

/// `numpy._core._operand_flag_tests`
pub static OPERAND_FLAG_TESTS: Module =
    Module::new(c"numpy._core._operand_flag_tests", &[OPERAND_FLAG_TESTS_ENTRIES]);

#[rustfmt::skip]
static OPERAND_FLAG_TESTS_ENTRIES: &[Entry] = &[
    missing_ufunc(c"inplace_add", 2, 0),
];
