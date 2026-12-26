//! The modules with ufuncs and dtypes for NumPy's tests (`_core/src/umath/_umath_tests.c.src`,
//! `_rational_tests.c`, `_struct_ufunc_tests.c`, `_operand_flag_tests.c`).

use std::sync::LazyLock;

use pyo3::prelude::*;
use rustynumpy_core::ufunc::UFunc;

use super::table::{Entry, Module, class, function, object, text};
use crate::runtime::Object;
use crate::testmods::rational::{
    self, dtype::RATIONAL2_DTYPE, scalar::RATIONAL, scalar::RATIONAL2,
};
use crate::testmods::umath;
use crate::ufunc;

/// `$name => ($ufunc, $doc)`: a ufunc of the module.
macro_rules! ufunc {
    ($name:literal, $ufunc:path) => {
        object($name, |py| new(py, &$ufunc, None))
    };
    ($name:literal, $ufunc:path, $doc:literal) => {
        object($name, |py| new(py, &$ufunc, Some($doc)))
    };
}

fn new<'py>(
    py: Python<'py>,
    core: &'static LazyLock<UFunc>,
    doc: Option<&'static str>,
) -> PyResult<Object<'py>> {
    ufunc::new(py, &**core, doc)
}

/// `numpy._core._umath_tests`
pub static UMATH_TESTS: Module =
    Module::new(c"numpy._core._umath_tests", &[UMATH_TESTS_ENTRIES]).before(super::cpu::init);

#[rustfmt::skip]
static UMATH_TESTS_ENTRIES: &[Entry] = &[
    function(umath::TEST_SIGNATURE),
    function(umath::TEST_DISPATCH),
    function(umath::REPLACE_LOOP),
    function(umath::RESTORE_LOOP),
    text(c"__version__", "0.1"),
    ufunc!(c"always_error", umath::ALWAYS_ERROR, "simply, broken, ufunc that sets an error (but releases the GIL)."),
    ufunc!(c"always_error_unary", umath::ALWAYS_ERROR_UNARY, "simply, broken, ufunc that sets an error (but releases the GIL)."),
    ufunc!(c"always_error_gufunc", umath::ALWAYS_ERROR_GUFUNC, "simply, broken, gufunc that sets an error (but releases the GIL)."),
    ufunc!(c"inner1d", umath::INNER1D, "inner on the last dimension and broadcast on the rest \n     \"(i),(i)->()\" \n"),
    ufunc!(c"innerwt", umath::INNERWT, "inner1d with a weight argument \n     \"(i),(i),(i)->()\" \n"),
    ufunc!(c"matrix_multiply", umath::MATRIX_MULTIPLY, "matrix multiplication on last two dimensions \n     \"(m,n),(n,p)->(m,p)\" \n"),
    ufunc!(c"matmul", umath::MATMUL, "matmul on last two dimensions, with some being optional\n     \"(m?,n),(n,p?)->(m?,p?)\" \n"),
    ufunc!(c"euclidean_pdist", umath::EUCLIDEAN_PDIST, "pairwise euclidean distance on last two dimensions \n     \"(n,d)->(p)\" \n"),
    ufunc!(c"cumsum", umath::CUMSUM, "Cumulative sum of the input (n)->(n)\n"),
    ufunc!(c"inner1d_no_doc", umath::INNER1D_NO_DOC),
    ufunc!(c"cross1d", umath::CROSS1D, "cross product on the last dimension and broadcast on the rest \n     \"(3),(3)->(3)\" \n"),
    ufunc!(c"_pickleable_module_global_ufunc", umath::PICKLEABLE, "A dotted name for pickle testing, does nothing."),
    ufunc!(c"indexed_negative", umath::INDEXED_NEGATIVE),
    ufunc!(c"conv1d_full", umath::CONV1D_FULL, "convolution of x and y ('full' mode)"),
];

/// `numpy._core._rational_tests`
pub static RATIONAL_TESTS: Module =
    Module::new(c"numpy._core._rational_tests", &[RATIONAL_TESTS_ENTRIES]).before(rational::setup);

#[rustfmt::skip]
static RATIONAL_TESTS_ENTRIES: &[Entry] = &[
    class(c"rational", &RATIONAL),
    class(c"rational2", &RATIONAL2),
    class(c"Rational2DType", &RATIONAL2_DTYPE),
    ufunc!(c"matrix_multiply", rational::MATRIX_MULTIPLY, "return result of multiplying two matrices of rationals"),
    ufunc!(c"test_add", rational::TEST_ADD, "add two matrices of int64 and return rational matrix"),
    ufunc!(c"test_add_rationals", rational::TEST_ADD_RATIONALS, "add two matrices of rationals and return rational matrix"),
    ufunc!(c"numerator", rational::NUMERATOR, "rational number numerator"),
    ufunc!(c"denominator", rational::DENOMINATOR, "rational number denominator"),
    ufunc!(c"gcd", rational::GCD, "greatest common denominator of two integers"),
    ufunc!(c"lcm", rational::LCM, "least common multiple of two integers"),
];

/// `numpy._core._struct_ufunc_tests`
pub static STRUCT_UFUNC_TESTS: Module =
    Module::new(c"numpy._core._struct_ufunc_tests", &[STRUCT_UFUNC_TESTS_ENTRIES]);

#[rustfmt::skip]
static STRUCT_UFUNC_TESTS_ENTRIES: &[Entry] = &[
    function(umath::REGISTER_FAIL),
    ufunc!(c"add_triplet", umath::ADD_TRIPLET),
];

/// `numpy._core._operand_flag_tests`
pub static OPERAND_FLAG_TESTS: Module =
    Module::new(c"numpy._core._operand_flag_tests", &[OPERAND_FLAG_TESTS_ENTRIES]);

#[rustfmt::skip]
static OPERAND_FLAG_TESTS_ENTRIES: &[Entry] = &[
    ufunc!(c"inplace_add", umath::INPLACE_ADD, "inplace_add_docstring"),
];
