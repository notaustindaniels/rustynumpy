//! `numpy._core._multiarray_tests`: functions that NumPy's tests use to reach its C functions
//! (`_core/src/multiarray/_multiarray_tests.c.src`).

use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::table::{Entry, Module, function, missing_function};
use crate::parse_args;
use crate::runtime::args::{any, int};
use crate::runtime::{Args, Method, Object, imports};

/// The module.
pub static MODULE: Module =
    Module::new(c"numpy._core._multiarray_tests", &[ENTRIES]).once_per_process();

fn argparse_example<'py>(_: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    let py = args.py();
    parse_args!(args, "func",
        _arg1: "" => int,
        _arg2: "arg2" => any,
        _arg3: "|arg3" ? any,
        _arg4: "$arg3" ? any,
    );
    Ok(py.None().into_bound(py))
}

fn threaded_argparse_example<'py>(_: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    let py = args.py();
    parse_args!(args, "thread_func", _arg1: "$arg1" ? int, _arg2: "$arg2" ? any);
    Ok(py.None().into_bound(py))
}

fn import_entry_point<'py>(_: &Object<'py>, name: &Object<'py>) -> PyResult<Object<'py>> {
    let py = name.py();
    // SAFETY: the function checks the type and returns bytes.
    let name = unsafe {
        Bound::from_owned_ptr_or_err(py, pyo3::ffi::PyUnicode_AsASCIIString(name.as_ptr()))?
            .cast_into::<PyBytes>()?
    };
    imports::entry_point(py, &String::from_utf8_lossy(name.as_bytes()))
}

#[rustfmt::skip]
static ENTRIES: &[Entry] = &[
    function(Method::fastcall_keywords(c"argparse_example_function", argparse_example)),
    function(Method::fastcall_keywords(c"threaded_argparse_example_function", threaded_argparse_example)),
    missing_function(c"IsPythonScalar"),
    missing_function(c"test_neighborhood_iterator"),
    missing_function(c"test_neighborhood_iterator_oob"),
    missing_function(c"fromstring_null_term_c_api"),
    missing_function(c"create_custom_field_dtype"),
    missing_function(c"corrupt_or_fix_bufferinfo"),
    missing_function(c"incref_elide"),
    missing_function(c"incref_elide_l"),
    missing_function(c"npy_char_deprecation"),
    missing_function(c"npy_create_writebackifcopy"),
    missing_function(c"npy_abuse_writebackifcopy"),
    missing_function(c"npy_resolve"),
    missing_function(c"npy_discard"),
    missing_function(c"npy_ensurenocopy"),
    missing_function(c"get_buffer_info"),
    missing_function(c"get_c_wrapping_array"),
    missing_function(c"get_all_cast_information"),
    missing_function(c"create_identity_hash"),
    missing_function(c"identity_hash_set_item_default"),
    missing_function(c"identity_hash_get_item"),
    missing_function(c"array_indexing"),
    missing_function(c"test_as_c_array"),
    missing_function(c"test_nditer_too_large"),
    missing_function(c"solve_diophantine"),
    missing_function(c"internal_overlap"),
    missing_function(c"extint_safe_binop"),
    missing_function(c"extint_to_128"),
    missing_function(c"extint_to_64"),
    missing_function(c"extint_mul_64_64"),
    missing_function(c"extint_add_128"),
    missing_function(c"extint_sub_128"),
    missing_function(c"extint_neg_128"),
    missing_function(c"extint_shl_128"),
    missing_function(c"extint_shr_128"),
    missing_function(c"extint_gt_128"),
    missing_function(c"extint_divmod_128_64"),
    missing_function(c"extint_floordiv_128_64"),
    missing_function(c"extint_ceildiv_128_64"),
    missing_function(c"get_fpu_mode"),
    missing_function(c"npy_cabsf"),
    missing_function(c"npy_cabs"),
    missing_function(c"npy_cabsl"),
    missing_function(c"npy_cargf"),
    missing_function(c"npy_carg"),
    missing_function(c"npy_cargl"),
    missing_function(c"npy_log10f"),
    missing_function(c"npy_log10"),
    missing_function(c"npy_log10l"),
    missing_function(c"npy_coshf"),
    missing_function(c"npy_cosh"),
    missing_function(c"npy_coshl"),
    missing_function(c"npy_sinhf"),
    missing_function(c"npy_sinh"),
    missing_function(c"npy_sinhl"),
    missing_function(c"npy_tanf"),
    missing_function(c"npy_tan"),
    missing_function(c"npy_tanl"),
    missing_function(c"npy_tanhf"),
    missing_function(c"npy_tanh"),
    missing_function(c"npy_tanhl"),
    missing_function(c"format_float_OSprintf_g"),
    missing_function(c"get_struct_alignments"),
    missing_function(c"run_byteorder_converter"),
    missing_function(c"run_sortkind_converter"),
    missing_function(c"run_selectkind_converter"),
    missing_function(c"run_searchside_converter"),
    missing_function(c"run_order_converter"),
    missing_function(c"run_clipmode_converter"),
    missing_function(c"run_casting_converter"),
    missing_function(c"run_scalar_intp_converter"),
    missing_function(c"run_scalar_intp_from_sequence"),
    missing_function(c"run_intp_converter"),
    function(Method::one_arg(c"npy_import_entry_point", import_entry_point)),
];
