//! `_multiarray_tests` (`_multiarray_tests.c.src`): functions through which NumPy's
//! tests reach what Python code cannot.
//!
//! Most of them just call a function of the engine or of this extension. Those of
//! the C code that work with memory they do not check raise an exception here.

mod arguments;
mod arrays;
mod converters;
mod extint;
mod hash;
mod iterators;
mod math;
mod overlap;

use crate::prelude::*;
use crate::support::docs::{Docs, document_functions};

pub fn multiarray_tests(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!("._core._multiarray_tests"))?;
    functions!(&m => {
        "argparse_example_function" => converters::argparse_example,
        "threaded_argparse_example_function" => converters::threaded_argparse_example,
        "IsPythonScalar" => converters::is_python_scalar,
        "test_neighborhood_iterator" => iterators::neighborhoods,
        "test_neighborhood_iterator_oob" => iterators::nested_neighborhoods,
        "fromstring_null_term_c_api" => arrays::fromstring_null_term,
        "create_custom_field_dtype" => arrays::custom_field_dtype,
        "corrupt_or_fix_bufferinfo" => arrays::corrupt_or_fix_buffer_info,
        "incref_elide" => arrays::incref_elide,
        "incref_elide_l" => arrays::incref_elide_l,
        "npy_char_deprecation" => arrays::char_deprecation,
        "npy_create_writebackifcopy" => arrays::create_writebackifcopy,
        "npy_abuse_writebackifcopy" => arrays::abuse_writebackifcopy,
        "npy_resolve" => arrays::resolve,
        "npy_discard" => arrays::discard,
        "npy_ensurenocopy" => arrays::ensure_no_copy,
        "get_buffer_info" => arrays::buffer_info,
        "get_c_wrapping_array" => arrays::c_wrapping_array,
        "get_all_cast_information" => arrays::all_casts,
        "create_identity_hash" => hash::create,
        "identity_hash_set_item_default" => hash::set_item_default,
        "identity_hash_get_item" => hash::get_item,
        "array_indexing" => arrays::sequence_item,
        "test_as_c_array" => arrays::c_array_item,
        "test_nditer_too_large" => iterators::nditer_too_large,
        "solve_diophantine" => overlap::solve_diophantine,
        "internal_overlap" => overlap::internal_overlap,
        "extint_safe_binop" => extint::safe_binop,
        "extint_to_128" => extint::to_128,
        "extint_to_64" => extint::to_64,
        "extint_mul_64_64" => extint::mul_64_64,
        "extint_add_128" => extint::add_128,
        "extint_sub_128" => extint::sub_128,
        "extint_neg_128" => extint::neg_128,
        "extint_shl_128" => extint::shl_128,
        "extint_shr_128" => extint::shr_128,
        "extint_gt_128" => extint::gt_128,
        "extint_divmod_128_64" => extint::divmod_128_64,
        "extint_floordiv_128_64" => extint::floordiv_128_64,
        "extint_ceildiv_128_64" => extint::ceildiv_128_64,
        "get_fpu_mode" => math::fpu_mode,
        "npy_cabsf" => math::cabsf,
        "npy_cabs" => math::cabs,
        "npy_cabsl" => math::cabsl,
        "npy_cargf" => math::cargf,
        "npy_carg" => math::carg,
        "npy_cargl" => math::cargl,
        "npy_log10f" => math::log10f,
        "npy_log10" => math::log10,
        "npy_log10l" => math::log10l,
        "npy_coshf" => math::coshf,
        "npy_cosh" => math::cosh,
        "npy_coshl" => math::coshl,
        "npy_sinhf" => math::sinhf,
        "npy_sinh" => math::sinh,
        "npy_sinhl" => math::sinhl,
        "npy_tanf" => math::tanf,
        "npy_tan" => math::tan,
        "npy_tanl" => math::tanl,
        "npy_tanhf" => math::tanhf,
        "npy_tanh" => math::tanh,
        "npy_tanhl" => math::tanhl,
        "format_float_OSprintf_g" => math::printf_g,
        "get_struct_alignments" => math::struct_alignments,
        "run_byteorder_converter" => converters::byteorder,
        "run_sortkind_converter" => converters::sortkind,
        "run_selectkind_converter" => converters::selectkind,
        "run_searchside_converter" => converters::searchside,
        "run_order_converter" => converters::order,
        "run_clipmode_converter" => converters::clipmode,
        "run_casting_converter" => converters::casting,
        "run_scalar_intp_converter" => converters::scalar_intp,
        "run_scalar_intp_from_sequence" => converters::scalar_intp_from_sequence,
        "run_intp_converter" => converters::intp,
        "npy_import_entry_point" => converters::import_entry_point,
    })?;
    document_functions(&m, DOCS)?;
    Ok(m)
}

static DOCS: &Docs = &[
    (
        "get_all_cast_information",
        c"Return a list with info on all available casts. Some of the info may differ for an \
          actual cast if it uses value-based casting (flexible types).",
    ),
    (
        "create_identity_hash",
        c"Create a new PyArrayIdentityHash wrapped in a PyCapsule.",
    ),
    (
        "identity_hash_set_item_default",
        c"Set a default item in a PyArrayIdentityHash capsule.",
    ),
    (
        "identity_hash_get_item",
        c"Get an item from a PyArrayIdentityHash capsule.",
    ),
    (
        "get_fpu_mode",
        c"get_fpu_mode()\n\nGet the current FPU control word, in a platform-dependent format.\n\
          Returns None if not implemented on current platform.",
    ),
];
