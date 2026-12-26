//! `numpy._core._multiarray_tests`: functions that NumPy's tests use to reach its C functions
//! (`_core/src/multiarray/_multiarray_tests.c.src`).

use pyo3::prelude::*;

use super::table::{Entry, Module, function};
use crate::parse_args;
use crate::runtime::args::{any, int};
use crate::runtime::{Args, Method, Object};
use crate::testmods::{arrays, casts, converters, extint, identity_hash, iterators, math, overlap};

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

#[rustfmt::skip]
static ENTRIES: &[Entry] = &[
    function(Method::fastcall_keywords(c"argparse_example_function", argparse_example)),
    function(Method::fastcall_keywords(c"threaded_argparse_example_function", threaded_argparse_example)),
    function(converters::IS_PYTHON_SCALAR),
    function(iterators::NEIGHBORS),
    function(iterators::NEIGHBORS_OF_NEIGHBORS),
    function(arrays::FROM_TEXT),
    function(casts::CUSTOM_FIELD_DTYPE),
    function(arrays::CORRUPT_BUFFER_INFO),
    function(arrays::INCREF_ELIDE),
    function(arrays::INCREF_ELIDE_LIST),
    function(arrays::CHAR_DEPRECATION),
    function(arrays::CREATE_WRITEBACK),
    function(arrays::ABUSE_WRITEBACK),
    function(arrays::RESOLVE),
    function(arrays::DISCARD),
    function(arrays::ENSURE_NO_COPY),
    function(arrays::BUFFER_INFO),
    function(arrays::C_WRAPPING_ARRAY),
    function(casts::ALL_CASTS),
    function(identity_hash::CREATE),
    function(identity_hash::SET_ITEM_DEFAULT),
    function(identity_hash::GET_ITEM),
    function(arrays::INDEXING),
    function(arrays::AS_C_ARRAY),
    function(iterators::TOO_LARGE),
    function(overlap::SOLVE_DIOPHANTINE),
    function(overlap::INTERNAL_OVERLAP),
    function(extint::SAFE_BINOP),
    function(extint::TO_128),
    function(extint::TO_64),
    function(extint::MUL_64_64),
    function(extint::ADD_128),
    function(extint::SUB_128),
    function(extint::NEG_128),
    function(extint::SHL_128),
    function(extint::SHR_128),
    function(extint::GT_128),
    function(extint::DIVMOD_128_64),
    function(extint::FLOORDIV_128_64),
    function(extint::CEILDIV_128_64),
    function(math::FPU_MODE),
    function(math::CABSF),
    function(math::CABS),
    function(math::CABSL),
    function(math::CARGF),
    function(math::CARG),
    function(math::CARGL),
    function(math::LOG10F),
    function(math::LOG10),
    function(math::LOG10L),
    function(math::COSHF),
    function(math::COSH),
    function(math::COSHL),
    function(math::SINHF),
    function(math::SINH),
    function(math::SINHL),
    function(math::TANF),
    function(math::TAN),
    function(math::TANL),
    function(math::TANHF),
    function(math::TANH),
    function(math::TANHL),
    function(math::OS_PRINTF_G),
    function(math::STRUCT_ALIGNMENTS),
    function(converters::BYTEORDER),
    function(converters::SORT_KIND),
    function(converters::SELECT_KIND),
    function(converters::SEARCH_SIDE),
    function(converters::ORDER),
    function(converters::CLIP_MODE),
    function(converters::CASTING),
    function(converters::SCALAR_INTP),
    function(converters::SCALAR_INTP_FROM_SEQUENCE),
    function(converters::INTP),
    function(converters::IMPORT_ENTRY_POINT),
];
