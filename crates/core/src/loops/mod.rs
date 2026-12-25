//! Kernels of the ufuncs.
//!
//! Every module here, and every module of a dtype with loops of its own, exports
//! `register(ufunc, builder)`. It is called once for each ufunc, when that ufunc
//! is first used, and adds the kernels the module has for it.

pub(crate) mod arith;
pub(crate) mod arith_ext;
pub(crate) mod basic;
pub(crate) mod compare;
pub mod kernel;
pub(crate) mod math;
pub(crate) mod object;

use crate::ufunc::UFuncBuilder;

/// Let every module add its loops. Later modules win if two register the same
/// row.
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    basic::register(ufunc, b);
    arith::register(ufunc, b);
    arith_ext::register(ufunc, b);
    math::register(ufunc, b);
    compare::register(ufunc, b);
    object::register(ufunc, b);
    crate::datetime::ufuncs::register(ufunc, b);
    crate::strings::fixed::register(ufunc, b);
    crate::strings::vstring::ufuncs::register(ufunc, b);
    crate::linear::ufuncs::register(ufunc, b);
}
