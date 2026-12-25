//! `reduce`, `accumulate`, `reduceat` and `at` (`reduction.c`,
//! `ufunc_object.c`).

use super::{ArrayMethod, Ufunc};
use crate::dtype::DType;
use crate::error::Result;

/// The start value of a reduction for ordinary methods: the ufunc's identity
/// converted to the output dtype (`get_reduction_initial_from_identity`).
///
/// # Safety
/// `out` must be a writable element of the output dtype.
pub unsafe fn default_initial(
    _method: &ArrayMethod,
    _ufunc: &Ufunc,
    _dtypes: &[DType],
    _empty: bool,
    _out: *mut u8,
) -> Result<bool> {
    todo!("reductions")
}
