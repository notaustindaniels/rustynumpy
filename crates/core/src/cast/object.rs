//! Conversions from and to objects, one element at a time through the runtime.

use super::{CastInfo, CastLoop, CastOpts};
use crate::dtype::{DType, DTypeClass};
use crate::error::Result;

/// See [`super::cast_info`].
pub(super) fn cast_info(
    from: &DType,
    to: DTypeClass,
    given: Option<&DType>,
) -> Result<Option<CastInfo>> {
    let _ = (from, to, given);
    Ok(None)
}

/// See [`super::get_cast`].
pub(super) fn cast_loop(from: &DType, to: &DType, opts: CastOpts) -> Result<CastLoop> {
    let _ = opts;
    crate::bail!(NotImplemented, "cast from {from:?} to {to:?} is not implemented yet")
}

/// Dtype of class `to` that can hold all objects in `a`
/// (`find_string_array_datetime64_type`, `PyArray_DiscoverDTypeAndShape`, ...).
pub(super) fn discover_dtype(a: &crate::array::NdArray, to: DTypeClass) -> Result<DType> {
    crate::bail!(NotImplemented, "{to} for {a:?} is not implemented yet")
}
