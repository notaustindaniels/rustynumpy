//! Conversions where one side is `datetime64` or `timedelta64` and the other one is
//! that, a number or a string (`datetime.c`).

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
