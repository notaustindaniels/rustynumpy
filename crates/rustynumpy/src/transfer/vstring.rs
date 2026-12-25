//! Casts from and to `StringDType` (`stringdtype/casts.cpp`).

use super::{Request, Transfer};
use crate::error::Result;

/// Called by [`super::find`] when either side is a `StringDType` and neither is
/// `object`. `None` if there is no such cast.
pub(super) fn find(_request: &Request<'_>) -> Result<Option<Box<dyn Transfer>>> {
    Ok(None)
}
