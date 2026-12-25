//! Inner loops of the ufuncs (`loops.c.src`, the `DATETIME_*` and `TIMEDELTA_*`
//! parts).

use crate::ufunc::LoopFn;

/// The loop for a type string that contains `M` or `m`, such as `"Mm->M"`.
/// [`crate::loops::get`] forwards here.
pub fn get(_ufunc: &str, _types: &str) -> Option<LoopFn> {
    None
}
