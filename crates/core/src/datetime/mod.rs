//! `datetime64` and `timedelta64`.
//!
//! `calendar`, `iso` and `busday` work on plain integers. `convert` makes times of other
//! objects, `ufuncs` holds the arithmetic loops, `funcs` the functions on arrays.

pub mod busday;
pub mod calendar;
pub mod convert;
pub mod funcs;
pub mod iso;
pub(crate) mod ufuncs;
