//! NumPy's datetime64/timedelta64 calendar arithmetic in Rust.

pub mod arange;
pub mod busday;
pub mod calendar;
pub mod cast;
mod divide;
pub mod env;
pub mod error;
pub mod fpflags;
pub mod iso8601;
pub mod loops;
pub mod meta;
pub mod ops;
pub mod pyfields;
pub mod resolve;
pub mod unit;

/// `NPY_DATETIME_NAT`: the value of `datetime64` and `timedelta64` that means "not a
/// time".
pub const NAT: i64 = i64::MIN;
