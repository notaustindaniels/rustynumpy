//! NumPy's `datetime64` and `timedelta64` in Rust.
//!
//! This crate is a port of the datetime code of NumPy 2.5.3: `datetime.c`,
//! `datetime_strings.c`, `datetime_busday.c` and `datetime_busdaycal.c` in
//! `_core/src/multiarray`, together with the parts of NumPy's casts, scalars and ufuncs
//! that deal with datetimes. It works on integers, strings and plain memory, and knows
//! nothing about arrays, dtypes or Python. It has no dependencies.
//!
//! * [`unit`](mod@unit) and [`meta`] describe a type: its unit, how to parse and print it,
//!   and the rules for casts and promotion.
//! * [`calendar`] turns single values into dates and into other units. [`cast`] does the
//!   same for whole arrays, and converts from and to strings and numbers.
//! * [`iso8601`] parses and prints dates.
//! * [`pyfields`] converts from and to Python objects, which it knows by their fields.
//! * [`arange`] and [`busday`] have the functions for ranges and business days.
//! * [`resolve`] finds the right loop for a ufunc, [`loops`] has the loops, and [`ops`]
//!   does the same for single values.
//!
//! ```
//! use rnp_datetime::env::FixedEnvironment;
//! use rnp_datetime::error::{CheckedOp, DatetimeError};
//! use rnp_datetime::iso8601::datetime64_to_string;
//! use rnp_datetime::meta::convert_string_to_datetime_metadata;
//! use rnp_datetime::pyfields::{TimeObject, convert_pyobject_to_datetime};
//! use rnp_datetime::unit::Casting;
//!
//! // str(np.datetime64('2000-02-28T12:34', '15m') + np.timedelta64(96, '15m'))
//! let unit = convert_string_to_datetime_metadata(b"15m")?;
//! let text = TimeObject::Text(b"2000-02-28T12:34");
//! let mut env = FixedEnvironment::default();
//! let (_, ticks) =
//!     convert_pyobject_to_datetime(Some(unit), &text, Casting::SameKind, &mut env)?;
//! let next_day = CheckedOp::DatetimeAddTimedelta.apply(ticks, 96)?;
//! assert_eq!(datetime64_to_string(&unit, next_day)?, "2000-02-29T12:30");
//! # Ok::<(), DatetimeError>(())
//! ```
//!
//! # Conventions
//!
//! A value is an `i64`: a number of ticks as long as the [metadata] says, since the start
//! of 1970 for a datetime, or [`NAT`].
//!
//! Whatever NumPy does on the side is up to the caller:
//!
//! * An [error](error::DatetimeError) knows NumPy's message and the Python exception.
//! * Warnings, the clock and the local time zone go through an
//!   [`Environment`](env::Environment).
//! * Floating point exceptions are [returned](fpflags) and not raised.
//!
//! Where C has undefined behaviour, this crate does what the compiled NumPy does: integers
//! wrap around. It does not reproduce crashes and reads of uninitialised memory.
//!
//! [metadata]: meta::DatetimeMetaData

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
