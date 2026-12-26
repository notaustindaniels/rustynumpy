//! Reporting floating point errors.
//!
//! Numeric loops let the hardware raise status flags. Whoever runs a loop clears
//! the flags first and hands what is set afterwards to [`report`], which passes
//! it to the host: the Python extension consults `np.errstate` and warns, raises
//! or stays silent. Without a host, errors are ignored and results carry the
//! usual infinities and NaNs.

use crate::error::Result;
use rnp_math::fpstatus::{self, FpFlags};
use std::sync::OnceLock;

/// Receives the name of the operation and the flags it raised.
pub type FpErrorHook = fn(&str, FpFlags) -> Result<()>;

static HOOK: OnceLock<FpErrorHook> = OnceLock::new();

/// Installs the process-wide handler. Returns false if one was already installed.
pub fn set_hook(hook: FpErrorHook) -> bool {
    HOOK.set(hook).is_ok()
}

/// Passes on errors raised while computing `operation`
/// (`PyUFunc_GiveFloatingpointErrors`).
#[inline]
pub fn report(operation: &str, flags: FpFlags) -> Result<()> {
    if flags.is_empty() {
        return Ok(());
    }
    match HOOK.get() {
        Some(hook) => hook(operation, flags),
        None => Ok(()),
    }
}

/// Runs `f` and reports the floating point errors it raised, if `check` is set.
///
/// As in NumPy, the status flags stay set. An operation that converts data on the
/// way reports the errors of the conversion again as its own.
#[inline]
pub fn checked<T>(operation: &str, check: bool, f: impl FnOnce() -> Result<T>) -> Result<T> {
    if !check {
        return f();
    }
    // This also resets the flag for inexact results, which nobody looks at, and the
    // next operation that sets it again takes as long as a hundred others. So it
    // should not happen every time.
    if !fpstatus::get().is_empty() {
        fpstatus::clear();
    }
    let value = f()?;
    report(operation, fpstatus::get())?;
    Ok(value)
}
