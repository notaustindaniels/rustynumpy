//! What happens when a calculation divides by zero, overflows, or has no valid result.

use crate::warnings::{WarningKind, warn};
use rustynumpy_core as engine;
use rustynumpy_core::math::fpstatus::FpFlags;
use std::cell::Cell;

/// What to do about a floating point error.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum ErrMode {
    /// Nothing: the result is infinite or not a number.
    Ignore,
    /// A `RuntimeWarning`. Nobody sees it before the program asks for them, see
    /// [`warnings`](crate::warnings).
    Warn,
    /// The function fails with a `FloatingPointError`.
    Raise,
}

/// What to do about each of the four kinds of floating point errors.
///
/// The default is that of NumPy: warnings, but not about numbers that are too close to zero.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[must_use = "this has no effect until it is given to `errstate`"]
pub struct ErrState {
    pub(crate) divide: ErrMode,
    pub(crate) over: ErrMode,
    pub(crate) under: ErrMode,
    pub(crate) invalid: ErrMode,
}

const DEFAULT: ErrState = ErrState::all(ErrMode::Warn).under(ErrMode::Ignore);

impl Default for ErrState {
    fn default() -> ErrState {
        DEFAULT
    }
}

impl ErrState {
    /// `np.errstate(all=mode)`
    pub const fn all(mode: ErrMode) -> ErrState {
        ErrState {
            divide: mode,
            over: mode,
            under: mode,
            invalid: mode,
        }
    }

    /// Division by zero with an infinite result.
    pub const fn divide(self, mode: ErrMode) -> ErrState {
        ErrState {
            divide: mode,
            ..self
        }
    }

    /// Results that are too large.
    pub const fn over(self, mode: ErrMode) -> ErrState {
        ErrState { over: mode, ..self }
    }

    /// Results that are so close to zero that they lost precision.
    pub const fn under(self, mode: ErrMode) -> ErrState {
        ErrState {
            under: mode,
            ..self
        }
    }

    /// Results that are not a number, like that of `0 / 0`.
    pub const fn invalid(self, mode: ErrMode) -> ErrState {
        ErrState {
            invalid: mode,
            ..self
        }
    }
}

thread_local! {
    static STATE: Cell<ErrState> = const { Cell::new(DEFAULT) };
}

/// `with np.errstate(...):` runs a function with other settings for floating point errors.
///
/// They apply to this thread, and until the function returns or panics. Begin with [`geterr`] to
/// change only some of them, like in Python.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([1.0, 0.0]);
/// assert_eq!((1.0 / &a).to_vec::<f64>()?, [1.0, f64::INFINITY]);
///
/// let strict = np::geterr().divide(np::ErrMode::Raise);
/// let error = np::errstate(strict, || np::divide(1.0, &a)).unwrap_err();
/// assert_eq!(error.to_string(), "divide by zero encountered in divide");
/// # Ok::<(), np::Error>(())
/// ```
pub fn errstate<R>(state: ErrState, f: impl FnOnce() -> R) -> R {
    struct Restore(ErrState);
    impl Drop for Restore {
        fn drop(&mut self) {
            STATE.set(self.0);
        }
    }

    let _restore = Restore(STATE.replace(state));
    reported(f)
}

/// Runs a function whose floating point errors this thread hears of. Otherwise nobody looks at
/// the settings, unless [`report_always`] was called.
pub(crate) fn reported<R>(f: impl FnOnce() -> R) -> R {
    engine::errstate::with_hook(report, f)
}

/// The same for all functions on all threads.
pub(crate) fn report_always() {
    engine::errstate::set_hook(report);
}

/// `np.geterr()`: the settings of this thread.
pub fn geterr() -> ErrState {
    STATE.get()
}

fn report(operation: &str, flags: FpFlags) -> engine::Result<()> {
    let state = STATE.get();
    for (flag, mode, problem) in [
        (FpFlags::DIVIDE_BY_ZERO, state.divide, "divide by zero"),
        (FpFlags::OVERFLOW, state.over, "overflow"),
        (FpFlags::UNDERFLOW, state.under, "underflow"),
        (FpFlags::INVALID, state.invalid, "invalid value"),
    ] {
        if !flags.contains(flag) {
            continue;
        }
        match mode {
            ErrMode::Ignore => {}
            ErrMode::Warn => warn(
                WarningKind::Runtime,
                format!("{problem} encountered in {operation}"),
            ),
            ErrMode::Raise => {
                return Err(engine::Error::floating_point(format!(
                    "{problem} encountered in {operation}"
                )));
            }
        }
    }
    Ok(())
}
