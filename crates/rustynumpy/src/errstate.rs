//! What happens when a calculation divides by zero, overflows, or has no valid result.

use crate::warnings::{WarningKind, warn};
use rustynumpy_core as engine;
use rustynumpy_core::math::fpstatus::FpFlags;
use std::cell::Cell;
use std::sync::Once;

/// What to do about a floating point error.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum ErrMode {
    /// Nothing: the result is infinite or not a number.
    #[default]
    Ignore,
    /// A `RuntimeWarning`, see [`warnings`](crate::warnings).
    Warn,
    /// The function fails with a `FloatingPointError`.
    Raise,
}

/// What to do about each of the four kinds of floating point errors.
///
/// NumPy warns about three of them by default. Here all are ignored, until [`errstate`] says
/// something else.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[must_use = "this has no effect until it is given to `errstate`"]
pub struct ErrState {
    pub(crate) divide: ErrMode,
    pub(crate) over: ErrMode,
    pub(crate) under: ErrMode,
    pub(crate) invalid: ErrMode,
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
    static STATE: Cell<ErrState> = const { Cell::new(ErrState::all(ErrMode::Ignore)) };
}

/// `with np.errstate(...):` runs a function with other settings for floating point errors.
///
/// They apply to this thread, and until the function returns or panics.
///
/// ```
/// # use rustynumpy as np;
/// use np::{ErrMode, ErrState};
///
/// let a = np::array([1.0, 0.0]);
/// assert_eq!((1.0 / &a).to_vec::<f64>()?, [1.0, f64::INFINITY]);
///
/// let strict = ErrState::default().divide(ErrMode::Raise);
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

    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        engine::errstate::set_hook(report);
    });
    let _restore = Restore(STATE.replace(state));
    f()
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
