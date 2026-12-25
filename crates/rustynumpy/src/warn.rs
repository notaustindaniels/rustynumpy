//! Warnings raised while an operation still succeeds.
//!
//! The engine cannot know what should happen to a warning, so the host installs
//! a hook. The Python extension forwards to `PyErr_WarnEx`, which may turn the
//! warning into an exception; without a hook warnings are dropped.

use crate::error::Result;
use std::sync::OnceLock;

/// The warning category NumPy uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum WarningKind {
    Runtime,
    Deprecation,
    Future,
    User,
    /// `numpy.exceptions.VisibleDeprecationWarning`
    VisibleDeprecation,
    /// `numpy.exceptions.ComplexWarning`
    Complex,
}

pub type WarnHook = fn(WarningKind, &str) -> Result<()>;

static HOOK: OnceLock<WarnHook> = OnceLock::new();

/// Installs the process-wide hook. Returns false if one was already installed.
pub fn set_hook(hook: WarnHook) -> bool {
    HOOK.set(hook).is_ok()
}

/// Emits a warning. An `Err` means the host turned it into an exception.
pub fn warn(kind: WarningKind, message: &str) -> Result<()> {
    match HOOK.get() {
        Some(hook) => hook(kind, message),
        None => Ok(()),
    }
}
