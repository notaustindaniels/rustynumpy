//! Warnings raised while an operation still succeeds.
//!
//! The engine cannot know what should happen to a warning, so the host installs
//! a hook. The Python extension forwards to `PyErr_WarnEx`, which may turn the
//! warning into an exception; without a hook warnings are dropped.

use crate::error::Result;
use std::cell::Cell;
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

thread_local! {
    /// What [`with_hook`] installed for this thread.
    static LOCAL: Cell<Option<WarnHook>> = const { Cell::new(None) };
}

/// Installs the process-wide hook. Returns false if one was already installed.
pub fn set_hook(hook: WarnHook) -> bool {
    HOOK.set(hook).is_ok()
}

/// Runs `f`, during which the warnings on this thread go to `hook` instead of the process-wide
/// one, which may belong to somebody else.
pub fn with_hook<R>(hook: WarnHook, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<WarnHook>);
    impl Drop for Restore {
        fn drop(&mut self) {
            LOCAL.set(self.0);
        }
    }
    let _restore = Restore(LOCAL.replace(Some(hook)));
    f()
}

/// Emits a warning. An `Err` means the host turned it into an exception.
pub fn warn(kind: WarningKind, message: &str) -> Result<()> {
    match LOCAL.get().or_else(|| HOOK.get().copied()) {
        Some(hook) => hook(kind, message),
        None => Ok(()),
    }
}
