//! The `legacy` option of `np.set_printoptions`.
//!
//! It selects how older versions of NumPy wrote numbers. That is not only a matter
//! of printing: `str()` of a scalar respects it, and casts of numbers to strings use
//! that. The setting belongs to the host, which installs a function to look it up.

pub use rnp_format::scalar::LegacyMode;

use std::sync::OnceLock;

/// Returns the setting that applies to the calling thread.
pub type LegacyHook = fn() -> LegacyMode;

static HOOK: OnceLock<LegacyHook> = OnceLock::new();

/// Installs the process-wide hook. Returns false if one was already installed.
pub fn set_hook(hook: LegacyHook) -> bool {
    HOOK.set(hook).is_ok()
}

/// The present setting; [`LegacyMode::Off`] without a host.
#[inline]
pub fn mode() -> LegacyMode {
    HOOK.get().map_or(LegacyMode::Off, |hook| hook())
}
