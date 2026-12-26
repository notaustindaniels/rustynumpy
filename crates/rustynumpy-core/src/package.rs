//! The name of the Python package, which messages about dtypes and their classes show.

use std::sync::OnceLock;

static NAME: OnceLock<&str> = OnceLock::new();

/// Sets the name, which is `numpy` otherwise. Only the first call has an effect.
pub fn set_name(name: &'static str) {
    // Nothing goes wrong if a second extension in the same process calls itself differently.
    let _ = NAME.set(name);
}

pub fn name() -> &'static str {
    NAME.get().copied().unwrap_or("numpy")
}
