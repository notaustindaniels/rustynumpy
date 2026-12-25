//! The built-in ufuncs by name.

use super::Ufunc;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

static REGISTRY: LazyLock<HashMap<&'static str, Arc<Ufunc>>> = LazyLock::new(HashMap::new);

/// Finds a built-in ufunc, by any of its names.
pub fn get(name: &str) -> Option<&'static Arc<Ufunc>> {
    REGISTRY.get(name)
}

/// All names and what they refer to, in no particular order.
pub fn all() -> impl Iterator<Item = (&'static str, &'static Arc<Ufunc>)> {
    REGISTRY.iter().map(|(name, ufunc)| (*name, ufunc))
}
