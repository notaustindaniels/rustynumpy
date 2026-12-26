//! `StringDType`: loops of ufuncs, conversions and storing values, against
//! `tools/golden/gen_vstring*.py`.

#[path = "vstring/casts.rs"]
mod casts;
#[path = "vstring/memory.rs"]
mod memory;
#[path = "vstring/methods.rs"]
mod methods;
#[path = "creation/nested.rs"]
mod nested;
#[path = "vstring/ufuncs.rs"]
mod ufuncs;

use rustynumpy_core::ufunc::{UFunc, table};

/// The ufunc of this name.
fn ufunc(name: &str) -> &'static UFunc {
    let found = table::ALL.iter().find(|u| u.name() == name);
    found.unwrap_or_else(|| panic!("no ufunc {name}"))
}
