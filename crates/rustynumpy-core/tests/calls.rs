//! How the extension delays the release of what running calls may still use. It is tested from here
//! because tests in the extension itself would have to be linked to a Python library.

#[path = "../../rustynumpy-python/src/support/calls.rs"]
#[allow(dead_code)]
mod calls;
