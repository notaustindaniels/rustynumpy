//! The ufuncs of `np.strings`, for fixed-width strings and for `StringDType`, and
//! what else NumPy does with whole arrays of strings.
//!
//! The kernels for single strings are in the crate [`rnp_text`].

mod case;
mod compare;
mod fixed;
mod promote;
#[cfg(test)]
mod tests;
mod variable;

pub use case::{CaseMethod, map_case};
pub use compare::{compare_arrays, compare_chararrays, comparison_from_str};
pub use rnp_text::strings::loops::CompareOp;

use crate::ufunc::Ufunc;

/// Adds the string methods of a built-in ufunc: `add`, `multiply`, comparisons,
/// `minimum`, `maximum`, `isnan`, and all of `str_len`, `find`, `_replace`, ...
pub fn register(ufunc: &mut Ufunc) {
    fixed::register(ufunc);
    promote::register_fixed(ufunc);
    variable::register(ufunc);
    promote::register_variable(ufunc);
}
