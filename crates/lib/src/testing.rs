//! Assertions on arrays, numbers and texts: `numpy.testing` (`testing/_private/utils.py`).
//!
//! Every check exists twice. `check_equal(a, b)` returns a `Result`: the text of a failed check
//! is that of NumPy's `AssertionError`, and its kind is [`ErrorKind::Assertion`]. Other kinds mean
//! that the comparison itself was not possible, where NumPy raises that exception.
//! `assert_equal(a, b)` panics with the same text at the line of its caller, which is what tests
//! want. The forms that end in `_with` take NumPy's keyword arguments.
//!
//! ```
//! use rustynumpy_core::NdArray;
//! use rustynumpy_lib::testing::{assert_allclose, assert_equal, check_array_equal};
//!
//! let a = NdArray::from_vec(vec![1.0, 2.0, 3.0]);
//! assert_equal(a.shape(), [3]);
//! assert_allclose(&a, [1.0, 2.0, 3.0 + 1e-9]);
//!
//! let error = check_array_equal(&a, [1.0, 2.0, 4.0]).unwrap_err();
//! assert_eq!(
//!     error.to_string(),
//!     "
//! Arrays are not equal
//!
//! Mismatched elements: 1 / 3 (33.3%)
//! Mismatch at index:
//!  [2]: 3.0 (ACTUAL), 4.0 (DESIRED)
//! Max absolute difference among violations: 1.
//! Max relative difference among violations: 0.25
//!  ACTUAL: array([1., 2., 3.])
//!  DESIRED: array([1., 2., 4.])"
//! );
//! ```
//!
//! [`check_equal`], [`check_almost_equal`] and [`check_approx_equal`] distinguish Python's
//! numbers, NumPy's scalars, arrays, lists and dicts, which an [`Item`] stands for. An
//! array without dimensions is always an array here; pass a [`Scalar`] for what is a NumPy
//! scalar in Python.
//!
//! [`ErrorKind::Assertion`]: rustynumpy_core::ErrorKind::Assertion
//! [`Scalar`]: rustynumpy_core::Scalar

mod arrays;
mod difflib;
mod equal;
mod files;
mod item;
mod message;
mod pprint;
mod process;
mod raises;
mod regex;
mod text;
mod ulp;

use rustynumpy_core::{Error, ErrorKind, Result};

pub use arrays::*;
pub use equal::*;
pub use files::*;
pub use item::Item;
pub use message::*;
pub use process::*;
pub use raises::*;
pub use ulp::*;

/// Why a check failed. The kind is `Assertion`, unless the operands could not be compared.
pub type AssertionError = Error;

/// A failed check with this text.
fn failure(message: impl Into<String>) -> AssertionError {
    Error::new(ErrorKind::Assertion, message)
}

/// The value, or a panic at the line of the caller with the text of the error. The type of
/// errors that are no failed checks precedes their text, as in a traceback.
#[track_caller]
fn pass<T>(result: Result<T>) -> T {
    match result {
        Ok(value) => value,
        Err(e) if e.kind() == ErrorKind::Assertion => panic!("{e}"),
        Err(e) => panic!("{}: {e}", e.kind().python_name()),
    }
}

/// `np.testing.assert_`: a check of a condition, which in contrast to `assert!` does not
/// disappear if NumPy runs with `python -O`.
pub fn check_(condition: bool, message: impl Into<String>) -> Result<(), AssertionError> {
    if condition { Ok(()) } else { Err(failure(message)) }
}

/// [`check_`] that panics.
#[track_caller]
pub fn assert_(condition: bool, message: impl Into<String>) {
    pass(check_(condition, message))
}
