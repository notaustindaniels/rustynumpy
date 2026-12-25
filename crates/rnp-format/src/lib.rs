//! NumPy's number formatting, number parsing and array printing in Rust.
//!
//! The functions of this crate return the same text, the same numbers and the same error
//! messages as NumPy 2.5.3 running on Python 3.13.
//!
//! ```
//! use rnp_format::arrayprint::SliceArray;
//! use rnp_format::parse::fromstring::from_string;
//!
//! let numbers: Vec<f64> = from_string(b"0.1, 0.25, 1e3", b",", None)?;
//! assert_eq!(
//!     format!("{:?}", SliceArray::from(&numbers)),
//!     "array([1.0e-01, 2.5e-01, 1.0e+03])"
//! );
//! # Ok::<(), rnp_format::error::Error>(())
//! ```
//!
//! # Overview
//!
//! | NumPy | Rust |
//! |---|---|
//! | `np.format_float_positional`, `np.format_float_scientific` | [`dragon4`] |
//! | `str` and `repr` of scalars | [`scalar`] |
//! | `str` and `repr` of arrays, `np.array2string`, `np.set_printoptions` | [`arrayprint`] |
//! | `str` and `repr` of dtypes | [`arrayprint::DType`] |
//! | casts from strings to numbers | [`parse::python`] |
//! | `np.fromstring`, `np.fromfile` with a separator | [`parse::fromstring`] |
//! | the numbers in `np.loadtxt` | [`parse::textreading`] |
//! | the C functions `NumPyOS_*` | [`parse::numpyos`], [`scalar::ascii_format`] |
//! | Python's `repr` of `str` and `bytes` | [`pyrepr`] |
//!
//! # Long double
//!
//! Rust has no extended precision.  `np.longdouble` is the same as `np.float64` here, like
//! on Windows and on macOS with Apple silicon, but it prints and parses by its own rules.
//! That is why some functions exist in a variant for it.

pub mod arrayprint;
pub mod dragon4;
pub mod error;
pub mod parse;
pub mod pyrepr;
pub mod scalar;
#[cfg(test)]
mod testing;
mod unicode;
