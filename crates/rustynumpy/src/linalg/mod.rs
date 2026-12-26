//! `np.linalg`: linear algebra (`numpy/linalg/_linalg.py`).
//!
//! ```
//! # use rustynumpy as np;
//! let a = np::array([[2.0, 1.0], [1.0, 3.0]]);
//! let x = np::linalg::solve(&a, [3.0, 5.0])?;
//! assert!(np::allclose(a.matmul(&x), [3.0, 5.0], ())?);
//!
//! let (eigenvalues, _) = np::linalg::eigh(&a, ())?;
//! assert!(np::allclose(eigenvalues.sum(())?, np::linalg::trace(&a, ())?, ())?);
//! # Ok::<(), np::Error>(())
//! ```
//!
//! The functions work with single matrices and with stacks of them: the matrices are in the last two
//! axes. They calculate with 64 bits, and return `float32` or `complex64` if the matrices consist of
//! these. Where a calculation is impossible, the error has the kind
//! [`LinAlg`](crate::ErrorKind::LinAlg), which is `LinAlgError` in Python:
//!
//! ```
//! # use rustynumpy as np;
//! let error = np::linalg::inv([[1, 2], [2, 4]]).unwrap_err();
//! assert_eq!(error.kind(), np::ErrorKind::LinAlg);
//! assert_eq!(error.message(), "Singular matrix");
//! ```

mod decompositions;
mod equations;
mod norms;
mod products;

pub use crate::{matmul, matrix_transpose, tensordot};
pub use decompositions::*;
pub use equations::*;
pub use norms::*;
pub use products::*;

use crate::math::fpstatus::{self, FpFlags};
use crate::{Array, ArrayView, DType, ErrState, calls, complex64, complex128, float32, float64};
use calls::Results;
use rustynumpy_core::{Error, ErrorKind, Result, TypeNum};

fn linalg_error(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::LinAlg, message.into())
}

/// Which loop to take, and the dtype of the results (`_commonType`).
struct Types {
    is_complex: bool,
    is_double: bool,
}

impl Types {
    fn of(arrays: &[&ArrayView<'_>]) -> Result<Types> {
        let (mut is_complex, mut is_double) = (false, false);
        for array in arrays {
            let num = array.raw().dtype.num();
            is_complex |= num.is_complex();
            is_double |= match num {
                TypeNum::FLOAT32 | TypeNum::COMPLEX64 => false,
                TypeNum::FLOAT64 | TypeNum::COMPLEX128 => true,
                _ if num.is_float() || num.is_complex() => {
                    return Err(Error::type_(format!(
                        "array type {} is unsupported in linalg",
                        array.dtype().name()
                    )));
                }
                _ => true,
            };
        }
        Ok(Types {
            is_complex,
            is_double,
        })
    }

    /// The types of the loop for real or for complex numbers.
    fn choose(&self, real: &'static str, complex: &'static str) -> &'static str {
        match self.is_complex {
            true => complex,
            false => real,
        }
    }

    fn result(&self) -> DType {
        match self.is_complex {
            true => self.complex(),
            false => self.real(),
        }
    }

    fn real(&self) -> DType {
        match self.is_double {
            true => float64,
            false => float32,
        }
    }

    fn complex(&self) -> DType {
        match self.is_double {
            true => complex128,
            false => complex64,
        }
    }
}

/// `array.astype(dtype, copy=False)`
fn cast(array: Array, dtype: &DType) -> Result<Array> {
    match array.dtype() == *dtype {
        true => Ok(array),
        false => array.cast_to(dtype.engine()),
    }
}

/// Calls a function of the engine, and says whether it succeeded for all matrices. It sets the flag
/// for invalid results if not.
fn try_call(name: &str, operands: &[&ArrayView<'_>], types: &str) -> Result<(Results, bool)> {
    crate::errstate(ErrState::default(), || {
        fpstatus::clear();
        let results = calls::matrix_ufunc(name, operands, types)?;
        let failed = fpstatus::get().contains(FpFlags::INVALID);
        Ok((results, !failed))
    })
}

/// Calls a function of the engine, which fails with this message.
fn call(name: &str, operands: &[&ArrayView<'_>], types: &str, failure: &str) -> Result<Results> {
    match try_call(name, operands, types)? {
        (results, true) => Ok(results),
        (_, false) => Err(linalg_error(failure)),
    }
}

/// The only result of a function.
fn one(mut results: Results) -> Array {
    results.pop().expect("there is one result")
}

/// All results of a function.
fn several<const N: usize>(results: Results) -> [Array; N] {
    let mut results = results.into_iter();
    std::array::from_fn(|_| results.next().expect("there are as many results"))
}

/// `_assert_2d`
fn check_matrix(a: &ArrayView<'_>) -> Result<()> {
    match a.ndim() {
        2 => Ok(()),
        ndim => Err(linalg_error(format!(
            "{ndim}-dimensional array given. Array must be two-dimensional"
        ))),
    }
}

/// The number of rows and columns (`_assert_stacked_2d`).
fn check_matrices(a: &ArrayView<'_>) -> Result<(usize, usize)> {
    match *a.shape() {
        [.., m, n] => Ok((m, n)),
        _ => Err(linalg_error(format!(
            "{}-dimensional array given. Array must be at least two-dimensional",
            a.ndim()
        ))),
    }
}

/// The number of rows, which is that of the columns (`_assert_stacked_square`).
fn check_square(a: &ArrayView<'_>) -> Result<usize> {
    match check_matrices(a)? {
        (m, n) if m == n => Ok(n),
        _ => Err(linalg_error(
            "Last 2 dimensions of the array must be square",
        )),
    }
}

/// `_assert_finite`
fn check_finite(a: &ArrayView<'_>) -> Result<()> {
    let is_finite = crate::isfinite(a)?;
    match calls::count_nonzero(&is_finite)? == is_finite.size() {
        true => Ok(()),
        false => Err(linalg_error("Array must not contain infs or NaNs")),
    }
}

/// Whether the matrices have no elements (`_is_empty_2d`).
fn are_empty(a: &ArrayView<'_>) -> bool {
    a.shape().iter().rev().take(2).any(|&n| n == 0)
}
