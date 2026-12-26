//! `numpy.matlib`: functions that make matrices (`matlib.py`). `rand` and `randn` are among the
//! functions for random numbers.

use rustynumpy_core::args::{IntoShape, Order, SignedArg};
use rustynumpy_core::create::{ArrayOpts, IntoArray, array_with, asarray};
use rustynumpy_core::dtype::IntoDType;
use rustynumpy_core::manip::{EyeOpts, eye_with as eye_array};
use rustynumpy_core::{DType, Ellipsis, NdArray, Result, bail, s};

use super::{Matrix, asmatrix};

/// Matrix whose elements have no particular values: `matlib.empty(shape, dtype)`. A shape with one
/// number makes a row.
pub fn empty(shape: impl IntoShape, dtype: impl IntoDType) -> Result<Matrix> {
    empty_order(shape, dtype, Order::C)
}

/// `matlib.empty(shape, dtype, order)`
pub fn empty_order(shape: impl IntoShape, dtype: impl IntoDType, order: Order) -> Result<Matrix> {
    let order = if order == Order::F { Order::F } else { Order::C };
    // Strings without a length keep it.
    Matrix::from_array(NdArray::zeros_order(shape, dtype, order)?)
}

/// Matrix of ones: `matlib.ones(shape, dtype)`.
///
/// ```
/// use rustynumpy_core::DType;
/// use rustynumpy_lib::matrix::matlib;
/// assert_eq!(matlib::ones(2, DType::I64)?.to_string(), "[[1 1]]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn ones(shape: impl IntoShape, dtype: impl IntoDType) -> Result<Matrix> {
    ones_order(shape, dtype, Order::C)
}

/// `matlib.ones(shape, dtype, order)`
pub fn ones_order(shape: impl IntoShape, dtype: impl IntoDType, order: Order) -> Result<Matrix> {
    let a = empty_order(shape, dtype, order)?;
    a.fill(1)?;
    Ok(a)
}

/// Matrix of zeros: `matlib.zeros(shape, dtype)`. Strings are `"0"`, not empty.
pub fn zeros(shape: impl IntoShape, dtype: impl IntoDType) -> Result<Matrix> {
    zeros_order(shape, dtype, Order::C)
}

/// `matlib.zeros(shape, dtype, order)`
pub fn zeros_order(shape: impl IntoShape, dtype: impl IntoDType, order: Order) -> Result<Matrix> {
    let a = empty_order(shape, dtype, order)?;
    a.fill(0)?;
    Ok(a)
}

/// Square matrix with ones on the diagonal and zeros elsewhere: `matlib.identity(n)`.
pub fn identity(n: impl SignedArg) -> Result<Matrix> {
    identity_with(n, DType::F64)
}

/// `matlib.identity(n, dtype)`
pub fn identity_with(n: impl SignedArg, dtype: impl IntoDType) -> Result<Matrix> {
    let (n, dtype) = (n.to_isize(), dtype.into_dtype()?);
    let Ok(size) = usize::try_from(n) else {
        bail!(Value, "negative dimensions are not allowed");
    };
    let opts = ArrayOpts { dtype: Some(dtype.clone()), ..Default::default() };
    let one_and_zero = array_with([1i64, 0], &opts)?;
    let b = empty([size, size], dtype)?;
    b.set_i(Ellipsis, one_and_zero.i(1)?)?;
    let diagonal = b.reshape(-1)?.i(s![.., ..;n + 1])?;
    diagonal.set_i(Ellipsis, one_and_zero.i(0)?)?;
    Ok(b)
}

/// Square matrix with ones on the diagonal and zeros elsewhere: `matlib.eye(n)`.
pub fn eye(n: impl SignedArg) -> Result<Matrix> {
    eye_with(n, &EyeOpts::default())
}

/// `matlib.eye(n, M, k, dtype, order)`
pub fn eye_with(n: impl SignedArg, opts: &EyeOpts) -> Result<Matrix> {
    asmatrix(eye_array(n, opts)?)
}

/// An array repeated `m` times along the first axis and `n` times along the second one:
/// `matlib.repmat(a, m, n)`. One dimension counts as a row.
///
/// The result is a plain array; NumPy makes a matrix of a matrix, as [`Matrix::from_array`] does.
///
/// ```
/// use rustynumpy_lib::matrix::matlib::repmat;
/// assert_eq!(repmat([1, 2], 2, 2)?.to_string(), "[[1 2 1 2]\n [1 2 1 2]]");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn repmat(a: impl IntoArray, m: isize, n: isize) -> Result<NdArray> {
    let a = asarray(a)?;
    let (rows, columns) = match *a.shape() {
        [] => (1, 1),
        [n] => (1, n as isize),
        [m, n] => (m as isize, n as isize),
        _ => bail!(Value, "too many values to unpack (expected 2)"),
    };
    let c = a.reshape([1, a.size() as isize])?.repeat(m, 0)?;
    let c = c.reshape([rows.wrapping_mul(m), columns])?.repeat(n, 0)?;
    c.reshape([rows.wrapping_mul(m), columns.wrapping_mul(n)])
}
