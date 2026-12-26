//! Matrices with a pattern (`numpy/lib/_twodim_base_impl.py`).

use crate::args::{Accumulate, Integer, IntoInteger, IntoValue, IntoView, options::options};
use crate::error::Result;
use crate::ufunc::{GREATER_EQUAL, MULTIPLY};
use crate::{Array, ArrayLike, ArrayView, Arrays, int64, s};
use rustynumpy_core::Error;

/// `np.diag(v, k)`: the diagonal of a matrix, or a matrix with `v` on its diagonal, if `v` has one
/// dimension. `k` says which diagonal: positive numbers are above the main one, which is the
/// default (`()`).
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::diag([1, 2], ())?, [[1, 0], [0, 2]]);
/// assert_eq!(np::diag([[1, 2], [3, 4]], 1)?, [2]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array has neither one nor two dimensions.
#[track_caller]
pub fn diag<'a>(v: impl IntoView<'a>, k: impl IntoInteger) -> Result<ArrayView<'a>> {
    let (v, k) = (v.into_view(), k.into_integer().unwrap_or(0));
    match *v.shape() {
        [len] => {
            let n = (len as isize).saturating_add(k.saturating_abs());
            let mut matrix = Array::zeroed(&[n, n], &v.dtype())?;
            if len > 0 {
                matrix.view_mut()?.into_diagonal(k)?.assign(&v)?;
            }
            Ok(matrix.into())
        }
        [_, _] => crate::diagonal(&v, k),
        _ => Err(Error::value("Input must be 1- or 2-d."))?,
    }
}

/// `np.diagflat(v, k)`: a matrix with all elements of an array on its diagonal. `k` says which
/// diagonal, as for [`np::diag`](diag).
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::diagflat([[1], [2]], ())?, [[1, 0], [0, 2]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn diagflat(v: impl ArrayLike, k: impl IntoInteger) -> Result<Array> {
    Ok(diag(v.asarray().ravel()?, k)?.into_owned())
}

options! {
    /// Options of [`np::tri`](crate::tri). The number of columns can also be given directly.
    Tri from integer(columns) {
        /// `M=`: the number of columns, if it is not that of the rows.
        columns: some_integer;
        /// `k=`: the last diagonal with ones. Positive numbers are above the main one.
        k: integer;
        /// `dtype=`: `np::float64` by default.
        dtype: dtype;
    }
}

/// `np.tri(n, M, k, dtype)`: a matrix with ones on and below a diagonal, and zeros above it.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::tri(2, np::Tri::new().dtype("i8"))?, [[1, 0], [1, 1]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn tri(n: impl Integer, options: impl Into<Tri>) -> Result<Array> {
    let options = options.into();
    let (rows, k) = (n.to_isize(), options.k);
    let columns = options.columns.unwrap_or(rows);
    triangle(rows, columns, k)?.astype(options.dtype.get()?.unwrap_or(&crate::float64))
}

/// Which elements of a matrix are on or below a diagonal.
fn triangle(rows: isize, columns: isize, k: isize) -> Result<Array> {
    let first = k.saturating_neg();
    let columns = crate::arange(first..columns.saturating_sub(k))?;
    GREATER_EQUAL.outer(crate::arange(rows)?, columns)
}

/// `np.tril(m, k)`: a copy of a matrix, or of all matrices in an array, with zeros above a diagonal.
/// Positive `k` are diagonals above the main one, which is the default (`()`).
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::tril([[1, 2], [3, 4]], ())?, [[1, 0], [3, 4]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array has no dimensions.
#[track_caller]
pub fn tril(m: impl ArrayLike, k: impl IntoInteger) -> Result<Array> {
    let (m, k) = (m.asarray(), k.into_integer().unwrap_or(0));
    let (rows, columns) = shape_of_matrices(&m)?;
    let zero = Array::zeroed(&[1], &m.dtype())?;
    crate::where_(triangle(rows, columns, k)?, &m, zero)
}

/// `np.triu(m, k)`: a copy of a matrix, or of all matrices in an array, with zeros below a diagonal.
/// Positive `k` are diagonals above the main one, which is the default (`()`).
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::triu([[1, 2], [3, 4]], ())?, [[1, 2], [0, 4]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array has no dimensions.
#[track_caller]
pub fn triu(m: impl ArrayLike, k: impl IntoInteger) -> Result<Array> {
    let (m, k) = (m.asarray(), k.into_integer().unwrap_or(0));
    let (rows, columns) = shape_of_matrices(&m)?;
    let zero = Array::zeroed(&[1], &m.dtype())?;
    crate::where_(triangle(rows, columns, k.saturating_sub(1))?, zero, &m)
}

options! {
    /// Options of [`np::vander`](crate::vander). The number of columns can also be given directly.
    Vander from integer(columns) {
        /// `N=`: the number of columns, if it is not that of the rows.
        columns: some_integer;
        /// `increasing=`: whether the powers increase from left to right.
        increasing: flag;
    }
}

/// `np.vander(x, N, increasing)`: a Vandermonde matrix. Its columns are the powers of `x`, starting
/// with the highest one.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::vander([1, 2, 3], ())?, [[1, 1, 1], [4, 2, 1], [9, 3, 1]]);
/// let powers = np::vander([1, 2, 3], np::Vander::new().columns(2).increasing(true))?;
/// assert_eq!(powers, [[1, 1], [1, 2], [1, 3]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If `x` does not have exactly one dimension, or the number of columns is negative.
#[track_caller]
pub fn vander(x: impl ArrayLike, options: impl Into<Vander>) -> Result<Array> {
    let (x, options) = (x.asarray(), options.into());
    let [rows] = *x.shape() else {
        return Err(Error::value(
            "x must be a one-dimensional array or sequence.",
        ))?;
    };
    let columns = options.columns.unwrap_or(rows as isize);
    let dtype = crate::promote_types(x.dtype(), int64)?;
    let mut powers = Array::zeroed(&[rows as isize, columns], &dtype)?;
    if columns > 0 {
        powers.set((.., 0), 1)?;
    }
    if columns > 1 {
        powers.set((.., 1..), x.reshape((-1, 1))?)?;
        let factors = powers.get((.., 1..))?;
        powers.set(
            (.., 1..),
            MULTIPLY.accumulate(factors, Accumulate::new().axis(1).dtype(dtype))?,
        )?;
    }
    match options.increasing {
        true => Ok(powers),
        false => Ok(powers.get(s![:, ::-1])?.into_owned()),
    }
}

/// `np.mask_indices(n, mask_func, k)`: the index of the elements of a matrix with `n` rows and columns
/// that a function like [`np::triu`](triu) or [`np::tril`](tril) does not replace by zeros.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::arange(9)?.reshape((3, 3))?;
/// assert_eq!(a.get(np::mask_indices(3, np::triu, 1)?)?, [1, 2, 5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The function gets a matrix of ones, and `k`, which is 0 by default (`()`).
///
/// # Errors
/// If `n` is negative, or the function fails.
#[track_caller]
pub fn mask_indices<V: IntoValue>(
    n: impl Integer,
    mask_func: impl FnOnce(Array, isize) -> V,
    k: impl IntoInteger,
) -> Result<Arrays> {
    let ones = crate::ones((n, n), int64)?;
    let mask = mask_func(ones, k.into_integer().unwrap_or(0)).into_value()?;
    crate::nonzero(crate::not_equal(mask, 0)?)
}

options! {
    /// Options of [`np::tril_indices`](crate::tril_indices) and
    /// [`np::triu_indices`](crate::triu_indices). The diagonal can also be given directly.
    TriIndices from integer(k) {
        /// `k=`: the diagonal where the triangle ends. Positive numbers are above the main one.
        k: integer;
        /// `m=`: the number of columns, if it is not that of the rows.
        columns: some_integer;
    }
}

/// `np.tril_indices(n, k, m)`: the index of the elements on and below a diagonal of a matrix with `n`
/// rows.
///
/// ```
/// # use rustynumpy as np;
/// let mut a = np::ones((3, 3), np::int64)?;
/// a.set(np::tril_indices(3, -1)?, 0)?;
/// assert_eq!(a, [[1, 1, 1], [0, 1, 1], [0, 0, 1]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn tril_indices(n: impl Integer, options: impl Into<TriIndices>) -> Result<Arrays> {
    let options = options.into();
    let columns = options.columns.unwrap_or(n.to_isize());
    crate::nonzero(triangle(n.to_isize(), columns, options.k)?)
}

/// `np.triu_indices(n, k, m)`: the index of the elements on and above a diagonal of a matrix with `n`
/// rows.
///
/// ```
/// # use rustynumpy as np;
/// // Each pair of different points once.
/// let [i, j] = np::triu_indices(3, 1)?.unpack()?;
/// assert_eq!((i, j), (np::array([0, 0, 1]), np::array([1, 2, 2])));
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn triu_indices(n: impl Integer, options: impl Into<TriIndices>) -> Result<Arrays> {
    let options = options.into();
    let columns = options.columns.unwrap_or(n.to_isize());
    let below = triangle(n.to_isize(), columns, options.k.saturating_sub(1))?;
    crate::nonzero(!below)
}

/// `np.tril_indices_from(arr, k)`: the index of the elements of a matrix on and below a diagonal, see
/// [`np::tril_indices`](tril_indices).
///
/// # Errors
/// If the array does not have two dimensions.
#[track_caller]
pub fn tril_indices_from(arr: impl ArrayLike, k: impl IntoInteger) -> Result<Arrays> {
    let (rows, options) = indices_for(&arr.asarray(), k)?;
    tril_indices(rows, options)
}

/// `np.triu_indices_from(arr, k)`: the index of the elements of a matrix on and above a diagonal, see
/// [`np::triu_indices`](triu_indices).
///
/// # Errors
/// If the array does not have two dimensions.
#[track_caller]
pub fn triu_indices_from(arr: impl ArrayLike, k: impl IntoInteger) -> Result<Arrays> {
    let (rows, options) = indices_for(&arr.asarray(), k)?;
    triu_indices(rows, options)
}

/// The number of rows, and the options for a triangle in this matrix.
fn indices_for(
    matrix: &ArrayView<'_>,
    k: impl IntoInteger,
) -> rustynumpy_core::Result<(usize, TriIndices)> {
    match *matrix.shape() {
        [rows, columns] => Ok((
            rows,
            TriIndices {
                k: k.into_integer().unwrap_or(0),
                columns: Some(columns as isize),
            },
        )),
        _ => Err(Error::value("input array must be 2-d")),
    }
}

/// The last two dimensions. An array with one dimension is a column with as many rows and columns,
/// as in NumPy: `np.tri(*m.shape[-2:])`.
fn shape_of_matrices(m: &ArrayView<'_>) -> Result<(isize, isize)> {
    match *crate::dims_of(m.shape()) {
        [] => Err(Error::type_(
            "tri() missing 1 required positional argument: 'N'",
        ))?,
        [n] => Ok((n, n)),
        [.., rows, columns] => Ok((rows, columns)),
    }
}
