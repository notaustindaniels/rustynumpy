//! Matrices with a pattern (`numpy/lib/_twodim_base_impl.py`).

use crate::args::{Integer, IntoInteger, IntoView, options::options};
use crate::error::Result;
use crate::ufunc::GREATER_EQUAL;
use crate::{Array, ArrayLike, ArrayView};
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
