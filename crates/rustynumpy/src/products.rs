//! Products of vectors and matrices, and convolutions (`numpy/_core/numeric.py`).

use crate::args::options::options;
use crate::error::Result;
use crate::ufunc::MULTIPLY;
use crate::{Array, ArrayLike, ArrayView, Diagonal, Kind, calls};
use rustynumpy_core::Error;
use rustynumpy_core::flags::CorrelateMode;

/// `np.dot(a, b)`: the product of two matrices, or the sum of the products of two vectors.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::dot([1, 2], [3, 4])?, 11);
/// assert_eq!(np::dot([[1, 0], [0, 2]], [[3, 4], [5, 6]])?, [[3, 4], [10, 12]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// With more dimensions, the last axis of `a` meets the last but one of `b`, for each combination
/// of the others. [`np::matmul`](crate::matmul) multiplies lists of matrices instead.
///
/// # Errors
/// If the lengths of these axes differ, or the elements cannot be multiplied.
#[track_caller]
pub fn dot(a: impl ArrayLike, b: impl ArrayLike) -> Result<Array> {
    Ok(calls::dot(&a.asarray(), &b.asarray())?)
}

/// `np.inner(a, b)`: the sums of the products along the last axes of both arrays.
///
/// # Errors
/// If the lengths of these axes differ, or the elements cannot be multiplied.
#[track_caller]
pub fn inner(a: impl ArrayLike, b: impl ArrayLike) -> Result<Array> {
    Ok(calls::inner(&a.asarray(), &b.asarray())?)
}

/// `np.vdot(a, b)`: the sum of the products of all elements, with the complex conjugate of `a`.
/// Both arrays are flattened.
///
/// # Errors
/// If the numbers of elements differ, or these cannot be multiplied.
#[track_caller]
pub fn vdot(a: impl ArrayLike, b: impl ArrayLike) -> Result<Array> {
    Ok(calls::vdot(&a.asarray(), &b.asarray())?)
}

/// `np.outer(a, b)`: the product of each element of `a` with each element of `b`, as a matrix. Both
/// arrays are flattened.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::outer([1, 2], [10, 20, 30])?, [[10, 20, 30], [20, 40, 60]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be multiplied.
#[track_caller]
pub fn outer(a: impl ArrayLike, b: impl ArrayLike) -> Result<Array> {
    MULTIPLY.outer(a.asarray().ravel()?, b.asarray().ravel()?)
}

/// `np.trace(a, offset, axis1, axis2)`: the sum of the elements on a diagonal of a matrix, or of each
/// matrix in an array.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::trace([[1, 2], [3, 4]], ())?, 5);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array has fewer than two dimensions, or there are no such axes.
#[track_caller]
pub fn trace(a: impl ArrayLike, options: impl Into<Diagonal>) -> Result<Array> {
    crate::diagonal(&a.asarray(), options)?.sum(-1)
}

/// Which part of a convolution to compute, for [`np::convolve`](convolve) and
/// [`np::correlate`](correlate).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ConvolveMode {
    /// `"full"`: every sum with at least one product.
    Full,
    /// `"same"`: the middle part, with the length of the longer array.
    Same,
    /// `"valid"`: the sums in which the shorter array takes part completely.
    Valid,
}

/// The default of [`np::convolve`](convolve).
impl From<()> for ConvolveMode {
    fn from((): ()) -> ConvolveMode {
        ConvolveMode::Full
    }
}

impl ConvolveMode {
    fn engine(self) -> CorrelateMode {
        match self {
            ConvolveMode::Full => CorrelateMode::Full,
            ConvolveMode::Same => CorrelateMode::Same,
            ConvolveMode::Valid => CorrelateMode::Valid,
        }
    }
}

/// `np.convolve(a, v, mode)`: the sums of the products of one array with the other one in reverse
/// order, at all distances: how polynomials are multiplied and signals are filtered. The mode is
/// [`Full`](ConvolveMode::Full) if it is `()`.
///
/// ```
/// # use rustynumpy as np;
/// use np::ConvolveMode;
/// assert_eq!(np::convolve([1, 2, 3], [1, 1], ())?, [1, 3, 5, 3]);
/// assert_eq!(np::convolve([1, 2, 3], [1, 1], ConvolveMode::Valid)?, [3, 5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If an array is empty or has more than one dimension.
#[track_caller]
pub fn convolve(
    a: impl ArrayLike,
    v: impl ArrayLike,
    mode: impl Into<ConvolveMode>,
) -> Result<Array> {
    let (a, v) = (a.asarray(), v.asarray());
    let (mut a, mut v) = (crate::atleast_1d(&a), crate::atleast_1d(&v));
    for (array, name) in [(&a, "a"), (&v, "v")] {
        if array.shape()[0] == 0 {
            return Err(Error::value(format!("{name} cannot be empty")))?;
        }
    }
    if v.shape()[0] > a.shape()[0] {
        (a, v) = (v, a);
    }
    let v = crate::flip(&v, 0)?;
    Ok(calls::correlate(&a, &v, mode.into().engine())?)
}

options! {
    /// Options of [`np::correlate`](crate::correlate). The mode can also be given directly.
    Correlate from value(mode: ConvolveMode) {
        /// `mode=`: which part to compute.
        mode: value(ConvolveMode) = ConvolveMode::Valid;
    }
}

/// `np.correlate(a, v, mode)`: the sums of the products of both arrays at all distances. The complex
/// conjugate of `v` is taken. The mode is [`Valid`](ConvolveMode::Valid) if it is `()`.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::correlate([1, 2, 3], [0, 1], ())?, [2, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If an array is empty or has more than one dimension.
#[track_caller]
pub fn correlate(
    a: impl ArrayLike,
    v: impl ArrayLike,
    options: impl Into<Correlate>,
) -> Result<Array> {
    let mode = options.into().mode.engine();
    let (a, v) = (a.asarray(), v.asarray());
    let v = match v.dtype().kind() {
        Kind::Complex => crate::conjugate(&v)?.into(),
        _ => v,
    };
    Ok(calls::correlate(&a, &v, mode)?)
}

/// # Products
impl ArrayView<'_> {
    /// `a.dot(b)`, see [`np::dot`](crate::dot).
    #[track_caller]
    pub fn dot(&self, b: impl ArrayLike) -> Result<Array> {
        dot(self, b)
    }

    /// `a.trace(...)`, see [`np::trace`](crate::trace).
    #[track_caller]
    pub fn trace(&self, options: impl Into<Diagonal>) -> Result<Array> {
        trace(self, options)
    }
}
