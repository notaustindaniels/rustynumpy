//! Products of vectors and matrices, and what is on the diagonal.

use super::check_matrix;
use crate::args::{Call, IntoAxes, IntoInteger, IntoView, NewAxis};
use crate::error::Result;
use crate::ufunc::VECDOT;
use crate::{Array, ArrayLike, ArrayList, ArrayView, Trace, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;

/// `np.linalg.outer(x1, x2)`: the product of each element of `x1` with each element of `x2`, as a
/// matrix.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::linalg::outer([1, 2], [10, 20, 30])?, [[10, 20, 30], [20, 40, 60]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If one of them is no vector, unlike in [`np::outer`](crate::outer), or the elements cannot be
/// multiplied.
#[track_caller]
pub fn outer(x1: impl ArrayLike, x2: impl ArrayLike) -> Result<Array> {
    let (x1, x2) = (x1.asarray(), x2.asarray());
    if x1.ndim() != 1 || x2.ndim() != 1 {
        return Err(Error::value(format!(
            "Input arrays must be one-dimensional, but they are x1.ndim={} and x2.ndim={}.",
            x1.ndim(),
            x2.ndim()
        )))?;
    }
    crate::outer(x1, x2)
}

/// `np.linalg.cross(x1, x2, axis)`: the cross product of vectors with three elements, which are along
/// the last axis if it is `()`. See [`np::cross`](crate::cross).
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::linalg::cross([1, 0, 0], [0, 1, 0], ())?, [0, 0, 1]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis, or its length is not 3.
#[track_caller]
pub fn cross(x1: impl ArrayLike, x2: impl ArrayLike, axis: impl IntoAxes) -> Result<Array> {
    let axis = axis.into_axes().one(Some(-1))?.unwrap_or(-1);
    crate::cross(x1, x2, crate::Cross::new().axis(axis))
}

/// `np.linalg.vecdot(x1, x2, axis)`: the dot products of vectors, which are along the last axis if it
/// is `()`. The complex conjugate of `x1` is taken.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2], [3, 4]]);
/// assert_eq!(np::linalg::vecdot(&a, &a, ())?, [5, 25]);
/// assert_eq!(np::linalg::vecdot(&a, &a, 0)?, [10, 20]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis, the shapes do not fit together, or the elements cannot be multiplied.
#[track_caller]
pub fn vecdot(x1: impl ArrayLike, x2: impl ArrayLike, axis: impl IntoAxes) -> Result<Array> {
    let axis = axis.into_axes().one(Some(-1))?.unwrap_or(-1);
    VECDOT.call((x1, x2), Call::new().axis(axis))
}

/// `np.linalg.diagonal(x, offset)`: the elements on a diagonal of the matrices in the last two axes.
/// Positive offsets are above the main diagonal.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::arange(8)?.reshape((2, 2, 2))?;
/// assert_eq!(np::linalg::diagonal(&a, ())?, [[0, 3], [4, 7]]);
/// assert_eq!(np::linalg::diagonal(&a, 1)?, [[1], [5]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`np::diagonal`](crate::diagonal) takes the matrices in the first two axes.
///
/// # Errors
/// If the array has fewer than two dimensions.
#[track_caller]
pub fn diagonal<'a>(x: impl IntoView<'a>, offset: impl IntoInteger) -> Result<ArrayView<'a>> {
    let offset = offset.into_integer().unwrap_or(0);
    Ok(calls::diagonal(&x.into_view(), offset, -2, -1)?)
}

/// `np.linalg.trace(x, offset, dtype)`: the sum of the elements on a diagonal of the matrices in the
/// last two axes.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::arange(8)?.reshape((2, 2, 2))?;
/// assert_eq!(np::linalg::trace(&a, ())?, [3, 11]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`np::trace`](crate::trace) takes the matrices in the first two axes.
///
/// # Errors
/// If the array has fewer than two dimensions, or `axis1` or `axis2` are among the options.
#[track_caller]
pub fn trace(x: impl ArrayLike, options: impl Into<Trace>) -> Result<Array> {
    Ok(options.into().of_last_axes(&x.asarray())?)
}

/// `np.linalg.multi_dot(arrays)`: the product of several matrices, multiplied in the order that takes
/// the least time. The first and the last one may be vectors.
///
/// ```
/// # use rustynumpy as np;
/// let (a, b) = (np::ones((100, 3), ())?, np::ones((3, 100), ())?);
/// let x = np::ones(100, ())?;
/// // a @ (b @ x), which does not need a matrix with 100 x 100 elements
/// assert_eq!(np::linalg::multi_dot([&a, &b, &x])?.at::<f64>(0)?, 300.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there are fewer than two arrays, one between the others is no matrix, or the shapes do not fit
/// together.
#[track_caller]
pub fn multi_dot(arrays: impl ArrayList) -> Result<Array> {
    let mut arrays = arrays.views();
    match &arrays[..] {
        [] | [_] => return Err(Error::value("Expecting at least two arrays."))?,
        [a, b] => return Ok(calls::dot(a, b)?),
        _ => {}
    }
    let last = arrays.len() - 1;
    let starts_with_vector = arrays[0].ndim() == 1;
    let ends_with_vector = arrays[last].ndim() == 1;
    if starts_with_vector {
        arrays[0] = arrays[0].get((NewAxis, ..))?;
    }
    if ends_with_vector {
        arrays[last] = arrays[last].get((.., NewAxis))?;
    }
    arrays.iter().try_for_each(check_matrix)?;
    let order = best_order(&arrays);
    let product = multiply_in_order(&arrays, &order, 0, last)?;
    Ok(match (starts_with_vector, ends_with_vector) {
        (true, true) => product.get((0, 0))?.into_owned(),
        (false, false) => product,
        _ => product.ravel()?.into_owned(),
    })
}

/// Where to split the products: `order[i][j]` is the last matrix of the left part of the product of
/// all from `i` to `j` (`_multi_dot_matrix_chain_order`).
fn best_order(matrices: &[ArrayView<'_>]) -> Vec<Vec<usize>> {
    let n = matrices.len();
    let rows = matrices.iter().map(|matrix| matrix.shape()[0]);
    let columns = matrices[n - 1].shape()[1];
    let sizes: Vec<f64> = rows.chain([columns]).map(|size| size as f64).collect();
    // The number of multiplications for each part.
    let mut costs = vec![vec![0.0; n]; n];
    let mut order = vec![vec![0; n]; n];
    for length in 1..n {
        for i in 0..n - length {
            let j = i + length;
            costs[i][j] = f64::INFINITY;
            for k in i..j {
                let cost = costs[i][k] + costs[k + 1][j] + sizes[i] * sizes[k + 1] * sizes[j + 1];
                if cost < costs[i][j] {
                    costs[i][j] = cost;
                    order[i][j] = k;
                }
            }
        }
    }
    order
}

fn multiply_in_order(
    matrices: &[ArrayView<'_>],
    order: &[Vec<usize>],
    i: usize,
    j: usize,
) -> engine::Result<Array> {
    // The parts are products, or matrices as they are.
    let part = |i: usize, j: usize| match i == j {
        true => Ok(matrices[i].clone()),
        false => multiply_in_order(matrices, order, i, j).map(ArrayView::from),
    };
    let k = order[i][j];
    calls::dot(&part(i, k)?, &part(k + 1, j)?)
}
