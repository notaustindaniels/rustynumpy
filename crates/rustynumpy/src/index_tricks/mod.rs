//! Grids, and arrays of indices (`numpy/lib/_index_tricks_impl.py`,
//! `numpy/lib/_function_base_impl.py`).

mod grids;
mod joins;

pub use grids::*;
pub use joins::*;

use crate::args::{ArrayList, Integer, IntoInteger, IntoShape, Value, Writable, options::options};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, Arrays, DType, IntoDType, Kind, calls, int64};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::dims::Dims;
use rustynumpy_core::flags::{ClipMode, Order};

/// `np.indices(dimensions, dtype)`: an array for each axis that contains the index of each element
/// along this axis. All of them are one array with one more dimension. The dtype is `np::int64` if
/// it is `()`.
///
/// ```
/// # use rustynumpy as np;
/// let [rows, columns] = np::indices((2, 3), ())?.unpack::<np::Array, 2>()?;
/// assert_eq!(rows, [[0, 0, 0], [1, 1, 1]]);
/// assert_eq!(columns, [[0, 1, 2], [0, 1, 2]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`np::indices_sparse`](indices_sparse) needs much less memory.
///
/// # Errors
/// If a dimension is negative, or there is not enough memory.
#[track_caller]
pub fn indices(dimensions: impl IntoShape, dtype: impl IntoDType) -> Result<Array> {
    let dtype = dtype.into_dtype()?.unwrap_or(int64);
    let mut shape = dimensions.into_shape().0;
    shape.insert(0, shape.len() as isize);
    let mut grid = Array::zeroed(&shape, &dtype)?;
    for (axis, indices) in sparse(&shape[1..], &dtype)?.iter().enumerate() {
        grid.set(axis, indices)?;
    }
    Ok(grid)
}

/// `np.indices(dimensions, dtype, sparse=True)`: an array for each axis with the indices along this
/// axis. The other axes have the length 1, so that the arrays can be broadcast.
///
/// ```
/// # use rustynumpy as np;
/// let [rows, columns] = np::indices_sparse((2, 3), ())?.unpack()?;
/// assert_eq!(rows, [[0], [1]]);
/// assert_eq!(columns, [[0, 1, 2]]);
/// assert_eq!(rows * 10 + columns, [[0, 1, 2], [10, 11, 12]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If a dimension is negative.
#[track_caller]
pub fn indices_sparse(dimensions: impl IntoShape, dtype: impl IntoDType) -> Result<Arrays> {
    let dtype = dtype.into_dtype()?.unwrap_or(int64);
    Ok(sparse(&dimensions.into_shape().0, &dtype)?)
}

fn sparse(dimensions: &[isize], dtype: &DType) -> engine::Result<Arrays> {
    let indices = dimensions.iter().enumerate().map(|(axis, &dim)| {
        let indices = calls::arange(0.0, dim as f64, 1.0, dtype)?;
        along_axis(&indices, axis, dimensions.len(), dim)
    });
    Ok(Arrays(indices.collect::<engine::Result<_>>()?))
}

/// Gives an array of the length `len` as many dimensions, all but one of which are 1.
fn along_axis(
    array: &ArrayView<'_>,
    axis: usize,
    ndim: usize,
    len: isize,
) -> engine::Result<Array> {
    let mut shape = Dims::from_elem(1, ndim);
    shape[axis] = len;
    Ok(array.reshaped(&shape)?.to_owned())
}

options! {
    /// Options of [`np::meshgrid`](crate::meshgrid). The order of the axes can also be given
    /// directly.
    Meshgrid from value(indexing: &str) {
        /// `indexing=`: `"xy"` if `x` goes from left to right and `y` from top to bottom, which is
        /// the default, or `"ij"` if the first array goes along the first axis.
        indexing: into(String) = "xy".to_owned();
        /// `sparse=`: whether the arrays have the length 1 along the axes on which they do not
        /// depend.
        sparse: flag;
    }
}

/// `np.meshgrid(*xi, indexing, sparse)`: the coordinates of the points of a grid, an array for each
/// axis, from the positions on the axes.
///
/// ```
/// # use rustynumpy as np;
/// let [x, y] = np::meshgrid(([1, 2, 3], [10, 20]), ())?.unpack()?;
/// assert_eq!(x, [[1, 2, 3], [1, 2, 3]]);
/// assert_eq!(y, [[10, 10, 10], [20, 20, 20]]);
///
/// let [x, y] = np::meshgrid(([1, 2, 3], [10, 20]), "ij")?.unpack()?;
/// assert_eq!(x + y, [[11, 21], [12, 22], [13, 23]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If `indexing` is neither `"xy"` nor `"ij"`, or there is not enough memory.
#[track_caller]
pub fn meshgrid(xi: impl ArrayList, options: impl Into<Meshgrid>) -> Result<Arrays> {
    let options = options.into();
    let is_xy = match &options.indexing[..] {
        "xy" => true,
        "ij" => false,
        _ => {
            return Err(Error::value(
                "Valid values for `indexing` are 'xy' and 'ij'.",
            ))?;
        }
    };
    let xi = xi.views();
    let axis_of = |i| match i {
        0 | 1 if is_xy && xi.len() > 1 => 1 - i,
        _ => i,
    };
    let sparse = xi
        .iter()
        .enumerate()
        .map(|(i, x)| along_axis(x, axis_of(i), xi.len(), -1))
        .collect::<engine::Result<Vec<_>>>()?;
    if options.sparse || sparse.is_empty() {
        return Ok(Arrays(sparse));
    }
    let shape = calls::broadcast_shape(&sparse.iter().map(|x| &**x).collect::<Vec<_>>())?;
    let dense = sparse
        .iter()
        .map(|x| calls::copy(&calls::broadcast_to(x, &shape)?, None, Order::C));
    Ok(Arrays(dense.collect::<engine::Result<_>>()?))
}

/// `np.ix_(*args)`: an index that selects all combinations of indices: the elements where the given
/// rows and columns cross.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::arange(12)?.reshape((3, 4))?;
/// assert_eq!(a.get(np::ix_(([0, 2], [1, 3]))?)?, [[1, 3], [9, 11]]);
/// assert_eq!(a.get(np::ix_(([true, false, true], [1, 3]))?)?, [[1, 3], [9, 11]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If one of the arrays does not have exactly one dimension.
#[track_caller]
pub fn ix_(args: impl ArrayList) -> Result<Arrays> {
    let args = args.views();
    let ndim = args.len();
    let index = args.into_iter().enumerate().map(|(axis, new)| {
        if new.ndim() != 1 {
            return Err(Error::value("Cross index must be 1 dimensional"));
        }
        match new.dtype().kind() {
            Kind::Bool => along_axis(&calls::nonzero(&new)?[0], axis, ndim, -1),
            _ => along_axis(&new, axis, ndim, new.size() as isize),
        }
    });
    Ok(Arrays(index.collect::<engine::Result<_>>()?))
}

options! {
    /// Options of [`np::fill_diagonal`](crate::fill_diagonal).
    FillDiagonal from value(wrap: bool) {
        /// `wrap=`: whether the diagonal starts again below a matrix that has more rows than
        /// columns, with one row in between.
        wrap: flag;
    }
}

/// `np.fill_diagonal(a, val, wrap)`: writes values to the main diagonal: the elements whose indices
/// are all equal.
///
/// ```
/// # use rustynumpy as np;
/// let mut distances = np::ones((3, 3), ())?;
/// np::fill_diagonal(&mut distances, np::inf, ())?;
/// assert_eq!(distances.min(1)?, [1.0, 1.0, 1.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// If there are not enough values, they start again from the first one.
///
/// # Errors
/// If the array has fewer than two dimensions, or more than two that are not equal.
#[track_caller]
pub fn fill_diagonal(
    a: &mut (impl Writable + ?Sized),
    mut val: impl Value,
    options: impl Into<FillDiagonal>,
) -> Result<()> {
    let mut val = val.take_value();
    a.detach(&mut val)?;
    let mut a = a.target(true)?;
    let (end, step) = match *a.shape() {
        [] | [_] => return Err(Error::value("array must be at least 2-d"))?,
        // Without `wrap`, a tall matrix ends after the first square.
        [rows, columns] if options.into().wrap => (rows * columns, columns + 1),
        [rows, columns] => (rows.min(columns) * columns, columns + 1),
        [n, ..] => {
            check_equal(a.shape())?;
            let strides = (0..a.ndim() as u32).map(|axis| n.pow(axis));
            (a.size(), strides.sum())
        }
    };
    let places = crate::arange((0, end, step))?;
    Ok(calls::put(&mut a, &places, &val, ClipMode::Raise)?)
}

fn check_equal(shape: &[usize]) -> engine::Result<()> {
    match shape.windows(2).all(|pair| pair[0] == pair[1]) {
        true => Ok(()),
        false => Err(Error::value(
            "All dimensions of input must be of equal length",
        )),
    }
}

/// `np.diag_indices(n, ndim)`: the index that selects the main diagonal of an array with `ndim` axes of
/// the length `n`. The default (`()`) is a matrix.
///
/// ```
/// # use rustynumpy as np;
/// let mut a = np::zeros((3, 3), np::int64)?;
/// a.set(np::diag_indices(3, ())?, [1, 2, 3])?;
/// assert_eq!(a, [[1, 0, 0], [0, 2, 0], [0, 0, 3]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn diag_indices(n: impl Integer, ndim: impl IntoInteger) -> Result<Arrays> {
    let ndim = ndim.into_integer().unwrap_or(2).max(0);
    Ok(Arrays(vec![crate::arange(n.to_isize())?; ndim as usize]))
}

/// `np.diag_indices_from(arr)`: the index that selects the main diagonal of an array, see
/// [`np::diag_indices`](diag_indices).
///
/// # Errors
/// If the array has fewer than two dimensions, or they are not equal.
#[track_caller]
pub fn diag_indices_from(arr: impl ArrayLike) -> Result<Arrays> {
    let arr = arr.asarray();
    if arr.ndim() < 2 {
        return Err(Error::value("input array must be at least 2-d"))?;
    }
    check_equal(arr.shape())?;
    diag_indices(arr.shape()[0], arr.ndim())
}
