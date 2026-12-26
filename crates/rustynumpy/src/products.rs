//! Products of vectors and matrices, and convolutions (`numpy/_core/numeric.py`,
//! `numpy/lib/_shape_base_impl.py`).

use crate::args::options::{options, unexpected};
use crate::args::{Axes, Ellipsis, Integer, IntoAxes, Reduce, distinct_axes};
use crate::error::Result;
use crate::ufunc::MULTIPLY;
use crate::{Array, ArrayLike, ArrayView, Kind, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::dims::normalize_axis;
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

/// `np.kron(a, b)`: the Kronecker product: `b` times each element of `a`, as blocks of a larger
/// matrix.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::kron([1, 10], [1, 2, 3])?, [1, 2, 3, 10, 20, 30]);
/// assert_eq!(
///     np::kron(np::identity(2, np::int64)?, [[1, 2]])?,
///     [[1, 2, 0, 0], [0, 0, 1, 2]]
/// );
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be multiplied, or the result would be too large.
#[track_caller]
pub fn kron(a: impl ArrayLike, b: impl ArrayLike) -> Result<Array> {
    let (a, b) = (a.asarray(), b.asarray());
    if b.ndim() == 0 {
        return crate::multiply(&a, &b);
    }
    let ndim = a.ndim().max(b.ndim());
    let padded = |array: &ArrayView<'_>| {
        let mut shape = vec![1; ndim - array.ndim()];
        shape.extend(array.shape());
        shape
    };
    let (a_shape, b_shape) = (padded(&a), padded(&b));
    // Each axis of `a` comes directly before that of `b`, and both become one.
    let a = a.reshape(a_shape.iter().flat_map(|&n| [n, 1]).collect::<Vec<_>>())?;
    let b = b.reshape(b_shape.iter().flat_map(|&n| [1, n]).collect::<Vec<_>>())?;
    let shape: Vec<usize> = a_shape.iter().zip(&b_shape).map(|(m, n)| m * n).collect();
    Ok(crate::multiply(a, b)?.reshape(shape)?.into_owned())
}

options! {
    /// Options of [`np::cross`](crate::cross).
    Cross {
        /// `axisa=`: the axis of `a` with the elements of the vectors, which is the last one by
        /// default.
        axisa: integer = -1;
        /// `axisb=`: the same for `b`.
        axisb: integer = -1;
        /// `axisc=`: the same for the result.
        axisc: integer = -1;
        /// `axis=`: the axis of the vectors in all of them, instead of the other three.
        axis: some_integer;
    }
}

/// `np.cross(a, b, ...)`: the cross product of vectors with three elements, which is perpendicular to
/// both of them.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::cross([1, 2, 3], [4, 5, 6], ())?, [-3, 6, -3]);
///
/// // The vectors are in the columns.
/// let a = np::array([[1, 0], [0, 1], [0, 0]]);
/// let c = np::cross(&a, [[0], [0], [1]], np::Cross::new().axis(0))?;
/// assert_eq!(c, [[0, 1], [-1, 0], [0, 0]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there are no such axes, their length is not 3, or the other axes do not fit together.
#[track_caller]
pub fn cross(a: impl ArrayLike, b: impl ArrayLike, options: impl Into<Cross>) -> Result<Array> {
    Ok(cross_product(a.asarray(), b.asarray(), options.into())?)
}

fn cross_product(a: ArrayView<'_>, b: ArrayView<'_>, options: Cross) -> engine::Result<Array> {
    let Cross {
        axisa,
        axisb,
        axisc,
        axis,
    } = options;
    if a.ndim() == 0 || b.ndim() == 0 {
        return Err(Error::value("At least one array has zero dimension"));
    }
    let find_axis = |given: isize, ndim, name: &'static str| {
        let given = axis.unwrap_or(given);
        normalize_axis(given, ndim)
            .map_err(|_| Error::axis_with_prefix(given, ndim, Some(name.into())))
    };
    let axisa = find_axis(axisa, a.ndim(), "axisa")?;
    let axisb = find_axis(axisb, b.ndim(), "axisb")?;
    let (a, b) = (
        crate::moveaxis(a, axisa, -1)?,
        crate::moveaxis(b, axisb, -1)?,
    );
    let (m, n) = (a.shape()[a.ndim() - 1], b.shape()[b.ndim() - 1]);
    if m != 3 || n != 3 {
        return Err(Error::value(format!(
            "Both input arrays must be (arrays of) 3-dimensional vectors, but they are {m} and {n} \
             dimensional instead."
        )));
    }
    let ndim = a.ndim().max(b.ndim());
    let axisc = find_axis(axisc, ndim, "axisc")?;
    // This error says more than that of the product.
    calls::broadcast_shape(&[&a.get((Ellipsis, 0))?, &b.get((Ellipsis, 0))?])?;
    let part = |i: usize, j: usize| -> Result<Array> {
        crate::multiply(a.get((Ellipsis, i))?, b.get((Ellipsis, j))?)
    };
    let difference = |i, j| crate::subtract(part(i, j)?, part(j, i)?);
    let elements = [difference(1, 2)?, difference(2, 0)?, difference(0, 1)?];
    Ok(crate::stack(elements, axisc)?)
}

/// Which axes [`np::tensordot`](tensordot) sums over: a number of axes, or a list for each of the two
/// arrays.
#[derive(Clone, Debug)]
pub struct Tensordot(TensordotAxes);

#[derive(Clone, Debug)]
enum TensordotAxes {
    /// So many at the end of the first array, and at the beginning of the second one.
    Number(isize),
    These(Axes, Axes),
}

/// Two axes.
impl From<()> for Tensordot {
    fn from((): ()) -> Tensordot {
        Tensordot(TensordotAxes::Number(2))
    }
}

impl<I: Integer> From<I> for Tensordot {
    fn from(number: I) -> Tensordot {
        Tensordot(TensordotAxes::Number(number.to_isize()))
    }
}

impl<A: IntoAxes, B: IntoAxes> From<(A, B)> for Tensordot {
    fn from((a, b): (A, B)) -> Tensordot {
        Tensordot(TensordotAxes::These(a.into_axes(), b.into_axes()))
    }
}

impl<A: IntoAxes> From<[A; 2]> for Tensordot {
    fn from([a, b]: [A; 2]) -> Tensordot {
        Tensordot::from((a, b))
    }
}

/// `np.tensordot(a, b, axes)`: the sums of the products over some axes of both arrays.
///
/// `axes` is a pair: the axes of `a`, and those of `b` in the same order. The result has the other
/// axes, first those of `a`. If it is a number, the last axes of `a` meet the first ones of `b`. `()`
/// is 2.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::ones((3, 4, 5), ())?;
/// let b = np::ones((4, 3, 2), ())?;
/// let c = np::tensordot(&a, &b, ([1, 0], [0, 1]))?;
/// assert_eq!(c.shape(), [5, 2]);
/// assert_eq!(c.at::<f64>((0, 0))?, 12.0);
///
/// // The product of matrices, and the product of each element with each other.
/// assert_eq!(np::tensordot([[1, 2]], [[3], [4]], 1)?, [[11]]);
/// assert_eq!(np::tensordot([1, 2], [3, 4], 0)?, [[3, 4], [6, 8]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`np::einsum`](crate::einsum) is often easier to read.
///
/// # Errors
/// If the lengths of the axes differ, or there are no such axes.
#[track_caller]
pub fn tensordot(
    a: impl ArrayLike,
    b: impl ArrayLike,
    axes: impl Into<Tensordot>,
) -> Result<Array> {
    let (a, b) = (a.asarray(), b.asarray());
    let (axes_a, axes_b) = match axes.into().0 {
        TensordotAxes::Number(n) => {
            // One axis too many is an error, no matter how many there are.
            let n = n.clamp(0, 1 + a.ndim().max(b.ndim()) as isize);
            ((-n..0).collect(), (0..n).collect())
        }
        TensordotAxes::These(a, b) => {
            let list = |axes: Axes| axes.list().unwrap_or_default().to_vec();
            (list(a), list(b))
        }
    };
    let (sum_a, rest_a) = summed_axes(&a, axes_a)?;
    let (sum_b, rest_b) = summed_axes(&b, axes_b)?;
    let lengths = |array: &ArrayView<'_>, axes: &[usize]| -> Vec<usize> {
        axes.iter().map(|&axis| array.shape()[axis]).collect()
    };
    let summed = lengths(&a, &sum_a);
    if summed != lengths(&b, &sum_b) {
        return Err(Error::value("shape-mismatch for sum"))?;
    }
    let summed: usize = summed.iter().product();
    let (shape_a, shape_b) = (lengths(&a, &rest_a), lengths(&b, &rest_b));
    let rows: usize = shape_a.iter().product();
    let columns: usize = shape_b.iter().product();
    let left = a.transpose([rest_a, sum_a].concat())?;
    let right = b.transpose([sum_b, rest_b].concat())?;
    let product = calls::dot(
        &left.reshape((rows, summed))?,
        &right.reshape((summed, columns))?,
    )?;
    Ok(product.reshape([shape_a, shape_b].concat())?.into_owned())
}

/// The axes to sum over, and the others.
fn summed_axes(
    array: &ArrayView<'_>,
    axes: Vec<isize>,
) -> engine::Result<(Vec<usize>, Vec<usize>)> {
    let axes = distinct_axes(&axes, array.ndim(), None).map_err(|error| match error.kind() {
        engine::ErrorKind::Value => Error::value("duplicate axes are not allowed in tensordot"),
        _ => error,
    })?;
    let others = (0..array.ndim()).filter(|axis| !axes.contains(axis));
    let others = others.collect();
    Ok((axes, others))
}

options! {
    /// Options of [`np::trace`](crate::trace) and [`np::linalg::trace`](crate::linalg::trace). The
    /// offset can also be given directly.
    Trace from integer(offset) {
        /// `offset=`: which diagonal. Positive numbers are above the main one.
        offset: integer;
        /// `axis1=`: the axis of the rows of the matrices, 0 by default.
        axis1: some_integer;
        /// `axis2=`: the axis of the columns of the matrices, 1 by default.
        axis2: some_integer;
        /// `dtype=`: what to calculate with.
        dtype: dtype;
    }
}

impl Trace {
    fn along(self, a: &ArrayView<'_>, axis1: isize, axis2: isize) -> engine::Result<Array> {
        let diagonals = calls::diagonal(a, self.offset, axis1, axis2)?;
        let options = Reduce {
            dtype: self.dtype,
            ..Reduce::new().axis(-1)
        };
        Ok(diagonals.sum(options)?)
    }

    /// `np.linalg.trace`, which has no options for the axes.
    pub(crate) fn of_last_axes(self, a: &ArrayView<'_>) -> engine::Result<Array> {
        for (name, axis) in [("axis1", self.axis1), ("axis2", self.axis2)] {
            if axis.is_some() {
                return Err(unexpected("trace", name));
            }
        }
        self.along(a, -2, -1)
    }
}

/// `np.trace(a, offset, axis1, axis2, dtype)`: the sum of the elements on a diagonal of a matrix, or
/// of each matrix in an array.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::trace([[1, 2], [3, 4]], ())?, 5);
/// assert_eq!(np::trace([[1, 2], [3, 4]], 1)?, 2);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array has fewer than two dimensions, or there are no such axes.
#[track_caller]
pub fn trace(a: impl ArrayLike, options: impl Into<Trace>) -> Result<Array> {
    let options = options.into();
    let (axis1, axis2) = (options.axis1.unwrap_or(0), options.axis2.unwrap_or(1));
    Ok(options.along(&a.asarray(), axis1, axis2)?)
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
    pub fn trace(&self, options: impl Into<Trace>) -> Result<Array> {
        trace(self, options)
    }
}
