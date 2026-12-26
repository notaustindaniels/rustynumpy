//! Averages with weights.

use crate::args::{Reduce, accept, distinct_axes, options::options};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, Call, Kind, calls, ufunc};
use rustynumpy_core as engine;
use rustynumpy_core::{Error, ErrorKind};

options! {
    /// Options of [`np::average`](crate::average). An axis can also be given directly.
    Average from axes {
        /// `axis=`: the axes that disappear.
        axis: axes;
        /// `weights=`: how much each element counts. The shape is that of the array, or of the
        /// axes that disappear.
        weights: array;
        /// `keepdims=`: whether the axes stay, with length 1.
        keepdims: flag;
        /// An option of other reductions that was given, but does not exist here.
        refused: hidden(Option<&'static str>);
    }
}

impl From<Reduce> for Average {
    fn from(options: Reduce) -> Average {
        Average {
            refused: options.first_except(&["keepdims"]),
            axis: options.axis,
            keepdims: options.keepdims,
            ..Average::default()
        }
    }
}

/// `np.average(a, axis, weights)`: the average of all elements, or along axes, with weights.
///
/// ```
/// # use rustynumpy as np;
/// use np::Average;
/// let grades = np::array([[80, 90], [95, 85]]);
/// assert_eq!(np::average([1, 2, 6], Average::new().weights([2, 1, 1]))?, 2.5);
/// assert_eq!(np::average(&grades, Average::new().axis(1).weights([1, 4]))?, [88.0, 87.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Without weights, this is the same as [`np::mean`](crate::mean).
/// [`np::average_with_weights`](average_with_weights) returns the sum of the weights, too.
///
/// # Errors
/// If the shape of the weights does not fit, or their sum is zero.
#[track_caller]
pub fn average(a: impl ArrayLike, options: impl Into<Average>) -> Result<Array> {
    Ok(weighted(&a.asarray(), options.into())?.0)
}

/// `np.average(a, axis, weights, returned=True)`: the averages, and the sums of the weights that
/// they were divided by. Without weights, these are the numbers of elements.
///
/// ```
/// # use rustynumpy as np;
/// let weights = np::Average::new().weights([2, 1, 1]);
/// let (average, sum) = np::average_with_weights([1, 2, 6], weights)?;
/// assert_eq!((average, sum), (np::array(2.5), np::array(4.0)));
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the shape of the weights does not fit, or their sum is zero.
#[track_caller]
pub fn average_with_weights(
    a: impl ArrayLike,
    options: impl Into<Average>,
) -> Result<(Array, Array)> {
    let (average, sum) = weighted(&a.asarray(), options.into())?;
    let sum = calls::broadcast_to(&sum, &average.raw().shape)?.into_owned();
    Ok((average, sum))
}

/// The averages, and what they were divided by, whose shape may have to be broadcast.
fn weighted(a: &ArrayView<'_>, options: Average) -> engine::Result<(Array, Array)> {
    accept("average", options.refused)?;
    let axes = match options.axis.list() {
        Some(axes) => Some(distinct_axes(axes, a.ndim(), Some("axis"))?),
        None => None,
    };
    let reduce = Reduce {
        axis: options.axis,
        keepdims: options.keepdims,
        ..Reduce::default()
    };
    let Some(weights) = options.weights else {
        let mean = crate::mean(a, reduce)?;
        if mean.size() == 0 {
            return Err(Error::new(ErrorKind::ZeroDivision, "division by zero"));
        }
        let count = a.size() as f64 / mean.size() as f64;
        let count = crate::full((), count, mean.dtype())?;
        return Ok((mean, count));
    };
    let weights = fitting_weights(weights, a, axes.as_deref())?;
    let kind = a.dtype().kind();
    let dtype = match kind.is_integer() || kind == Kind::Bool {
        true => crate::result_type((a.dtype(), weights.dtype(), crate::float64))?,
        false => crate::result_type((a.dtype(), weights.dtype()))?,
    };
    let sum = crate::sum(&weights, reduce.clone().dtype(&dtype))?;
    if crate::equal(&sum, 0.0)?.any_true()? {
        return Err(Error::new(
            ErrorKind::ZeroDivision,
            "Weights sum to zero, can't be normalized",
        ));
    }
    let products = ufunc::MULTIPLY.call((a, &weights), Call::new().dtype(&dtype))?;
    let average = crate::divide(crate::sum(products, reduce)?, &sum)?;
    Ok((average, sum))
}

/// The weights in a shape that can be broadcast to that of the array (`_weights_are_valid`).
pub fn fitting_weights(
    weights: Array,
    a: &ArrayView<'_>,
    axes: Option<&[usize]>,
) -> engine::Result<Array> {
    let shape = a.shape();
    if weights.shape() == shape {
        return Ok(weights);
    }
    let Some(axes) = axes else {
        return Err(Error::type_(
            "Axis must be specified when shapes of a and weights differ.",
        ));
    };
    let lengths = axes.iter().map(|&axis| shape[axis]);
    if !weights.shape().iter().copied().eq(lengths) {
        return Err(Error::value(
            "Shape of weights must be consistent with shape of a along specified axis.",
        ));
    }
    let mut order: Vec<usize> = (0..axes.len()).collect();
    order.sort_by_key(|&i| axes[i]);
    let length_in = |(axis, &n): (usize, &usize)| if axes.contains(&axis) { n } else { 1 };
    let shape: Vec<usize> = shape.iter().enumerate().map(length_in).collect();
    Ok(weights.transpose(order)?.reshape(shape)?.into_owned())
}
