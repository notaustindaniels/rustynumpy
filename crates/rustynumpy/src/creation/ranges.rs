//! Numbers from a start to a stop (`numpy/_core/function_base.py`).

use super::with_ndmin;
use crate::args::{Number, Operand, Single, options::options};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, DType, calls, float64};
use rustynumpy_core as engine;
use std::ops::Range;

options! {
    /// Options of [`np::linspace`](crate::linspace) and [`np::geomspace`](crate::geomspace). The
    /// number of values can also be given directly.
    Linspace from integer(num) {
        /// `num=`: how many values there are.
        num: integer = 50;
        /// `endpoint=`: whether `stop` is the last value.
        endpoint: value(bool) = true;
        /// `dtype=`: the dtype of the result. By default these are floats.
        dtype: dtype;
        /// `axis=`: the axis of the result along which the values are, if `start` or `stop` are
        /// arrays. It is the first one by default.
        axis: axes;
    }
}

/// `np.linspace(start, stop, num, ...)`: numbers with the same distance from each other, from
/// `start` to `stop`. These are 50 numbers if no other number is given.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::linspace(0, 1, 5)?, [0.0, 0.25, 0.5, 0.75, 1.0]);
/// assert_eq!(np::linspace(0, 1, np::Linspace::new().num(2).endpoint(false))?, [0.0, 0.5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the number of values is negative, or the shapes of `start` and `stop` do not fit together.
#[track_caller]
pub fn linspace(
    start: impl ArrayLike,
    stop: impl ArrayLike,
    options: impl Into<Linspace>,
) -> Result<Array> {
    Ok(linspace_step(start, stop, options)?.0)
}

/// `np.linspace(start, stop, num, retstep=True)`: the same as [`np::linspace`](linspace), and the
/// distance between the numbers.
///
/// ```
/// # use rustynumpy as np;
/// let (t, dt) = np::linspace_step(0, 10, 101)?;
/// assert_eq!((t.size(), dt.item::<f64>()?), (101, 0.1));
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the number of values is negative, or the shapes of `start` and `stop` do not fit together.
#[track_caller]
pub fn linspace_step(
    start: impl ArrayLike,
    stop: impl ArrayLike,
    options: impl Into<Linspace>,
) -> Result<(Array, Array)> {
    let options = options.into();
    let (num, endpoint) = (options.num, options.endpoint);
    if num < 0 {
        return Err(engine::Error::value(format!(
            "Number of samples, {num}, must be non-negative."
        )))?;
    }
    // Numbers have no influence on the dtype of the other one.
    let float = calls::result_type(&[
        start.operand(),
        stop.operand(),
        Operand::Number(Number::Float(0.0)),
    ])?;
    let (start, stop) = (start.asarray(), stop.asarray());
    let dtype = options.dtype.get()?.cloned().unwrap_or(float.clone());
    let delta = crate::ufunc::SUBTRACT.call((&stop, &start), crate::Call::new().dtype(&float))?;
    let mut shape = vec![1; delta.ndim() + 1];
    shape[0] = -1;
    let numbers = calls::arange(0.0, num as f64, 1.0, &float)?;
    let mut y = numbers.reshaped(&shape)?.into_owned();
    let intervals = if endpoint { num - 1 } else { num };
    let step = if intervals > 0 {
        // Not a number, which would adapt to the dtype.
        let step = &delta / intervals;
        if crate::equal(&step, 0)?.any_true()? {
            // So small that it is rounded to 0.
            y = crate::multiply(y / intervals, &delta)?;
        } else {
            y = crate::multiply(y, &step)?;
        }
        step
    } else {
        y = crate::multiply(y, &delta)?;
        crate::array(f64::NAN)
    };
    y = crate::add(y, &start)?;
    if endpoint && num > 1 {
        y.set(-1, &stop)?;
    }
    if let Some(axis) = options.axis.one(None)?.filter(|&axis| axis != 0) {
        y = crate::moveaxis(y, 0, axis)?.into_owned();
    }
    if dtype.kind().is_integer() {
        y = crate::floor(y)?;
    }
    Ok((with_dtype(y, &dtype)?, step))
}

/// `y.astype(dtype, copy=False)`
fn with_dtype(y: Array, dtype: &DType) -> engine::Result<Array> {
    match *dtype == y.dtype() {
        true => Ok(y),
        false => y.cast_to(dtype.engine()),
    }
}

options! {
    /// Options of [`np::logspace`](crate::logspace). The number of values can also be given
    /// directly.
    Logspace from integer(num) {
        /// `num=`: how many values there are.
        num: integer = 50;
        /// `endpoint=`: whether `base ** stop` is the last value.
        endpoint: value(bool) = true;
        /// `base=`: whose powers these are, 10 by default. This can also be an array.
        base: number;
        /// `dtype=`: the dtype of the result. By default these are floats.
        dtype: dtype;
        /// `axis=`: the axis of the result along which the values are, if `start`, `stop` or
        /// `base` are arrays. It is the first one by default.
        axis: axes;
    }
}

/// `np.logspace(start, stop, num, ...)`: numbers from `base ** start` to `base ** stop`, each of
/// which is the one before it times the same factor. These are 50 numbers if no other number is
/// given, and the base is 10.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::logspace(0, 3, 4)?, [1.0, 10.0, 100.0, 1000.0]);
/// assert_eq!(np::logspace(0, 3, np::Logspace::new().num(4).base(2))?, [1.0, 2.0, 4.0, 8.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`np::geomspace`](geomspace) takes the first and the last number instead of the exponents.
///
/// # Errors
/// If the number of values is negative, or the shapes of `start`, `stop` and `base` do not fit
/// together.
#[track_caller]
pub fn logspace(
    start: impl ArrayLike,
    stop: impl ArrayLike,
    options: impl Into<Logspace>,
) -> Result<Array> {
    let options = options.into();
    let base = options.base.unwrap_or(Single::Number(Number::Float(10.0)));
    let exponents = Linspace {
        num: options.num,
        endpoint: options.endpoint,
        axis: options.axis,
        ..Linspace::default()
    };
    let y = match base.asarray() {
        bases if bases.ndim() > 0 => {
            // The base may have an influence on how the axis is interpreted.
            let (start, stop) = (start.asarray(), stop.asarray());
            let ndim = calls::broadcast_shape(&[&start, &stop, &bases])?.len();
            let axis = exponents.axis.one(Some(0))?.unwrap_or(0);
            let bases = crate::expand_dims(with_ndmin(&bases, ndim)?, axis)?;
            let (start, stop) = (with_ndmin(&start, ndim)?, with_ndmin(&stop, ndim)?);
            crate::power(bases, linspace(start, stop, exponents)?)?
        }
        _ => crate::power(&base, linspace(start, stop, exponents)?)?,
    };
    match options.dtype.get()? {
        Some(dtype) => Ok(with_dtype(y, dtype)?),
        None => Ok(y),
    }
}

/// `np.geomspace(start, stop, num, ...)`: numbers from `start` to `stop`, each of which is the one
/// before it times the same factor. These are 50 numbers if no other number is given.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::geomspace(1, 1000, 4)?, [1.0, 10.0, 100.0, 1000.0]);
/// assert_eq!(np::geomspace(-100, -1, 3)?, [-100.0, -10.0, -1.0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The options are those of [`np::linspace`](linspace).
///
/// # Errors
/// If `start` or `stop` is 0, the number of values is negative, or the shapes of `start` and `stop`
/// do not fit together.
#[track_caller]
pub fn geomspace(
    start: impl ArrayLike,
    stop: impl ArrayLike,
    options: impl Into<Linspace>,
) -> Result<Array> {
    let (start, stop, mut options) = (start.asarray(), stop.asarray(), options.into());
    if crate::equal(&start, 0)?.any_true()? || crate::equal(&stop, 0)?.any_true()? {
        return Err(engine::Error::value(
            "Geometric sequence cannot include zero",
        ))?;
    }
    let given = options.dtype.get()?;
    let common = calls::result_type(&[
        start.operand(),
        stop.operand(),
        Operand::Number(Number::Float(0.0)),
        Operand::View(Array::zeroed(&[], given.unwrap_or(&float64))?.0),
    ])?;
    let dtype = given.unwrap_or(&common).clone();
    // The logarithms are those of positive real numbers: everything is rotated so that `start`
    // is one, and back at the end.
    let start = start.cast_to(common.engine())?;
    let sign = crate::sign(&start)?;
    let start = crate::divide(start, &sign)?;
    let stop = crate::divide(stop.cast_to(common.engine())?, &sign)?;
    let (num, axis) = (options.num, options.axis.one(Some(0))?.unwrap_or(0));
    options.axis = Default::default();
    options.dtype = Default::default();
    let exponents = linspace(crate::log10(&start)?, crate::log10(&stop)?, options.clone())?;
    let mut result = with_dtype(crate::power(10.0, exponents)?, &common)?;
    // These could be a bit off, since `10 ** log10(x)` is not always `x`.
    if num > 0 {
        result.set(0, &start)?;
        if num > 1 && options.endpoint {
            result.set(-1, &stop)?;
        }
    }
    let mut result = crate::multiply(result, &sign)?;
    if axis != 0 {
        result = crate::moveaxis(result, 0, axis)?.into_owned();
    }
    Ok(with_dtype(result, &dtype)?)
}

/// The start, stop or step of [`np::arange`](arange): a number, or an array without dimensions,
/// such as the result of [`a.max(())`](crate::ArrayView::max) or
/// [`np::datetime64`](crate::datetime64).
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a number for `arange`",
    label = "expected an integer, a float, or an array without dimensions"
)]
pub trait RangeItem {
    #[doc(hidden)]
    fn into_operand(self) -> Operand<'static>;
}

/// What [`np::arange`](arange) goes over: `stop`, `start..stop`, `(start, stop)`, or
/// `(start, stop, step)`.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a range for `arange`",
    label = "expected `stop`, `start..stop`, `(start, stop)`, or `(start, stop, step)`"
)]
pub trait IntoRange {
    /// Start, stop and step.
    #[doc(hidden)]
    fn into_range(self) -> [Option<Operand<'static>>; 3];
}

macro_rules! range_items {
    ($($t:ty)*) => {$(
        impl RangeItem for $t {
            fn into_operand(self) -> Operand<'static> {
                match self.operand() {
                    Operand::Number(number) => Operand::Number(number),
                    _ => unreachable!("numbers are numbers"),
                }
            }
        }
        range_items!(@range $t);
    )*};
    (@range $t:ty) => {
        impl IntoRange for $t {
            fn into_range(self) -> [Option<Operand<'static>>; 3] {
                [None, Some(self.into_operand()), None]
            }
        }
    };
}
range_items!(i8 i16 i32 i64 isize u8 u16 u32 u64 usize f32 f64 crate::float16);

macro_rules! range_arrays {
    ($($t:ty)*) => {$(
        impl RangeItem for $t {
            fn into_operand(self) -> Operand<'static> {
                Operand::View(ArrayView::to_owned(&self).into())
            }
        }
        range_items!(@range $t);
    )*};
}
range_arrays!(Array &Array ArrayView<'_> &ArrayView<'_>);

impl<T: RangeItem> IntoRange for Range<T> {
    fn into_range(self) -> [Option<Operand<'static>>; 3] {
        (self.start, self.end).into_range()
    }
}

impl<A: RangeItem, B: RangeItem> IntoRange for (A, B) {
    fn into_range(self) -> [Option<Operand<'static>>; 3] {
        [
            Some(self.0.into_operand()),
            Some(self.1.into_operand()),
            None,
        ]
    }
}

impl<A: RangeItem, B: RangeItem, C: RangeItem> IntoRange for (A, B, C) {
    fn into_range(self) -> [Option<Operand<'static>>; 3] {
        let step = Some(self.2.into_operand());
        [
            Some(self.0.into_operand()),
            Some(self.1.into_operand()),
            step,
        ]
    }
}

/// `np.arange(start, stop, step)`: numbers with the same distance from each other, up to but
/// not including `stop`.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::arange(4)?, [0, 1, 2, 3]);
/// assert_eq!(np::arange(2..5)?, [2, 3, 4]);
/// assert_eq!(np::arange((10, 0, -3))?, [10, 7, 4, 1]);
/// assert_eq!(np::arange((0, 1, 0.25))?, [0.0, 0.25, 0.5, 0.75]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Integers have the dtype `np::int64`, whatever their Rust types are. With floats, the length
/// can be unexpected because of rounding; [`np::linspace`](crate::linspace) is better there.
///
/// It also makes lists of dates:
///
/// ```
/// # use rustynumpy as np;
/// let month = np::arange((np::datetime64("2024-02", "D")?, np::datetime64("2024-03", "D")?))?;
/// assert_eq!(month.shape(), [29]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If `step` is 0, or the array is too large.
#[track_caller]
pub fn arange(range: impl IntoRange) -> Result<Array> {
    Ok(arange_of(range.into_range())?)
}

pub(crate) fn arange_of(
    [start, stop, step]: [Option<Operand<'static>>; 3],
) -> engine::Result<Array> {
    let is_time = |operand: &Operand<'_>| match operand {
        Operand::View(array) => array.raw().dtype.datetime_meta().is_some(),
        _ => false,
    };
    if [&start, &stop, &step].into_iter().flatten().any(is_time) {
        let [start, stop, step] = [start, stop, step].map(|part| part.map(Operand::into_view));
        let stop = stop.expect("only the others can be left out");
        return calls::date_range(start.as_ref(), &stop, step.as_ref());
    }
    let number = |operand, default| match operand {
        None => Ok(Number::Int(default)),
        Some(operand) => number_of(operand),
    };
    let numbers = [number(start, 0)?, number(stop, 0)?, number(step, 1)?];
    let [start, stop, step] = numbers.map(Number::to_f64);
    if let [Number::Int(start), Number::Int(_), Number::Int(step)] = numbers {
        let start = i64::try_from(start);
        let step = i64::try_from(step);
        if let (Ok(first), Ok(step)) = (start, step) {
            // The length is found with floats, like in NumPy; the numbers are exact.
            let len = range_length(numbers[0].to_f64(), stop, step as f64)?;
            let number = |i: isize| first.wrapping_add((i as i64).wrapping_mul(step));
            return Array::of_values((0..len as isize).map(number));
        }
    }
    calls::arange(start, stop, step, &float64)
}

/// The value of an array without dimensions.
fn number_of(operand: Operand<'_>) -> engine::Result<Number> {
    let array = match operand {
        Operand::Number(number) => return Ok(number),
        operand => operand.into_view(),
    };
    if array.ndim() > 0 {
        return Err(engine::Error::type_(
            "only 0-dimensional arrays can be converted to Python scalars",
        ));
    }
    Ok(match array.dtype().kind().is_integer() {
        true => Number::Int(match array.only_item::<i64>() {
            Ok(number) => number.into(),
            Err(_) => array.only_item::<u64>()?.into(),
        }),
        false => Number::Float(array.only_item()?),
    })
}

/// The number of elements from `start` to `stop` (`_arange_safe_ceil_to_intp`).
fn range_length(start: f64, stop: f64, step: f64) -> engine::Result<usize> {
    if step == 0.0 {
        return Err(engine::Error::zero_division("division by zero"));
    }
    let distance = stop - start;
    let quotient = distance / step;
    let is_underflow = quotient == 0.0 && distance != 0.0;
    engine::creation::range_length(quotient, is_underflow).map_err(|error| match error.kind() {
        engine::ErrorKind::Overflow => engine::Error::value("Maximum allowed size exceeded"),
        _ => error,
    })
}
