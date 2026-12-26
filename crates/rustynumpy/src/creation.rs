//! New arrays.

use crate::args::{IntoShape, Number, Operand, options::options};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, DType, IntoDType, Value, calls, dtype, float64};
use rustynumpy_core as engine;
use std::ops::Range;

/// `np.zeros(shape, dtype)`: an array of zeros. The dtype is `np::float64` if it is `()`.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::zeros((2, 2), ())?, [[0.0, 0.0], [0.0, 0.0]]);
/// assert_eq!(np::zeros(3, np::int64)?.dtype(), np::int64);
/// # Ok::<(), np::Error>(())
/// ```
///
/// This is also the replacement of `np.empty`, since Rust programs must not see memory that
/// nobody has initialised. For large arrays there is no difference in speed: the operating
/// system fills the memory with zeros anyway.
///
/// # Errors
/// If there is not enough memory, a dimension is negative, or there is no such dtype.
#[doc(alias = "empty")]
#[track_caller]
pub fn zeros(shape: impl IntoShape, dtype: impl IntoDType) -> Result<Array> {
    let dtype = dtype.into_dtype()?.unwrap_or(float64);
    Ok(Array::zeroed(&shape.into_shape().0, &dtype)?)
}

/// `np.ones(shape, dtype)`: an array of ones. The dtype is `np::float64` if it is `()`.
///
/// # Errors
/// If there is not enough memory, a dimension is negative, or there is no such dtype.
#[track_caller]
pub fn ones(shape: impl IntoShape, dtype: impl IntoDType) -> Result<Array> {
    let dtype = dtype.into_dtype()?.unwrap_or(float64);
    Ok(filled(shape, &dtype, &Operand::Number(Number::Int(1)))?)
}

/// `np.full(shape, value, dtype)`: an array with the same value everywhere, or with those of an
/// array that is broadcast to the shape. The dtype is that of the value if it is `()`.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::full((2, 2), 0.5, ())?, [[0.5, 0.5], [0.5, 0.5]]);
/// assert_eq!(np::full((2, 2), [1, 2], ())?, [[1, 2], [1, 2]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory, a dimension is negative, or the value does not fit the shape
/// or dtype.
#[track_caller]
pub fn full(shape: impl IntoShape, value: impl Value, dtype: impl IntoDType) -> Result<Array> {
    let value = value.value();
    let dtype = match dtype.into_dtype()? {
        Some(dtype) => dtype,
        None => match &value {
            Operand::Number(number) => number.array().dtype(),
            Operand::Borrowed(array) => array.dtype(),
            Operand::Owned(array) | Operand::View(array) => array.dtype(),
        },
    };
    Ok(filled(shape, &dtype, &value)?)
}

fn filled(shape: impl IntoShape, dtype: &DType, value: &Operand<'_>) -> engine::Result<Array> {
    let mut array = Array::zeroed(&shape.into_shape().0, dtype)?;
    calls::assign(&mut *array.elements_mut()?, value)?;
    Ok(array)
}

options! {
    /// Options of [`np::eye`](crate::eye). The number of columns can also be given directly.
    Eye from integer(columns) {
        /// `M=`: the number of columns, if it is not that of the rows.
        columns: some_integer;
        /// `k=`: which diagonal consists of ones. Positive numbers are above the main one.
        k: integer;
        /// `dtype=`: `np::float64` by default.
        dtype: dtype;
    }
}

/// `np.eye(n, M, k, dtype)`: a matrix with ones on a diagonal, and zeros elsewhere.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::eye(2, ())?, [[1.0, 0.0], [0.0, 1.0]]);
/// assert_eq!(np::eye(2, 3)?, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
/// assert_eq!(np::eye(2, np::Eye::new().k(-1).dtype("i8"))?, [[0, 0], [1, 0]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory, or a dimension is negative.
#[track_caller]
pub fn eye(n: impl crate::Integer, options: impl Into<Eye>) -> Result<Array> {
    let options = options.into();
    let (rows, k) = (n.to_isize(), options.k);
    let columns = options.columns.unwrap_or(rows);
    let mut array = Array::zeroed(&[rows, columns], options.dtype.get()?.unwrap_or(&float64))?;
    if -rows < k && k < columns {
        array.view_mut()?.into_diagonal(k)?.fill(1)?;
    }
    Ok(array)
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

fn arange_of([start, stop, step]: [Option<Operand<'static>>; 3]) -> engine::Result<Array> {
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
    let float = |number| match number {
        Number::Int(number) => number as f64,
        Number::Float(number) => number,
        Number::Complex(number) => number.re,
    };
    let [start, stop, step] = numbers.map(float);
    if let [Number::Int(start), Number::Int(_), Number::Int(step)] = numbers {
        let start = i64::try_from(start);
        let step = i64::try_from(step);
        if let (Ok(first), Ok(step)) = (start, step) {
            // The length is found with floats, like in NumPy; the numbers are exact.
            let len = range_length(float(numbers[0]), stop, step as f64)?;
            let numbers = (0..len as i64).map(|i| first.wrapping_add(i.wrapping_mul(step)));
            return Ok(Array::of_vec(numbers.collect()));
        }
    }
    calls::arange(start, stop, step, &dtype::float64)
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
