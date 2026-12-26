//! New arrays (`numpy/_core/numeric.py`, `numpy/_core/function_base.py`).

mod conversions;
mod ranges;

pub use conversions::*;
pub use ranges::*;

pub(crate) use conversions::with_ndmin;

use crate::args::{Integer, IntoShape, IntoValue, Number, Operand, Order, Shape, options::options};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, DType, IntoDType, Value, calls, float64};
use rustynumpy_core as engine;

/// `np.zeros(shape, dtype)`: an array of zeros. The dtype is `np::float64` if it is `()`.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::zeros((2, 2), ())?, [[0.0, 0.0], [0.0, 0.0]]);
/// assert_eq!(np::zeros(3, np::int64)?.dtype(), np::int64);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory, a dimension is negative, or there is no such dtype.
#[track_caller]
pub fn zeros(shape: impl IntoShape, dtype: impl IntoDType) -> Result<Array> {
    let dtype = dtype.into_dtype()?.unwrap_or(float64);
    Ok(Array::zeroed(&shape.into_shape().0, &dtype)?)
}

/// `np.empty(shape, dtype)`: an array whose elements will be written later. Here they are zeros,
/// since Rust programs must not see memory that nobody has initialised.
///
/// For large arrays there is no difference in speed: the operating system fills the memory with
/// zeros anyway.
///
/// ```
/// # use rustynumpy as np;
/// let mut squares = np::empty(4, np::int64)?;
/// for i in 0..4 {
///     squares.set(i, i * i)?;
/// }
/// assert_eq!(squares, [0, 1, 4, 9]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory, a dimension is negative, or there is no such dtype.
#[track_caller]
pub fn empty(shape: impl IntoShape, dtype: impl IntoDType) -> Result<Array> {
    zeros(shape, dtype)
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
    /// Options of [`np::zeros_like`](crate::zeros_like), [`np::ones_like`](crate::ones_like),
    /// [`np::full_like`](crate::full_like) and [`np::empty_like`](crate::empty_like). The dtype
    /// can also be given directly.
    Like from dtype {
        /// `dtype=`: the dtype, if it is not that of the array.
        dtype: dtype;
        /// `order=`: the order of the elements in memory. By default it is that of the array.
        order: value(Order) = Order::K;
        /// `shape=`: the shape, if it is not that of the array.
        shape: some_into(NewShape);
    }
}

/// The shape for the option of the same name.
#[derive(Clone, Debug)]
pub struct NewShape(pub(crate) Shape);

impl<S: IntoShape> From<S> for NewShape {
    fn from(shape: S) -> NewShape {
        NewShape(shape.into_shape())
    }
}

/// `np.zeros_like(a, ...)`: an array of zeros with the shape and dtype of another one.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1.5, 2.5]]);
/// assert_eq!(np::zeros_like(&a, ())?, [[0.0, 0.0]]);
/// assert_eq!(np::zeros_like(&a, np::int64)?.dtype(), np::int64);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn zeros_like(a: impl ArrayLike, options: impl Into<Like>) -> Result<Array> {
    Ok(like(&a.asarray(), &options.into())?)
}

/// `np.empty_like(a, ...)`: an array with the shape and dtype of another one, whose elements will be
/// written later. Until then they are zeros, as for [`np::empty`](empty).
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn empty_like(a: impl ArrayLike, options: impl Into<Like>) -> Result<Array> {
    zeros_like(a, options)
}

/// `np.ones_like(a, ...)`: an array of ones with the shape and dtype of another one.
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn ones_like(a: impl ArrayLike, options: impl Into<Like>) -> Result<Array> {
    full_like(a, 1, options)
}

/// `np.full_like(a, fill_value, ...)`: an array with the same value everywhere, and the shape and
/// dtype of another one.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::full_like([1, 2, 3], 7, ())?, [7, 7, 7]);
/// assert_eq!(np::full_like([1, 2, 3], 0.5, np::float64)?, [0.5, 0.5, 0.5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The value is converted to the dtype, even if something gets lost: with `0.5`, an array of
/// integers is full of zeros.
///
/// # Errors
/// If there is not enough memory, or the value does not fit the shape or dtype.
#[track_caller]
pub fn full_like(
    a: impl ArrayLike,
    fill_value: impl Value,
    options: impl Into<Like>,
) -> Result<Array> {
    let mut array = like(&a.asarray(), &options.into())?;
    array.fill(fill_value)?;
    Ok(array)
}

fn like(a: &ArrayView<'_>, options: &Like) -> engine::Result<Array> {
    let dtype = options.dtype.get()?.cloned().unwrap_or(a.dtype());
    match &options.shape {
        Some(NewShape(shape)) => {
            let order = match options.order {
                Order::F => engine::Order::F,
                Order::A | Order::K if a.is_f_contiguous() && !a.is_c_contiguous() => {
                    engine::Order::F
                }
                _ => engine::Order::C,
            };
            Array::zeroed_in(&shape.0, &dtype, order)
        }
        None => a.zeroed_as(&dtype, options.order.engine()),
    }
}

/// `np.identity(n, dtype)`: a square matrix with ones on the diagonal, and zeros elsewhere. The dtype
/// is `np::float64` if it is `()`.
///
/// # Errors
/// If there is not enough memory, or `n` is negative.
#[track_caller]
pub fn identity(n: impl Integer, dtype: impl IntoDType) -> Result<Array> {
    eye(n, Eye::new().dtype(dtype.into_dtype()?.unwrap_or(float64)))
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
pub fn eye(n: impl Integer, options: impl Into<Eye>) -> Result<Array> {
    let options = options.into();
    let (rows, k) = (n.to_isize(), options.k);
    let columns = options.columns.unwrap_or(rows);
    let mut array = Array::zeroed(&[rows, columns], options.dtype.get()?.unwrap_or(&float64))?;
    if -rows < k && k < columns {
        array.view_mut()?.into_diagonal(k)?.fill(1)?;
    }
    Ok(array)
}

/// `np.fromfunction(function, shape, dtype)`: calls a function once with the indices of all
/// elements, an array for each axis, and returns its result.
///
/// ```
/// # use rustynumpy as np;
/// let table = np::fromfunction(|[i, j]| (i + 1) * (j + 1), (2, 3), ())?;
/// assert_eq!(table, [[1, 2, 3], [2, 4, 6]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The function can also return a `Result`. The dtype is that of the indices: `np::float64` if it
/// is `()`.
///
/// # Errors
/// If the shape does not have as many dimensions as the function has arguments, or the function
/// fails.
#[track_caller]
pub fn fromfunction<const N: usize, V: IntoValue>(
    function: impl FnOnce([Array; N]) -> V,
    shape: impl IntoShape,
    dtype: impl IntoDType,
) -> Result<Array> {
    let shape = shape.into_shape().0;
    if shape.len() != N {
        return Err(engine::Error::type_(format!(
            "the function takes {N} arrays, but the shape has {} dimensions",
            shape.len()
        )))?;
    }
    let dtype = dtype.into_dtype()?.unwrap_or(float64);
    let mut result = function(crate::indices(&shape[..], dtype)?.unpack()?).into_value()?;
    Ok(result.take_value().into_view().into_owned())
}

/// `np.fromiter(iter, dtype)`: an array of everything that an iterator returns.
///
/// ```
/// # use rustynumpy as np;
/// let roots = np::fromiter((1..=3).map(|i| f64::from(i).sqrt()), np::float32)?;
/// assert_eq!(roots, np::sqrt([1.0f32, 2.0, 3.0])?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The values are converted to the dtype, which is `np::float64` if it is `()`. To keep their Rust
/// type, use `iter.collect::<np::Array>()`. There is no `count`, since iterators have the method
/// [`take`](Iterator::take).
///
/// # Errors
/// If a value cannot be converted, or the dtype is one of strings without a size.
#[track_caller]
pub fn fromiter(
    iter: impl IntoIterator<Item = impl Value>,
    dtype: impl IntoDType,
) -> Result<Array> {
    let dtype = dtype.into_dtype()?.unwrap_or(float64);
    if dtype.engine().is_unsized() {
        return Err(engine::Error::value(
            "Must specify length when using variable-size data-type.",
        ))?;
    }
    let iter = iter.into_iter();
    let mut room = iter.size_hint().0;
    let mut array = Array::zeroed(&[room.to_isize()], &dtype)?;
    let mut len = 0;
    for value in iter {
        if len == room {
            room = 2 * room + 16;
            let mut larger = Array::zeroed(&[room.to_isize()], &dtype)?;
            larger.set(..len, &array)?;
            array = larger;
        }
        array.set(len, value)?;
        len += 1;
    }
    match len == room {
        true => Ok(array),
        false => array.get(..len)?.copy(),
    }
}
