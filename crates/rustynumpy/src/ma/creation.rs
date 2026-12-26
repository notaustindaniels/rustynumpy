//! New masked arrays, and masks that follow from the elements.

use super::{Argument, IntoMaskedValue, MaskedArray, MaskedLike, fill_values, masks};
use crate::args::{Integer, IntoShape, Operand, options::options};
use crate::error::Result;
use crate::{
    Array, ArrayLike, FromBuffer, IntoDType, IntoRange, IsClose, Kind, Like, calls, dims_of,
};
use rustynumpy_core as engine;
use rustynumpy_core::{Error, ErrorKind};

options! {
    /// Options of [`np::ma::array`](array()). The mask can also be given directly.
    MaskOptions from number(mask) {
        /// `mask=`: which elements are masked, or a single `bool` for all of them.
        mask: number;
        /// `dtype=`: the dtype of the elements.
        dtype: dtype;
        /// `ndmin=`: how many dimensions there are at least. Axes of length 1 are added in front.
        ndmin: integer;
        /// `fill_value=`: what stands for the masked elements in
        /// [`filled`](MaskedArray::filled).
        fill_value: number;
        /// `keep_mask=`: whether elements that are masked already stay masked.
        keep_mask: value(bool) = true;
        /// `hard_mask=`: whether assignments leave masked elements as they are, see
        /// [`harden_mask`](MaskedArray::harden_mask).
        hard_mask: some(bool);
        /// `shrink=`: whether there is no mask at all if neither `mask` is given nor the one of the
        /// data is kept.
        shrink: value(bool) = true;
    }
}

/// `np.ma.array(data, mask, ...)`: a masked array.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::array([1, 2, 3], [false, true, false])?;
/// assert_eq!(m.sum(())?, 4);
///
/// let options = np::ma::MaskOptions::new().mask([0, 1, 0]).fill_value(-1);
/// assert_eq!(np::ma::array([1, 2, 3], options)?.filled(())?, [1, -1, 3]);
///
/// assert_eq!(np::ma::array([Some(1), None, Some(3)], ())?, m);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The first optional argument is the mask, as in `np.ma.masked_array`, which is the same function
/// here. If the data are masked already, that mask is kept, and the other one added to it.
///
/// # Errors
/// With a [`MaskError`](crate::ErrorKind::Mask) if the mask has another number of elements than the
/// data. If the elements or the fill value cannot be converted to the dtype.
#[track_caller]
pub fn array(data: impl MaskedLike, options: impl Into<MaskOptions>) -> Result<MaskedArray> {
    Ok(new(data.argument(), &options.into())?)
}

pub use self::array as masked_array;

/// `MaskedArray.__new__`
fn new(data: Argument<'_>, options: &MaskOptions) -> engine::Result<MaskedArray> {
    let source = data.source();
    let mut array = data.into_masked_array();
    if let Some(dtype) = options.dtype.get()? {
        array = array.astype(dtype)?;
    }
    if (array.ndim() as isize) < options.ndmin {
        let ndmin = options.ndmin as usize;
        array = array.both(|array| Ok(crate::creation::with_ndmin(array, ndmin)?.into_owned()))?;
    }
    let dtype = array.dtype();
    let mask = match &options.mask {
        Some(mask) => {
            let mask = masks::converted(&mask.asarray(), &masks::dtype_for(&dtype)?)?;
            let shape = dims_of(array.shape());
            let mask = match (mask.size(), array.size()) {
                _ if mask.shape() == array.shape() => mask,
                (1, _) => calls::broadcast_to(&mask.reshape(())?, &shape)?.into_owned(),
                (n, size) if n == size => mask.reshaped(&shape)?.into_owned(),
                (n, size) => {
                    return Err(Error::new(
                        ErrorKind::Mask,
                        format!(
                            "Mask and data not compatible: data size is {size}, mask size is {n}."
                        ),
                    ));
                }
            };
            match array.known_mask() {
                Some(known) if options.keep_mask => Some(masks::either(&mask, known)?),
                _ => Some(mask),
            }
        }
        None if options.keep_mask => array.known_mask().cloned(),
        None if options.shrink => None,
        None => Some(masks::nothing(&array.data().raw().shape, &dtype)?),
    };
    if let Some(value) = &options.fill_value {
        let value = fill_values::single(&value.operand(), &dtype)?;
        array = array.with_fill_value(Some(value));
    }
    let is_hard = options
        .hard_mask
        .unwrap_or_else(|| source.is_some_and(MaskedArray::hardmask));
    let mut array = array.with_mask(mask);
    match is_hard {
        true => array.harden_mask(),
        false => array.soften_mask(),
    }
    Ok(array)
}

/// `np.ma.asarray(a, dtype)`: a masked array with the same elements, which has a mask if they have
/// one.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::asarray([1, 2, 3], ())?;
/// assert_eq!(m.count(())?, 3);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be converted to the dtype.
#[doc(alias = "asanyarray")]
#[track_caller]
pub fn asarray(a: impl MaskedLike, dtype: impl IntoDType) -> Result<MaskedArray> {
    let array = a.argument().into_masked_array();
    match dtype.into_dtype()? {
        Some(dtype) => array.astype(dtype),
        None => Ok(array),
    }
}

/// `np.ma.masked_all(shape, dtype)`: an array all of whose elements are masked, to be filled later.
///
/// ```
/// # use rustynumpy as np;
/// let mut m = np::ma::masked_all(3, ())?;
/// m.set(1, 0.5)?;
/// assert_eq!(m, [None, Some(0.5), None]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory, a dimension is negative, or there is no such dtype.
#[track_caller]
pub fn masked_all(shape: impl IntoShape, dtype: impl IntoDType) -> Result<MaskedArray> {
    let data = crate::zeros(shape, dtype)?;
    array(data, true)
}

/// `np.ma.masked_all_like(arr)`: an array with the shape and dtype of another one, all of whose
/// elements are masked.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::ma::masked_all_like([1.0, 2.0])?, [None::<f64>, None]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn masked_all_like(arr: impl MaskedLike) -> Result<MaskedArray> {
    let mut result = empty_like(arr, ())?;
    result.soften_mask();
    result.set_mask(true)?;
    Ok(result)
}

macro_rules! new_arrays {
    ($($(#[$doc:meta])* $name:ident($($arg:ident: $Trait:ident),*);)*) => {$(
        $(#[$doc])*
        ///
        /// # Errors
        /// If there is not enough memory, a dimension is negative, or there is no such dtype.
        #[track_caller]
        pub fn $name($($arg: impl $Trait),*) -> Result<MaskedArray> {
            Ok(crate::$name($($arg),*)?.into())
        }
    )*};
}

new_arrays! {
    /// `np.ma.zeros(shape, dtype)`: a masked array of zeros, none of which is masked. The dtype is
    /// `np::float64` if it is `()`.
    zeros(shape: IntoShape, dtype: IntoDType);
    /// `np.ma.ones(shape, dtype)`: a masked array of ones, none of which is masked. The dtype is
    /// `np::float64` if it is `()`.
    ones(shape: IntoShape, dtype: IntoDType);
    /// `np.ma.empty(shape, dtype)`: a masked array whose elements will be written later. Here they
    /// are zeros. To see which are still missing, start with [`masked_all`].
    empty(shape: IntoShape, dtype: IntoDType);
    /// `np.ma.identity(n, dtype)`: a matrix with ones on the diagonal.
    identity(n: Integer, dtype: IntoDType);
    /// `np.ma.indices(dimensions, dtype)`: see [`np::indices`](crate::indices).
    indices(dimensions: IntoShape, dtype: IntoDType);
    /// `np.ma.arange(start, stop, step)`: see [`np::arange`](crate::arange()).
    arange(range: IntoRange);
}

/// `np.ma.frombuffer(buffer, dtype, count, offset)`: a copy of bytes as elements of an array, see
/// [`np::frombuffer`](crate::frombuffer).
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::ma::frombuffer(&[1, 0, 2, 0], "<u2")?, [1, 2]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the bytes are not enough, or no whole number of elements.
#[track_caller]
pub fn frombuffer(buffer: &[u8], options: impl Into<FromBuffer>) -> Result<MaskedArray> {
    Ok(crate::frombuffer(buffer, options)?.into())
}

/// `np.ma.fromfunction(function, shape, dtype)`: calls a function with an array of indices for each
/// dimension, see [`np::fromfunction`](crate::fromfunction).
///
/// ```
/// # use rustynumpy as np;
/// let upper = np::ma::fromfunction(
///     |[i, j]| np::ma::masked_where(i.greater(&j), i + j),
///     (2, 2),
///     np::int64,
/// )?;
/// assert_eq!(upper, [[Some(0), Some(1)], [None, Some(2)]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the shape does not have as many dimensions as the function has arguments, or the function
/// fails.
#[track_caller]
pub fn fromfunction<const N: usize, V: IntoMaskedValue>(
    function: impl FnOnce([Array; N]) -> V,
    shape: impl IntoShape,
    dtype: impl IntoDType,
) -> Result<MaskedArray> {
    let mut mask = None;
    let call = |indices: [Array; N]| -> Result<Array> {
        let result = function(indices).into_masked_value()?;
        mask = result.known_mask().cloned();
        Ok(result.data().clone())
    };
    let data = crate::fromfunction(call, shape, dtype)?;
    Ok(MaskedArray::from_parts(data, mask))
}

macro_rules! like {
    ($($(#[$doc:meta])* $name:ident;)*) => {$(
        $(#[$doc])*
        ///
        /// The mask is that of the other array, unless the new one gets another shape, and so is
        /// the fill value.
        ///
        /// # Errors
        /// If there is not enough memory, or there is no such dtype.
        #[track_caller]
        pub fn $name(a: impl MaskedLike, options: impl Into<Like>) -> Result<MaskedArray> {
            let a = a.argument().into_masked_array();
            let data = crate::$name(a.data(), options)?;
            let mask = match a.known_mask() {
                Some(mask) if data.shape() == a.shape() => {
                    Some(masks::converted(mask, &masks::dtype_for(&data.dtype())?)?)
                }
                _ => None,
            };
            Ok(a.derive(data, mask))
        }
    )*};
}

like! {
    /// `np.ma.zeros_like(a)`: a masked array of zeros with the shape and dtype of another one.
    zeros_like;
    /// `np.ma.ones_like(a)`: a masked array of ones with the shape and dtype of another one.
    ones_like;
    /// `np.ma.empty_like(a)`: a masked array with the shape and dtype of another one, whose elements
    /// will be written later. Here they are zeros.
    empty_like;
}

// ---- Masks that follow from the elements

/// `np.ma.masked_where(condition, a)`: masks the elements for which a condition is true, or itself
/// masked. Those that are masked already stay masked.
///
/// ```
/// # use rustynumpy as np;
/// let (time, speed) = (np::array([0, 1, 2, 3]), np::array([5.0, 6.0, 7.0, 8.0]));
/// let m = np::ma::masked_where(time.less(2), &speed)?;
/// assert_eq!(m, [None, None, Some(7.0), Some(8.0)]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the condition has another shape. (A single one counts for all elements.)
#[track_caller]
pub fn masked_where(condition: impl MaskedLike, a: impl MaskedLike) -> Result<MaskedArray> {
    let a = a.argument().into_masked_array();
    Ok(where_true(&condition.argument(), a)?)
}

fn where_true(condition: &Argument<'_>, a: MaskedArray) -> engine::Result<MaskedArray> {
    let everything = crate::array(true);
    let condition = condition.filled(Some(&everything.operand()))?;
    let (dtype, shape) = (a.dtype(), dims_of(a.shape()));
    if condition.ndim() > 0 && condition.shape() != a.shape() {
        return Err(Error::index(format!(
            "Inconsistent shape between the condition and the input (got {} and {})",
            calls::shape_text(&condition)
                .replace(',', ", ")
                .replace(", )", ",)"),
            calls::shape_text(a.data())
                .replace(',', ", ")
                .replace(", )", ",)"),
        )));
    }
    let condition = masks::converted(&condition, &masks::dtype_for(&dtype)?)?;
    let condition = calls::broadcast_to(&condition, &shape)?.into_owned();
    let known = a.known_mask().cloned();
    let mask = masks::union(Some(condition), known.clone())?;
    let mask = match mask {
        Some(mask) if masks::any(&mask)? => Some(mask),
        _ => known,
    };
    Ok(a.with_mask(mask))
}

macro_rules! masked_by_comparison {
    ($($(#[$doc:meta])* $name:ident = $compare:ident;)*) => {$(
        $(#[$doc])*
        ///
        /// # Errors
        /// If the elements cannot be compared with the value.
        #[track_caller]
        pub fn $name(x: impl MaskedLike, value: impl MaskedLike) -> Result<MaskedArray> {
            let x = x.argument().into_masked_array();
            let condition = super::$compare(&x, value)?;
            Ok(where_true(&condition.argument(), x)?)
        }
    )*};
}

masked_by_comparison! {
    /// `np.ma.masked_greater(x, value)`: masks the elements that are greater than a value.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::ma::masked_greater([0, 1, 2, 3], 2)?, [Some(0), Some(1), Some(2), None]);
    /// # Ok::<(), np::Error>(())
    /// ```
    masked_greater = greater;
    /// `np.ma.masked_greater_equal(x, value)`: masks the elements that are greater than a value, or
    /// equal to it.
    masked_greater_equal = greater_equal;
    /// `np.ma.masked_less(x, value)`: masks the elements that are less than a value.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::ma::masked_less([0, 1, 2, 3], 2)?, [None, None, Some(2), Some(3)]);
    /// # Ok::<(), np::Error>(())
    /// ```
    masked_less = less;
    /// `np.ma.masked_less_equal(x, value)`: masks the elements that are less than a value, or equal
    /// to it.
    masked_less_equal = less_equal;
    /// `np.ma.masked_not_equal(x, value)`: masks the elements that are not equal to a value.
    masked_not_equal = not_equal;
}

/// `np.ma.masked_equal(x, value)`: masks the elements that are equal to a value, which becomes the
/// fill value.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([3, -1, 5], -1)?;
/// assert_eq!(m, [Some(3), None, Some(5)]);
/// assert_eq!(m.filled(())?, [3, -1, 5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// For floats that are not exact there is [`masked_values`].
///
/// # Errors
/// If the elements cannot be compared with the value.
#[doc(alias = "masked_object")]
#[track_caller]
pub fn masked_equal(x: impl MaskedLike, value: impl MaskedLike) -> Result<MaskedArray> {
    let x = x.argument().into_masked_array();
    let value = value.argument();
    let condition = super::equal(&x, value.operand())?;
    let result = where_true(&condition.argument(), x)?;
    if value.data().ndim() > 0 {
        return Ok(result);
    }
    let fill_value = fill_values::checked(&value.operand(), &result.dtype())?;
    Ok(result.with_fill_value(Some(fill_value)))
}

/// `np.ma.masked_inside(x, v1, v2)`: masks the elements between two values, which may have any
/// order, and these values themselves.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_inside([0.31, 1.2, 0.01, 0.2, -0.4], -0.3, 0.3)?;
/// assert_eq!(m, [Some(0.31), Some(1.2), None, None, Some(-0.4)]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be compared with the values.
#[track_caller]
pub fn masked_inside(
    x: impl MaskedLike,
    v1: impl ArrayLike,
    v2: impl ArrayLike,
) -> Result<MaskedArray> {
    let x = x.argument().into_masked_array();
    let is_inside = is_between(&x, v1.operand(), v2.operand())?;
    masked_where(is_inside, x)
}

/// `np.ma.masked_outside(x, v1, v2)`: masks the elements that are not between two values, which may
/// have any order.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_outside([0.31, 1.2, 0.01, 0.2, -0.4], -0.3, 0.3)?;
/// assert_eq!(m, [None, None, Some(0.01), Some(0.2), None]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be compared with the values.
#[track_caller]
pub fn masked_outside(
    x: impl MaskedLike,
    v1: impl ArrayLike,
    v2: impl ArrayLike,
) -> Result<MaskedArray> {
    let x = x.argument().into_masked_array();
    let (low, high) = in_order(v1.operand(), v2.operand())?;
    let filled = x.filled(())?;
    let is_outside = crate::logical_or(crate::less(&filled, low)?, crate::greater(&filled, high)?)?;
    masked_where(is_outside, x)
}

fn in_order<'a>(v1: Operand<'a>, v2: Operand<'a>) -> engine::Result<(Operand<'a>, Operand<'a>)> {
    Ok(match crate::less(&v2, &v1)?.truth()? {
        true => (v2, v1),
        false => (v1, v2),
    })
}

fn is_between(x: &MaskedArray, v1: Operand<'_>, v2: Operand<'_>) -> engine::Result<crate::Array> {
    let (low, high) = in_order(v1, v2)?;
    let filled = x.filled(())?;
    Ok(crate::logical_and(
        crate::greater_equal(&filled, low)?,
        crate::less_equal(&filled, high)?,
    )?)
}

options! {
    /// Options of [`np::ma::masked_values`](masked_values). `rtol` can also be given directly.
    MaskedValues from value(rtol: f64) {
        /// `rtol=`: the largest difference, as a multiple of the value.
        rtol: into(f64) = 1e-5;
        /// `atol=`: the largest difference, which is added to that.
        atol: into(f64) = 1e-8;
        /// `shrink=`: whether there is no mask if nothing is masked.
        shrink: value(bool) = true;
    }
}

/// `np.ma.masked_values(x, value, rtol, atol)`: masks the elements that are almost equal to a value,
/// which becomes the fill value.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_values([1.0, 1.1, 2.0, 1.1000001], 1.1, ())?;
/// assert_eq!(m, [Some(1.0), None, Some(2.0), None]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Integers must be equal to it.
///
/// # Errors
/// If the elements cannot be compared with the value.
#[track_caller]
pub fn masked_values(
    x: impl MaskedLike,
    value: impl ArrayLike,
    options: impl Into<MaskedValues>,
) -> Result<MaskedArray> {
    let options = options.into();
    let value = value.operand();
    let x = x.argument().filled(Some(&value))?;
    let mask = match x.dtype().kind() {
        Kind::Float => {
            let limits = IsClose::new().rtol(options.rtol).atol(options.atol);
            crate::isclose(&x, &value, limits)?
        }
        _ => crate::equal(&x, &value)?,
    };
    let mut result = array(x, MaskOptions::new().mask(mask).fill_value(value))?;
    if options.shrink {
        result.shrink_mask()?;
    }
    Ok(result)
}

/// `np.ma.masked_invalid(a)`: masks the elements that are NaN or infinite.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_invalid([1.0, np::nan, 3.0, np::inf])?;
/// assert_eq!(m, [Some(1.0), None, Some(3.0), None]);
/// assert_eq!(m.mean(())?, 2.0);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements are no numbers.
#[track_caller]
pub fn masked_invalid(a: impl MaskedLike) -> Result<MaskedArray> {
    let a = a.argument().into_masked_array();
    let is_invalid = crate::logical_not(crate::isfinite(a.data())?)?;
    let result = masked_where(is_invalid, a)?;
    let mask = result.full_mask()?;
    Ok(result.with_mask(Some(mask)))
}

options! {
    /// Options of [`np::ma::fix_invalid`](fix_invalid). The mask can also be given directly.
    FixInvalid from number(mask) {
        /// `mask=`: elements to be masked in addition.
        mask: number;
        /// `fill_value=`: what replaces the invalid elements. This is the fill value of the array by
        /// default.
        fill_value: number;
    }
}

/// `np.ma.fix_invalid(a, mask, fill_value)`: masks the elements that are NaN or infinite, and
/// replaces their data by the fill value, so that they cannot do any harm.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::fix_invalid([1.0, np::nan], ())?;
/// assert_eq!(m, [Some(1.0), None]);
/// assert_eq!(m.data(), &[1.0, 1e20]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements are no numbers, or the fill value cannot be converted.
#[track_caller]
pub fn fix_invalid(a: impl MaskedLike, options: impl Into<FixInvalid>) -> Result<MaskedArray> {
    let options = options.into();
    let mask = MaskOptions {
        mask: options.mask,
        ..MaskOptions::new()
    };
    let mut a = array(a, mask)?;
    let is_invalid = crate::logical_not(crate::isfinite(a.data())?)?;
    if !is_invalid.any_true()? {
        return Ok(a);
    }
    match &options.fill_value {
        Some(value) => a.data_mut().set(&is_invalid, value.operand())?,
        None => {
            let value = a.fill()?;
            a.data_mut().set(&is_invalid, value)?;
        }
    }
    let mask = masks::either(&a.full_mask()?, &is_invalid)?;
    Ok(a.with_mask(Some(mask)))
}
