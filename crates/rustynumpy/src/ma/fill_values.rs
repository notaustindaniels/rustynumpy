//! Fill values: what stands for the masked elements when they are needed.

use super::{FillValue, MaskedArray, MaskedLike};
use crate::args::{Number, Operand};
use crate::error::Result;
use crate::types::{HasDType, integer_limits};
use crate::{Array, ArrayLike, ArrayView, ArrayViewMut, DType, Kind, Value, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;

// ---- Inside of the module

/// Whatever `of` returns for the dtype. If the dtype has fields, this is an element with that of
/// each field.
fn for_each_field(
    dtype: &DType,
    of: &dyn Fn(&DType) -> engine::Result<Array>,
) -> engine::Result<Array> {
    if let Some((base, _)) = dtype.subdtype() {
        return for_each_field(&base, of);
    }
    if dtype.names().is_none() {
        return of(dtype);
    }
    let mut element = Array::zeroed(&[], dtype)?;
    for field in dtype.fields() {
        let value = for_each_field(&field.dtype, of)?;
        element.field_mut(&field.name)?.assign(value)?;
    }
    Ok(element)
}

/// `default_fill_value(dtype)`: the value as Python has it, which is often of a larger dtype.
pub fn default(dtype: &DType) -> engine::Result<Array> {
    for_each_field(dtype, &|dtype| {
        Ok(match dtype.kind() {
            Kind::Bool => crate::array(true),
            Kind::SignedInteger => crate::array(999_999_i64),
            Kind::UnsignedInteger => crate::array(999_999_u64),
            Kind::Float => crate::array(1e20),
            Kind::Complex => crate::array(crate::math::c128::new(1e20, 0.0)),
            Kind::Bytes => crate::array("N/A").astype(DType::bytes(3))?,
            Kind::Datetime | Kind::Timedelta => crate::array("NaT").astype(dtype)?,
            Kind::Void => crate::array("???").astype(DType::bytes(3))?,
            _ => crate::array("N/A"),
        })
    })
}

/// `_check_fill_value(value, dtype)`: converts a value that somebody has given.
pub fn checked(value: &Operand<'_>, dtype: &DType) -> engine::Result<Array> {
    let given = match value {
        Operand::Number(number) => number.array(),
        array => array.operand().into_array(),
    };
    if dtype.names().is_some() {
        if given.dtype().names().is_some() {
            return Ok(given.astype(dtype)?);
        }
        let mut element = Array::zeroed(&[], dtype)?;
        fill_fields(element.elements_mut()?, &given.ravel()?)?;
        return Ok(element);
    }
    let is_text = |kind| matches!(kind, Kind::Str | Kind::String);
    if given.ndim() == 0
        && is_text(given.dtype().kind())
        && !is_text(dtype.kind())
        && !matches!(dtype.kind(), Kind::Bytes | Kind::Void)
    {
        return Err(Error::type_(format!(
            "Cannot set fill value of string with array of dtype {dtype}"
        )));
    }
    let converted = match value {
        Operand::Number(_) => {
            let mut element = Array::zeroed(&[], dtype)?;
            let result = calls::assign(&mut *element.elements_mut()?, value);
            result.map(|()| element)
        }
        _ => given.astype(dtype).map_err(engine::Error::from),
    };
    converted.map_err(|error| match error.kind() {
        engine::ErrorKind::Overflow | engine::ErrorKind::Value => Error::type_(format!(
            "Cannot convert fill_value {given} to dtype {dtype}"
        )),
        _ => error,
    })
}

/// `_recursive_set_fill_value`: gives one value to each field, and starts again if there are not
/// enough.
fn fill_fields(mut element: ArrayViewMut<'_>, values: &ArrayView<'_>) -> engine::Result<()> {
    if values.size() == 0 {
        return Ok(());
    }
    for (i, field) in element.dtype().fields().iter().enumerate() {
        let value = values.get(i % values.size())?;
        let mut part = element.field_mut(&field.name)?;
        match part.dtype().names() {
            Some(_) => fill_fields(part, &value.reshape(1)?)?,
            None => part.assign(value)?,
        }
    }
    Ok(())
}

/// A fill value as a masked array keeps it: only one.
pub fn single(value: &Operand<'_>, dtype: &DType) -> engine::Result<Array> {
    let value = checked(value, dtype)?;
    match value.ndim() {
        0 => Ok(value),
        _ => Err(Error::value(
            "a masked array has a single fill value; only `filled` accepts an array",
        )),
    }
}

/// The dtype of something, or the dtype that it is.
fn dtype_of(obj: &impl HasDType) -> engine::Result<DType> {
    DType::new(engine::dtype::result_type(&[obj.op_type()?])?)
}

// ---- The functions of NumPy

/// `np.ma.default_fill_value(obj)`: the fill value of a masked array that nobody has given another
/// one, for the dtype of an array, or for a dtype.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::ma::default_fill_value(np::float64)?, 1e20);
/// assert_eq!(np::ma::default_fill_value([1, 2, 3])?, 999_999);
/// assert_eq!(np::ma::default_fill_value("U5")?, "N/A");
/// # Ok::<(), np::Error>(())
/// ```
///
/// A string is the name of a dtype.
///
/// # Errors
/// If there is no such dtype.
#[track_caller]
pub fn default_fill_value(obj: impl HasDType) -> Result<Array> {
    Ok(default(&dtype_of(&obj)?)?)
}

/// `np.ma.minimum_fill_value(obj)`: the largest value of a dtype, which is never the minimum of an
/// array if it stands for the masked elements.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::ma::minimum_fill_value(np::int8)?, 127);
/// assert_eq!(np::ma::minimum_fill_value(np::float32)?, np::inf);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Strings have no largest value. They get the default fill value, for which `None` stands in
/// Python.
///
/// # Errors
/// If the dtype is `StringDType`.
#[track_caller]
pub fn minimum_fill_value(obj: impl HasDType) -> Result<Array> {
    Ok(extremum(&dtype_of(&obj)?, false)?)
}

/// `np.ma.maximum_fill_value(obj)`: the smallest value of a dtype, which is never the maximum of an
/// array if it stands for the masked elements.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::ma::maximum_fill_value(np::int8)?, -128);
/// assert_eq!(np::ma::maximum_fill_value(np::float32)?, -np::inf);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Strings get the default fill value, for which `None` stands in Python.
///
/// # Errors
/// If the dtype is `StringDType`.
#[track_caller]
pub fn maximum_fill_value(obj: impl HasDType) -> Result<Array> {
    Ok(extremum(&dtype_of(&obj)?, true)?)
}

/// `_extremum_fill_value`: the smallest value of a dtype, or the largest one.
pub fn extremum(dtype: &DType, smallest: bool) -> engine::Result<Array> {
    let infinity = if smallest {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    for_each_field(dtype, &|dtype| {
        let (min, max) = match dtype.kind() {
            Kind::Bool => (0, 1),
            Kind::SignedInteger | Kind::UnsignedInteger => integer_limits(dtype),
            Kind::Datetime | Kind::Timedelta => (i128::from(i64::MIN + 1), i64::MAX.into()),
            Kind::Float => return Ok(crate::array(infinity)),
            Kind::Complex => {
                return Ok(crate::array(crate::math::c128::new(infinity, infinity)));
            }
            Kind::Str | Kind::Bytes | Kind::Void => return default(dtype),
            _ => {
                let name = if smallest { "maximum" } else { "minimum" };
                return Err(Error::type_(format!(
                    "Unsuitable type {dtype} for calculating {name}."
                )));
            }
        };
        Ok(Number::Int(if smallest { min } else { max }).array())
    })
}

/// `np.ma.common_fill_value(a, b)`: the fill value of two arrays if they have the same one.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::ma::masked_equal([1, 2, 3], 3)?;
/// let b = np::ma::masked_equal([3, 4, 5], 3)?;
/// assert_eq!(np::ma::common_fill_value(&a, &b)?.unwrap(), 3);
/// assert!(np::ma::common_fill_value(&a, [1, 2])?.is_none());
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn common_fill_value(a: impl MaskedLike, b: impl MaskedLike) -> Result<Option<Array>> {
    let fill_value = |x: &super::Argument<'_>| match x.source() {
        Some(array) => array.fill(),
        None => default(&x.data().dtype()),
    };
    let (a, b) = (fill_value(&a.argument())?, fill_value(&b.argument())?);
    let is_same = calls::array_equal(&a.operand(), &b.operand()).unwrap_or(false);
    Ok(is_same.then_some(a))
}

/// `np.ma.set_fill_value(a, fill_value)`: see [`MaskedArray::set_fill_value`].
///
/// # Errors
/// If the value cannot be converted to the dtype of the array.
#[track_caller]
pub fn set_fill_value(a: &mut MaskedArray, fill_value: impl Value) -> Result<()> {
    a.set_fill_value(fill_value)
}

/// `np.ma.filled(a, fill_value)`: an ordinary array with a value in place of the masked elements,
/// which is the fill value of the array by default. See [`MaskedArray::filled`].
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::ma::filled([Some(1), None, Some(3)], -1)?, [1, -1, 3]);
/// assert_eq!(np::ma::filled([Some(1.0), None], ())?, [1.0, 1e20]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the value cannot be converted to the dtype of the array.
#[track_caller]
pub fn filled(a: impl MaskedLike, fill_value: impl FillValue) -> Result<Array> {
    Ok(a.argument().filled(fill_value.fill_value().as_ref())?)
}
