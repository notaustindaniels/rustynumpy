//! Integers from a range, for `Generator.integers` and `RandomState.randint`
//! (`random/_bounded_integers.pyx.in`).

use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyInt;
use rustynumpy_core::args::{Casting, Order};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::create;
use rustynumpy_core::dtype::{DType, can_cast_dtypes};
use rustynumpy_core::element::Element;
use rustynumpy_random::dist::{self, BoundedBuffer, BoundedInt};

use super::arrays::{any, any_true, product_is_zero};
use super::common::{broadcast_shapes, new_output};
use super::convert::{self, Walk, elements};
use super::source::Source;
use crate::runtime::{Object, OrRaise};
use crate::{array, coerce, scalars};

/// A type of integers to draw.
trait Integer: BoundedInt + Element + Copy {
    const NAME: &'static str;
    const MIN: i128;
    const MAX: i128;
    /// The larger type for the upper limit (only for types of up to 32 bits).
    const UP: DType;
    /// The lowest bits.
    fn wrap(value: i128) -> Self;
    /// This number, or the one before it.
    fn limit(self, before: bool) -> Self;
}

macro_rules! integers {
    ($($t:ident $name:literal $up:ident),*) => {$(
        impl Integer for $t {
            const NAME: &'static str = $name;
            const MIN: i128 = $t::MIN as i128;
            const MAX: i128 = $t::MAX as i128;
            const UP: DType = DType::$up;
            #[inline]
            fn wrap(value: i128) -> $t {
                value as $t
            }
            #[inline]
            fn limit(self, before: bool) -> $t {
                self.wrapping_sub(before.into())
            }
        }
    )*};
}
integers!(
    i8 "int8" U16, i16 "int16" U32, i32 "int32" U64, i64 "int64" I64,
    u8 "uint8" U16, u16 "uint16" U32, u32 "uint32" U64, u64 "uint64" U64
);

impl Integer for bool {
    const NAME: &'static str = "bool";
    const MIN: i128 = 0;
    const MAX: i128 = 1;
    const UP: DType = DType::U8;
    #[inline]
    fn wrap(value: i128) -> bool {
        value & 1 != 0
    }
    #[inline]
    fn limit(self, before: bool) -> bool {
        self ^ before
    }
}

/// The arguments besides the dtype.
pub struct Range<'a, 'py> {
    pub low: &'a Object<'py>,
    pub high: &'a Object<'py>,
    pub size: Option<&'a Object<'py>>,
    /// The method of `RandomState`.
    pub masked: bool,
    /// Can the results be `high`?
    pub closed: bool,
}

impl<'py> Range<'_, 'py> {
    /// Integers of a dtype, or `None` if it is not one of the nine that are possible.
    pub fn draw(&self, source: &Source, dtype: &DType) -> PyResult<Option<Object<'py>>> {
        macro_rules! one_of {
            ($($t:ident)*) => {
                $(if dtype.is_equivalent(&<$t as Element>::DTYPE) {
                    return self.typed::<$t>(source).map(Some);
                })*
            };
        }
        one_of!(i64 i32 i16 i8 u64 u32 u16 u8 bool);
        Ok(None)
    }

    fn typed<T: Integer>(&self, source: &Source) -> PyResult<Object<'py>> {
        let py = self.low.py();
        if let Some(size) = self.size
            && product_is_zero(size)?
        {
            return Ok(new_output::<T>(py, &convert::shape(size)?)?.0);
        }
        let (low_int, high_int) = (small(self.low), small(self.high));
        let (low, high) = match (low_int, high_int) {
            (Some(low), Some(high)) => (low, high),
            _ => {
                let low = coerce::to_array(self.low, None)?;
                let high = coerce::to_array(self.high, None)?;
                if low.ndim() != 0 || high.ndim() != 0 {
                    return match size_of::<T>() {
                        8 => self.broadcast_64::<T>(source, low, high),
                        _ => self.broadcast::<T>(source, low, high),
                    };
                }
                (whole(py, low)?, whole(py, high)?)
            }
        };
        let high = if self.closed { high } else { high.saturating_sub(1) };
        if low < T::MIN {
            return Err(out_of_bounds::<T>("low"));
        }
        if high > T::MAX {
            return Err(out_of_bounds::<T>("high"));
        }
        if low > high {
            return Err(self.empty_range(low != 0));
        }
        let (low, high) = (T::wrap(low), T::wrap(high));
        let Some(size) = self.size else {
            let mut value = [low];
            source.draw(py, |bits| dist::bounded_fill(bits, low, high, self.masked, &mut value))?;
            return scalar(py, value[0]);
        };
        let (result, target) = new_output::<T>(py, &convert::shape(size)?)?;
        // SAFETY: a new array.
        let out = unsafe { target.slice() };
        source.draw(py, |bits| dist::bounded_fill(bits, low, high, self.masked, out))?;
        Ok(result)
    }

    /// `format_bounds_error`. If `low` is 0, that is most likely its default.
    fn empty_range(&self, low: bool) -> PyErr {
        PyValueError::new_err(match (low, self.closed) {
            (false, true) => "high < 0",
            (false, false) => "high <= 0",
            (true, true) => "low > high",
            (true, false) => "low >= high",
        })
    }

    /// Arrays of limits for types of up to 32 bits: comparisons with a larger type are exact.
    fn broadcast<T: Integer>(
        &self,
        source: &Source,
        low: NdArray,
        high: NdArray,
    ) -> PyResult<Object<'py>> {
        let py = self.low.py();
        let outside = |array: &NdArray, name, limit: i128, dtype: &DType| -> PyResult<bool> {
            if can_cast_dtypes(array.dtype(), &T::DTYPE, Casting::Safe) {
                return Ok(false);
            }
            let limit = NdArray::from_elem(limit as i64).astype(dtype).or_raise()?;
            any(py, name, array, &limit)
        };
        if outside(&low, "less", T::MIN, &T::DTYPE)? {
            return Err(out_of_bounds::<T>("low"));
        }
        let above = if self.closed { "greater" } else { "greater_equal" };
        // Only a closed range reaches `high`.
        let too_high = if self.closed { "greater_equal" } else { "greater" };
        if outside(&high, too_high, T::MAX + 1, &T::UP)? {
            return Err(out_of_bounds::<T>("high"));
        }
        if any(py, above, &low, &high)? {
            return Err(self.empty_range(any_true(&low)?));
        }
        let low = convert::cast(&low, &DType::I64, Casting::Unsafe)?;
        let high = convert::cast(&high, &DType::I64, Casting::Unsafe)?;
        // SAFETY: elements of aligned arrays of `int64`.
        self.fill(source, &low, &high, !self.closed, |at, open| unsafe {
            T::wrap(at.cast::<i64>().read().limit(open) as i128)
        })
    }

    /// Arrays of limits for the largest types. What cannot be cast goes through integers of any
    /// size.
    fn broadcast_64<T: Integer>(
        &self,
        source: &Source,
        low: NdArray,
        high: NdArray,
    ) -> PyResult<Object<'py>> {
        let py = self.low.py();
        let mut open = !self.closed;
        let safe = |array: &NdArray| can_cast_dtypes(array.dtype(), &T::DTYPE, Casting::Safe);
        let low = if safe(&low) {
            convert::cast(&low, &T::DTYPE, Casting::Safe)?
        } else {
            convert_all::<T>(py, &low, |value| match value < T::MIN || value > T::MAX {
                true => Err(out_of_bounds::<T>("low")),
                false => Ok(value),
            })?
        };
        let high = if safe(&high) {
            convert::cast(&high, &T::DTYPE, Casting::Safe)?
        } else {
            let made = convert_all::<T>(py, &high, |value| {
                let value = value.saturating_sub(open.into());
                if value > T::MAX {
                    return Err(out_of_bounds::<T>("high"));
                }
                if value < T::MIN {
                    return Err(self.empty_range(any_true(&low)?));
                }
                Ok(value)
            })?;
            open = false;
            made
        };
        if any(py, if open { "greater_equal" } else { "greater" }, &low, &high)? {
            return Err(self.empty_range(any_true(&low)?));
        }
        // SAFETY: elements of aligned arrays of `T`.
        self.fill(source, &low, &high, open, |at, open| unsafe {
            at.cast::<T>().read().limit(open)
        })
    }

    /// One integer for each pair of limits. `limit` reads an element, or the number before it.
    fn fill<T: Integer>(
        &self,
        source: &Source,
        low: &NdArray,
        high: &NdArray,
        open: bool,
        limit: impl Fn(*mut u8, bool) -> T,
    ) -> PyResult<Object<'py>> {
        let py = self.low.py();
        let shape = match self.size {
            Some(size) => convert::shape(size)?,
            None => broadcast_shapes(&[low.shape(), high.shape()])?,
        };
        let (result, target) = new_output::<T>(py, &shape)?;
        // Unlike other methods this one does not mind if there are more limits than results.
        let shape = broadcast_shapes(&[low.shape(), high.shape(), &shape])?;
        let mut walk = Walk::new(&shape, [low, high]);
        // SAFETY: a new array.
        let out = unsafe { target.slice() };
        source.draw(py, |bits| {
            let mut buffer = BoundedBuffer::new();
            for value in out {
                let Some([low, high]) = walk.next() else { break };
                let (low, high) = (limit(low, false), limit(high, open));
                *value = dist::bounded(bits, &mut buffer, low, high, self.masked);
            }
        })?;
        Ok(result)
    }
}

fn out_of_bounds<T: Integer>(what: &str) -> PyErr {
    PyValueError::new_err(format!("{what} is out of bounds for {}", T::NAME))
}

/// `np.T(value)`
fn scalar<T: Integer>(py: Python<'_>, value: T) -> PyResult<Object<'_>> {
    scalars::from_array0d(&array::new(py, NdArray::from_elem(value))?)
}

/// The value of an `int`, the way most limits are given. `None` for other objects and large
/// numbers.
fn small(object: &Object<'_>) -> Option<i128> {
    if !object.is_exact_instance_of::<PyInt>() {
        return None;
    }
    object.extract::<i64>().ok().map(i128::from)
}

/// `int(array)` for an array without dimensions. Numbers too large for the result become the
/// largest, which is out of bounds for every type.
fn whole(py: Python<'_>, array: NdArray) -> PyResult<i128> {
    let num = array.dtype().num();
    if num.is_float() {
        let array = convert::cast(&array, &DType::F64, Casting::Unsafe)?;
        return truncate(elements::<f64>(&array).next().unwrap_or_default());
    }
    saturate(&int(&array::new(py, array)?)?)
}

/// `int(object)`
fn int<'py>(object: &Object<'py>) -> PyResult<Object<'py>> {
    object.py().get_type::<PyInt>().call1((object,))
}

fn saturate(value: &Object<'_>) -> PyResult<i128> {
    match value.extract::<i128>() {
        Ok(value) => Ok(value),
        Err(_) if value.lt(0)? => Ok(i128::MIN),
        Err(_) => Ok(i128::MAX),
    }
}

fn truncate(value: f64) -> PyResult<i128> {
    if value.is_nan() {
        return Err(PyValueError::new_err("cannot convert float NaN to integer"));
    }
    if value.is_infinite() {
        return Err(PyOverflowError::new_err("cannot convert float infinity to integer"));
    }
    Ok(value as i128)
}

/// An array of `T` with `convert(int(x))` for each `x`.
///
/// The results are written one after the other to an array in the order in which the given one is
/// stored, although they are read in C order. NumPy mixes up the limits for arrays in Fortran order
/// that way, and existing programs get their numbers from that.
fn convert_all<T: Integer>(
    py: Python<'_>,
    array: &NdArray,
    convert: impl Fn(i128) -> PyResult<i128>,
) -> PyResult<NdArray> {
    let opts = create::LikeOpts { order: Order::K, dtype: Some(T::DTYPE), ..Default::default() };
    let made = create::empty_like_with(array, &opts).or_raise()?;
    let num = array.dtype().num();
    let mut values = Vec::with_capacity(array.size());
    if num.is_float() {
        for value in elements::<f64>(&convert::cast(array, &DType::F64, Casting::Unsafe)?) {
            values.push(T::wrap(convert(truncate(value)?)?));
        }
    } else if num.is_signed() {
        for value in elements::<i64>(&convert::cast(array, &DType::I64, Casting::Unsafe)?) {
            values.push(T::wrap(convert(value.into())?));
        }
    } else if num.is_unsigned() || num.is_bool() {
        for value in elements::<u64>(&convert::cast(array, &DType::U64, Casting::Unsafe)?) {
            values.push(T::wrap(convert(value.into())?));
        }
    } else {
        let flat = array::new(py, array.reshape(-1).or_raise()?)?;
        for i in 0..array.size() {
            let item = flat.get_item(i)?;
            let item = match array::is_array(&item) {
                // What stands for a scalar.
                true => item.call_method0(intern!(py, "item"))?,
                false => item,
            };
            values.push(T::wrap(convert(saturate(&int(&item)?)?)?));
        }
    }
    let to = made.data_ptr().cast::<T>();
    for (i, value) in values.into_iter().enumerate() {
        // SAFETY: the new array has as many elements, without gaps.
        unsafe { to.add(i).write(value) };
    }
    Ok(made)
}
