//! Random integers between two bounds: `_bounded_integers.pyx`.

use super::draw::{empty, given, incompatible_size};
use super::state::{Source, session};
use super::{Checked, OrRaiseRandom, any_of, dtype_of, is_empty_size, np};
use crate::array::ctors::{as_array_of, changed_by_finalize, ensure_array, new_like};
use crate::array::element::for_each;
use crate::prelude::*;
use crate::scalar;
use pyo3::exceptions::PyValueError;
use rustynumpy_core::Element;
use rustynumpy_core::dtype::can_cast_types;
use rustynumpy_core::index::broadcast;
use rustynumpy_core::random_kernels::CBitGen;
use rustynumpy_core::random_kernels::bounded::{
    BitBuffer, BoundedInt, check_integer_bounds, empty_interval_error, random_bounded,
    random_bounded_fill, to_i128,
};
use rustynumpy_core::raw::StridedLoop;

/// How `Generator.integers` differs from `RandomState.randint`.
#[derive(Clone, Copy)]
pub struct Method {
    /// Rejection sampling with a mask instead of Lemire's algorithm.
    pub use_masked: bool,
    /// Whether the upper bound is among the results.
    pub closed: bool,
}

/// Types that random integers can have.
trait RandomInt: BoundedInt + Element {
    /// The type in which NumPy compares upper bounds with the first number that is too large.
    /// Bounds of 64 bits are compared as Python integers instead.
    type Limit: RandomInt;

    /// The low bits of a word.
    fn from_word(word: u64) -> Self;
}

macro_rules! random_int {
    ($($t:ty: $limit:ty,)*) => {$(
        impl RandomInt for $t {
            type Limit = $limit;

            fn from_word(word: u64) -> $t {
                word as $t
            }
        }
    )*};
}
random_int! {
    i8: u16, u8: u16,
    i16: u32, u16: u32,
    i32: u64, u32: u64,
    i64: u64, u64: u64,
}

impl RandomInt for bool {
    type Limit = u8;

    fn from_word(word: u64) -> bool {
        word & 1 != 0
    }
}

/// Whether there are random integers of this type.
pub fn is_supported(dtype: &DType) -> bool {
    let num = dtype.num();
    (num.is_integer() || num.is_bool()) && dtype.is_native()
}

/// Draws integers from `low` up to `high`, of a supported dtype.
pub fn integers<'py>(
    source: &impl Source<Rng = CBitGen>,
    dtype: &DType,
    low: &Obj<'py>,
    high: &Obj<'py>,
    size: Option<&Obj<'py>>,
    method: Method,
) -> PyResult<Obj<'py>> {
    let num = dtype.num();
    let draw = match (num.is_bool(), num.is_signed(), num.itemsize()) {
        (true, ..) => rand::<bool, _>,
        (_, true, 1) => rand::<i8, _>,
        (_, true, 2) => rand::<i16, _>,
        (_, true, 4) => rand::<i32, _>,
        (_, true, _) => rand::<i64, _>,
        (_, _, 1) => rand::<u8, _>,
        (_, _, 2) => rand::<u16, _>,
        (_, _, 4) => rand::<u32, _>,
        _ => rand::<u64, _>,
    };
    draw(source, low, high, given(size), method)
}

/// `_rand_int32` and so on.
fn rand<'py, T: RandomInt, S: Source<Rng = CBitGen>>(
    source: &S,
    low: &Obj<'py>,
    high: &Obj<'py>,
    size: Option<&Obj<'py>>,
    method: Method,
) -> PyResult<Obj<'py>> {
    let py = low.py();
    let Method { use_masked, closed } = method;
    if let Some(size) = size
        && is_empty_size(size)?
    {
        return Ok(empty(size, &dtype_of::<T>())?.into_any());
    }

    // Plain integers would become arrays without dimensions.
    let to_array = |bound: &Obj<'py>| {
        // SAFETY: a plain C API call on a live object.
        if unsafe { ffi::PyLong_CheckExact(bound.as_ptr()) } != 0 {
            Ok(None)
        } else {
            ensure_array(bound).map(Some)
        }
    };
    let low_array = to_array(low)?;
    let high_array = to_array(high)?;
    let is_scalar = |array: &Option<Arr<'py>>| array.as_ref().is_none_or(|array| array.ndim() == 0);
    if !(is_scalar(&low_array) && is_scalar(&high_array)) {
        let low = low_array.map_or_else(|| ensure_array(low), Ok)?;
        let high = high_array.map_or_else(|| ensure_array(high), Ok)?;
        return rand_broadcast::<T, S>(source, low, high, size, method);
    }

    let low = to_integer(low_array.as_ref().map_or(low, |array| array.as_any()))?;
    let high = to_integer(high_array.as_ref().map_or(high, |array| array.as_any()))?;
    let (low, high) = check_integer_bounds::<T>(low, high, closed).or_raise()?;
    let Some(size) = size else {
        let mut value = [low];
        session(py, source, false, |rng| {
            random_bounded_fill(rng, low, high, use_masked, &mut value);
        })?;
        return Ok(scalar::new_scalar(py, value[0]));
    };
    let result = empty(size, &dtype_of::<T>())?;
    // SAFETY: a new contiguous array of this type, which nobody else has. Every
    // bit pattern but those of booleans is valid, and these are overwritten
    // without a look at them.
    let values = unsafe { elements_mut::<T>(&result) };
    session(py, source, true, |rng| {
        random_bounded_fill(rng, low, high, use_masked, values);
    })?;
    Ok(result.into_any())
}

/// The elements of a new array.
///
/// # Safety
/// The array must be contiguous and have the type `T`, and there must be no
/// other reference to its data.
#[allow(clippy::mut_from_ref)]
unsafe fn elements_mut<'a, T>(array: &'a Arr<'_>) -> &'a mut [T] {
    // SAFETY: guaranteed by the caller.
    unsafe { std::slice::from_raw_parts_mut(array.data().cast(), array.size()) }
}

/// `int(obj)`. Numbers beyond the range of `i128` become its limits.
pub fn to_integer(obj: &Obj<'_>) -> PyResult<i128> {
    let py = obj.py();
    let mut overflow = 0;
    // SAFETY: plain C API calls on live objects.
    let (int, value) = unsafe {
        let int = Bound::from_owned_ptr_or_err(py, ffi::PyNumber_Long(obj.as_ptr()))?;
        let value = ffi::PyLong_AsLongLongAndOverflow(int.as_ptr(), &mut overflow);
        (int, value)
    };
    if overflow == 0 {
        return Ok(value.into());
    }
    let limit = if overflow > 0 { i128::MAX } else { i128::MIN };
    Ok(int.extract().unwrap_or(limit))
}

/// The bounds are arrays: `_rand_int32_broadcast` and so on.
fn rand_broadcast<'py, T: RandomInt, S: Source<Rng = CBitGen>>(
    source: &S,
    low: Arr<'py>,
    high: Arr<'py>,
    size: Option<&Obj<'py>>,
    method: Method,
) -> PyResult<Obj<'py>> {
    let py = low.py();
    let Method { use_masked, closed } = method;
    let dtype = dtype_of::<T>();
    let (min, max) = (to_i128(T::MIN), to_i128(T::MAX));
    let out_of_bounds =
        |bound| PyValueError::new_err(format!("{bound} is out of bounds for {}", T::NAME));
    let no_values = |low: &Arr<'py>| -> PyResult<PyErr> {
        let any_low = np(py)?.call_method1("any", (low,))?.is_truthy()?;
        Ok(super::random_error(empty_interval_error(closed, !any_low)))
    };
    let is_in_range = |array: &Arr<'py>| can_cast_types(array.dtype(), &dtype, Casting::Safe);
    // Whether `high` still has to be reduced by one.
    let mut is_open = !closed;

    let (low, high) = if size_of::<T>() < 8 {
        // The upper bounds of small types fit the next larger type.
        if !is_in_range(&low) && any_of("less", &low, &scalar::new_scalar(py, T::MIN))? {
            return Err(out_of_bounds("low"));
        }
        let is_too_high = if closed { "greater_equal" } else { "greater" };
        let limit = T::Limit::from_word((max + 1) as u64);
        if !is_in_range(&high) && any_of(is_too_high, &high, &scalar::new_scalar(py, limit))? {
            return Err(out_of_bounds("high"));
        }
        let is_empty = if closed { "greater" } else { "greater_equal" };
        if any_of(is_empty, &low, &high)? {
            return Err(no_values(&low)?);
        }
        let flags = ArrayFlags::ALIGNED | ArrayFlags::FORCECAST;
        let to_words =
            |array: &Arr<'py>| as_array_of(array, &dtype_of::<i64>(), flags).map(Checked::new);
        (to_words(&low)?, to_words(&high)?)
    } else {
        let low = if is_in_range(&low) {
            Checked::new(as_array_of(&low, &dtype, ArrayFlags::ALIGNED)?)
        } else {
            exact_integers(&low, &dtype, |low| {
                if (min..=max).contains(&low) {
                    Ok(low)
                } else {
                    Err(out_of_bounds("low"))
                }
            })?
        };
        let high = if is_in_range(&high) {
            Checked::new(as_array_of(&high, &dtype, ArrayFlags::ALIGNED)?)
        } else {
            let high = exact_integers(&high, &dtype, |high| {
                let last = high.saturating_sub(is_open as i128);
                if last > max {
                    Err(out_of_bounds("high"))
                } else if last < min {
                    Err(no_values(&low.array)?)
                } else {
                    Ok(last)
                }
            })?;
            is_open = false;
            high
        };
        let is_empty = if is_open { "greater_equal" } else { "greater" };
        if any_of(is_empty, &low.array, &high.array)? {
            return Err(no_values(&low.array)?);
        }
        (low, high)
    };

    let (low_raw, high_raw) = (low.layout, high.layout);
    let result = match size {
        Some(size) => empty(size, &dtype)?,
        None => {
            let shape = broadcast(&[&low_raw, &high_raw]).or_raise()?;
            PyArray::empty(py, &shape, &dtype, Order::C)?
        }
    };
    let shape = broadcast(&[&low_raw, &high_raw, &result.raw().detached()]).or_raise()?;
    if shape.contains(&0) && result.size() > 0 {
        // NumPy reads bounds from arrays without elements.
        return Err(incompatible_size(py, result.dims(), &shape)?);
    }
    let low_strides = low_raw.broadcast_strides(&shape).or_raise()?;
    let high_strides = high_raw.broadcast_strides(&shape).or_raise()?;
    let ops = [
        (low_raw.data, &low_strides[..]),
        (high_raw.data, &high_strides[..]),
    ];
    let plan = StridedLoop::new_c_order(&shape, ops);
    // SAFETY: as in `rand`.
    let mut values = unsafe { elements_mut::<T>(&result) }.iter_mut();
    session(py, source, true, |rng| {
        let mut buffer = BitBuffer::default();
        let done = plan.for_each(|[mut low, mut high], strides, n| {
            // There can be more bounds than elements in the result, because
            // NumPy does not compare their shapes.
            for value in values.by_ref().take(n) {
                // SAFETY: aligned elements of 64-bit arrays.
                let (first, last) = unsafe {
                    let last = high.cast::<u64>().read();
                    (low.cast::<u64>().read(), last.wrapping_sub(is_open as u64))
                };
                let (first, last) = (T::from_word(first), T::from_word(last));
                *value = random_bounded(rng, first, last, use_masked, &mut buffer);
                low = low.wrapping_offset(strides[0]);
                high = high.wrapping_offset(strides[1]);
            }
            Ok(())
        });
        done.expect("the loop does not fail");
    })?;
    Ok(result.into_any())
}

/// Converts an array to 64-bit integers by way of Python's, because casts do not
/// detect overflow. `convert` checks each value.
///
/// The results are in the order of the memory, which for the most part is that
/// of the elements.
fn exact_integers<'py>(
    array: &Arr<'py>,
    dtype: &DType,
    convert: impl Fn(i128) -> PyResult<i128>,
) -> PyResult<Checked<'py>> {
    let result = Checked::new(new_like(array, Order::Keep, Some(dtype), None, true)?);
    let (descr, source) = (array.descr().clone(), array.raw().detached());
    if result.layout.size() != source.size() || result.layout.dtype != *dtype {
        return Err(changed_by_finalize(&result.array));
    }
    let mut target = result.layout.data.cast::<u64>();
    for_each(&source, |ptr| {
        // SAFETY: an element of the array, which is alive.
        let element = unsafe { scalar::api::from_memory(ptr, &descr, None)? };
        let value = convert(to_integer(&element)?)?;
        // SAFETY: the new array has as many elements and is contiguous.
        unsafe {
            target.write(value as u64);
            target = target.add(1);
        }
        Ok(())
    })?;
    Ok(result)
}
