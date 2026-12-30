//! `np.arange` (`_calc_length`, `PyArray_Arange`, and the functions `@TYPE@_fill` of
//! `arraytypes.c.src`).

use crate::alloc::Allocated;
use crate::dtype::{DType, TypeNum};
use crate::element::Element;
use crate::error::{Error, Result};
use crate::flags::{Casting, Order};
use crate::math::{Complex, c128, f16};
use crate::object::{self, HostObject, ObjBinary, ObjPtr};
use crate::raw::RawArray;
use crate::{match_numeric, transfer};

/// The number of elements of a range, which is `ceil((stop - start) / step)`, but at least 0
/// (`_calc_length`).
///
/// `underflow` tells that the quotient is zero although `stop - start` is not. Then there is
/// one element, unless the quotient is a negative zero.
///
/// If the number is out of bounds, the error is an overflow error. `np.arange` reports it,
/// and any other overflow error while it computes the quotient, as `ValueError` with the
/// text "Maximum allowed size exceeded".
pub fn range_length(quotient: f64, underflow: bool) -> Result<usize> {
    if underflow {
        return Ok(usize::from(!quotient.is_sign_negative()));
    }
    ceil_length(quotient)
}

/// [`range_length`] for complex numbers. There are as many elements as both the real and the
/// imaginary part allow.
pub fn complex_range_length(quotient: c128) -> Result<usize> {
    Ok(ceil_length(quotient.re)?.min(ceil_length(quotient.im)?))
}

/// `_arange_safe_ceil_to_intp`
fn ceil_length(value: f64) -> Result<usize> {
    let value = value.ceil();
    if value.is_nan() {
        return Err(Error::value("arange: cannot compute length"));
    }
    // `isize::MAX` is not a float, but rounded to the next larger one. NumPy lets this one pass,
    // too, and the conversion in C turns it into a negative length.
    if !(isize::MIN as f64..isize::MAX as f64).contains(&value) {
        return Err(Error::overflow("arange: overflow while computing length"));
    }
    Ok(value.max(0.0) as usize)
}

/// The numbers `start`, `start + step`, `start + 2 * step` and so on that are less than
/// `stop`, or greater if `step` is negative (`PyArray_Arange`).
pub fn arange(start: f64, stop: f64, step: f64, dtype: &DType) -> Result<Allocated> {
    let difference = stop - start;
    let quotient = difference / step;
    let length = range_length(quotient, quotient == 0.0 && difference != 0.0)?;
    let array = Allocated::uninit(&[length as isize], dtype.clone(), Order::C)?;
    transfer::check_cast(&DType::of::<f64>(), dtype, Casting::Unsafe)?;
    let (double, itemsize) = (DType::of::<f64>(), dtype.itemsize());
    // SAFETY: the elements are inside of the new array.
    unsafe {
        for (i, value) in [start, start + step].iter().enumerate().take(length) {
            let value = std::ptr::from_ref(value).cast();
            transfer::cast_element(&double, value, dtype, array.data.add(i * itemsize))?;
        }
        if length > 2 {
            fill_range(&array)?;
        }
    }
    Ok(array)
}

/// Whether `np.arange` makes arrays of this type. If not, it says "arange() not supported for
/// inputs with DType %S.".
pub fn has_range(num: TypeNum) -> bool {
    !(num.is_flexible() || num == TypeNum::VString)
}

/// Continues a sequence with constant differences: computes all elements of an array but the
/// first two.
///
/// They are `first + i * (second - first)`, computed with the precision of the type, or that
/// of `f32` for `f16`. Integers wrap around. Objects are added one after the other. Sequences
/// of more than two booleans are an error.
///
/// # Safety
/// The array must have a single axis, and be contiguous and writable. The first two elements,
/// and all objects, must be valid or zeroed.
pub unsafe fn fill_range(array: &RawArray) -> Result<()> {
    debug_assert!(array.ndim() == 1 && array.is_c_contiguous());
    let len = array.size();
    if len <= 2 {
        return Ok(());
    }
    // SAFETY: guaranteed by the caller.
    unsafe {
        if !array.dtype.is_native() {
            let mut native = array.clone();
            native.dtype = array.dtype.to_native();
            let first_two = array.with_layout(&[2], &array.strides);
            let native_two = native.with_layout(&[2], &array.strides);
            transfer::assign_array(&native_two, &first_two, None, Casting::Equiv)?;
            fill_range(&native)?;
            return transfer::assign_array(array, &native, None, Casting::Equiv);
        }
        match array.dtype.num() {
            TypeNum::Bool => Err(Error::type_(
                "arange() is only supported for booleans when the result has at most length 2.",
            )),
            TypeNum::Object => fill_objects(array.data.cast(), len),
            TypeNum::Datetime | TypeNum::Timedelta => {
                fill_numbers(array.data.cast::<i64>(), len);
                Ok(())
            }
            num => match_numeric!(num, T => {
                fill_numbers(array.data.cast::<T>(), len);
                Ok(())
            }, _ => Err(Error::value("no fill-function for data-type."))),
        }
    }
}

/// Numbers that can be counted.
trait Number: Element {
    /// The element at each index of the sequence that starts with these two.
    fn sequence(first: Self, second: Self) -> impl Fn(usize) -> Self;
}

macro_rules! number {
    (integers $($int:ty)*) => {$(
        impl Number for $int {
            #[inline(always)]
            fn sequence(first: $int, second: $int) -> impl Fn(usize) -> $int {
                let step = second.wrapping_sub(first);
                move |i| first.wrapping_add((i as $int).wrapping_mul(step))
            }
        }
    )*};
    (floats $($float:ty)*) => {$(
        impl Number for $float {
            #[inline(always)]
            fn sequence(first: $float, second: $float) -> impl Fn(usize) -> $float {
                let step = second - first;
                // Converting signed integers is faster.
                move |i| first + <$float as rnp_math::Float>::from_i64(i as i64) * step
            }
        }

        impl Number for Complex<$float> {
            #[inline(always)]
            fn sequence(first: Self, second: Self) -> impl Fn(usize) -> Self {
                let re = <$float>::sequence(first.re, second.re);
                let im = <$float>::sequence(first.im, second.im);
                move |i| Complex::new(re(i), im(i))
            }
        }
    )*};
}

number!(integers i8 u8 i16 u16 i32 u32 i64 u64);
number!(floats f32 f64);
rnp_math::extended_only! { number!(floats rnp_math::LongDouble); }

impl Number for f16 {
    #[inline(always)]
    fn sequence(first: f16, second: f16) -> impl Fn(usize) -> f16 {
        let numbers = f32::sequence(first.to_f32(), second.to_f32());
        move |i| f16::from_f32(numbers(i))
    }
}

/// # Safety
/// `data` points to `len` elements, which are at least two.
unsafe fn fill_numbers<T: Number>(data: *mut T, len: usize) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let element = T::sequence(data.read(), data.add(1).read());
        for i in 2..len {
            data.add(i).write(element(i));
        }
    }
}

/// `OBJECT_fill`
///
/// # Safety
/// `data` points to `len` objects, which are at least two.
unsafe fn fill_objects(data: *mut ObjPtr, len: usize) -> Result<()> {
    let host = object::vtable()?;
    // SAFETY: guaranteed by the caller. `None` is not deleted while it is used here.
    unsafe {
        let none = HostObject::from_owned((host.none)());
        let get = |object: ObjPtr| {
            if object.is_null() {
                none.as_ptr()
            } else {
                object
            }
        };
        let compute = |op, a: ObjPtr, b: ObjPtr| {
            (host.binary)(op, get(a), get(b)).map(|object| HostObject::from_owned(object))
        };
        let first = data.read();
        let step = compute(ObjBinary::Subtract, data.add(1).read(), first)?;
        let mut last = compute(ObjBinary::Add, first, step.as_ptr())?;
        for i in 2..len {
            last = compute(ObjBinary::Add, last.as_ptr(), step.as_ptr())?;
            (host.incref)(last.as_ptr());
            let old = data.add(i).replace(last.as_ptr());
            if !old.is_null() {
                (host.decref)(old);
            }
        }
    }
    Ok(())
}
