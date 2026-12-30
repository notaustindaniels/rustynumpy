//! Moving single elements between array memory and Python objects
//! (`@TYPE@_getitem` and `@TYPE@_setitem` in `arraytypes.c.src`).

use super::{NewArray, assign, new_array};
use crate::datetime::convert::{self as time, TimeKind};
use crate::descr::user::Hooks;
use crate::prelude::*;
use crate::scalar;
use crate::support::convert::{is_sequence, string_from_ucs4, text_len};
use crate::support::{Recursion, View, runtime_warning};
use pyo3::exceptions::{PyMemoryError, PyOverflowError, PyValueError};
use pyo3::types::{PyComplex, PyFloat, PyInt};
use rustynumpy_core::dtype::Detail;
use rustynumpy_core::format::parse::numpyos::native_strtold;
use rustynumpy_core::format::parse::python::native_longdouble_from_bytes;
use rustynumpy_core::math::fpstatus::FpFlags;
use rustynumpy_core::math::{Float, LongDouble as L, c64, c128, f16};
use rustynumpy_core::raw::StridedLoop;
use rustynumpy_core::vstring::{self, Missing, VString, VStringInfo};
use rustynumpy_core::{errstate, match_numeric, transfer};
use std::ffi::{c_long, c_ulong};
use std::mem::MaybeUninit;

/// Bytes that change places when an element is byte-swapped.
fn swap_unit(num: TypeNum) -> usize {
    match num {
        TypeNum::Unicode => 4,
        num if num.is_complex() => num.itemsize() / 2,
        num => num.itemsize().max(1),
    }
}

/// Calls `visit` with the address of each element in C order until it fails.
pub fn for_each(array: &RawArray, mut visit: impl FnMut(*mut u8) -> PyResult<()>) -> PyResult<()> {
    let mut failure = None;
    let ops = [(array.data, &array.strides[..])];
    let _ = StridedLoop::new_c_order(&array.shape, ops).for_each(|[data], [stride], n| {
        for i in 0..n as isize {
            if let Err(err) = visit(data.wrapping_offset(i * stride)) {
                failure = Some(err);
                return Err(Error::value(""));
            }
        }
        Ok(())
    });
    failure.map_or(Ok(()), Err)
}

/// Reads a numeric element of any alignment and byte order.
///
/// # Safety
/// `data` must be readable and `T` have the representation of `dtype`.
#[inline]
pub unsafe fn load<T: Copy>(dtype: &DType, data: *const u8) -> T {
    debug_assert_eq!(size_of::<T>(), dtype.itemsize());
    let mut value = MaybeUninit::<T>::uninit();
    // SAFETY: guaranteed by the caller.
    unsafe {
        let bytes = std::slice::from_raw_parts_mut(value.as_mut_ptr().cast::<u8>(), size_of::<T>());
        std::ptr::copy_nonoverlapping(data, bytes.as_mut_ptr(), bytes.len());
        if dtype.is_swapped() {
            transfer::swap_bytes(bytes, swap_unit(dtype.num()));
        }
        value.assume_init()
    }
}

/// Writes a numeric element of any alignment and byte order.
///
/// # Safety
/// `data` must be writable and `T` have the representation of `dtype`.
#[inline]
pub unsafe fn store<T: Copy>(dtype: &DType, mut value: T, data: *mut u8) {
    debug_assert_eq!(size_of::<T>(), dtype.itemsize());
    // SAFETY: guaranteed by the caller.
    unsafe {
        let bytes = std::slice::from_raw_parts_mut((&raw mut value).cast::<u8>(), size_of::<T>());
        if dtype.is_swapped() {
            transfer::swap_bytes(bytes, swap_unit(dtype.num()));
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len());
    }
}

/// Numeric values with their conversions from and to Python.
trait Item: Copy {
    fn to_python(self, py: Python<'_>) -> PyResult<Obj<'_>>;
    fn from_python(obj: &Obj<'_>, num: TypeNum) -> PyResult<Self>;
}

/// A `bytes` object with a copy of some memory. Unlike `PyBytes::new` this does not panic if
/// there is not enough memory for another one.
pub fn new_bytes<'py>(py: Python<'py>, bytes: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    // SAFETY: the function gives a new object of this type, or null with an exception.
    unsafe {
        let copy = ffi::PyBytes_FromStringAndSize(bytes.as_ptr().cast(), bytes.len() as isize);
        Ok(Bound::from_owned_ptr_or_err(py, copy)?.cast_into_unchecked())
    }
}

/// The element as the closest Python object: `arr.item()`.
///
/// # Safety
/// `data` must point to a valid element.
#[inline]
pub unsafe fn getitem<'py>(py: Python<'py>, dtype: &DType, data: *const u8) -> PyResult<Obj<'py>> {
    // SAFETY: guaranteed by the caller.
    unsafe { getitem_of(py, dtype, data, None) }
}

/// Like [`getitem`]. Subarrays inside the element become views of `owner`, which
/// must keep `data` alive, or copies without one.
///
/// # Safety
/// `data` must point to a valid element.
pub unsafe fn getitem_of<'py>(
    py: Python<'py>,
    dtype: &DType,
    data: *const u8,
    owner: Option<&Arr<'py>>,
) -> PyResult<Obj<'py>> {
    // SAFETY: guaranteed by the caller; the type number determines the layout.
    unsafe {
        match dtype.num() {
            TypeNum::Bool => Ok(PyBool::new(py, *data != 0).to_owned().into_any()),
            // Python has nothing as wide, so these stay array scalars.
            TypeNum::LongDouble | TypeNum::CLongDouble => {
                scalar::api::from_memory(data, &PyDescr::from_dtype(py, dtype), None)
            }
            TypeNum::Object => {
                let ptr = data.cast::<*mut ffi::PyObject>().read_unaligned();
                Ok(Bound::from_borrowed_ptr_or_opt(py, ptr)
                    .unwrap_or_else(|| py.None().into_bound(py)))
            }
            TypeNum::String => {
                let bytes = std::slice::from_raw_parts(data, dtype.itemsize());
                new_bytes(py, trim_zeros(bytes)).map(Bound::into_any)
            }
            TypeNum::Unicode => unicode_object(py, dtype, data),
            TypeNum::VString => vstring_object(py, dtype, &vstring::load(data)),
            TypeNum::Void => void_object(py, dtype, data, owner),
            TypeNum::Datetime | TypeNum::Timedelta => {
                let kind = time_kind(dtype);
                let meta = dtype
                    .datetime_meta()
                    .unwrap_or(rustynumpy_core::dtype::DatetimeMeta::GENERIC);
                time::to_object(py, kind, meta, load(dtype, data))
            }
            TypeNum::User(class) => (Hooks::of(class).getitem)(py, dtype, data),
            num => {
                match_numeric!(num, T => load::<T>(dtype, data).to_python(py), _ => unreachable!())
            }
        }
    }
}

fn time_kind(dtype: &DType) -> TimeKind {
    if dtype.num() == TypeNum::Datetime {
        TimeKind::Datetime
    } else {
        TimeKind::Timedelta
    }
}

/// Strips the trailing zeros that fill up fixed-width strings.
pub fn trim_zeros<T: Copy + Default + PartialEq>(text: &[T]) -> &[T] {
    let n = text
        .iter()
        .rposition(|c| *c != T::default())
        .map_or(0, |i| i + 1);
    &text[..n]
}

/// Room for the characters of an element that is not aligned or not in the native byte order.
fn ucs4_buffer(len: usize) -> PyResult<SmallVec<[u32; 32]>> {
    let mut chars = SmallVec::new();
    chars
        .try_reserve_exact(len)
        .map_err(|_| PyMemoryError::new_err(()))?;
    chars.resize(len, 0);
    Ok(chars)
}

/// An element of dtype U as `str`.
///
/// # Safety
/// `data` must be readable.
unsafe fn unicode_object<'py>(
    py: Python<'py>,
    dtype: &DType,
    data: *const u8,
) -> PyResult<Obj<'py>> {
    let len = dtype.itemsize() / 4;
    if data.cast::<u32>().is_aligned() && !dtype.is_swapped() {
        // SAFETY: guaranteed by the caller.
        let chars = unsafe { std::slice::from_raw_parts(data.cast::<u32>(), len) };
        return string_from_ucs4(py, trim_zeros(chars));
    }
    let mut chars = ucs4_buffer(len)?;
    // SAFETY: the buffer is as long as the element.
    unsafe { std::ptr::copy_nonoverlapping(data, chars.as_mut_ptr().cast::<u8>(), 4 * len) };
    if dtype.is_swapped() {
        chars.iter_mut().for_each(|c| *c = c.swap_bytes());
    }
    string_from_ucs4(py, trim_zeros(&chars))
}

/// A `StringDType` element as `str` or the missing value object.
///
/// # Safety
/// `item` must be a valid element of `dtype`.
unsafe fn vstring_object<'py>(
    py: Python<'py>,
    dtype: &DType,
    item: &VString,
) -> PyResult<Obj<'py>> {
    // SAFETY: guaranteed by the caller.
    if let Some(text) = unsafe { item.packed_bytes() } {
        // SAFETY: a valid buffer; the interpreter checks the encoding.
        return unsafe {
            Bound::from_owned_ptr_or_err(
                py,
                ffi::PyUnicode_FromStringAndSize(text.as_ptr().cast(), text.len() as isize),
            )
        };
    }
    Ok(
        match dtype.vstring_info().and_then(|info| na_object(py, info)) {
            Some(na) => na,
            None => PyString::new(py, "").into_any(),
        },
    )
}

/// The `na_object` a `StringDType` was created with.
pub fn na_object<'py>(py: Python<'py>, info: &VStringInfo) -> Option<Obj<'py>> {
    if let Some(object) = info.missing().object() {
        // SAFETY: host objects of this process are Python objects.
        return Some(unsafe { Bound::from_borrowed_ptr(py, object.as_ptr().cast()) });
    }
    match info.missing() {
        Missing::None => None,
        Missing::Str { value, .. } => Some(PyString::new(py, value).into_any()),
        // Made by Rust code, which has no NaN object to give.
        _ => Some(PyFloat::new(py, f64::NAN).into_any()),
    }
}

unsafe fn void_object<'py>(
    py: Python<'py>,
    dtype: &DType,
    data: *const u8,
    owner: Option<&Arr<'py>>,
) -> PyResult<Obj<'py>> {
    // SAFETY: fields and subarrays lie within the element.
    unsafe {
        match dtype.detail() {
            Detail::Struct { fields, .. } => {
                let mut items: SmallVec<[Obj<'py>; 8]> = SmallVec::with_capacity(fields.len());
                for field in fields.iter() {
                    items.push(getitem_of(py, &field.dtype, data.add(field.offset), owner)?);
                }
                Ok(PyTuple::new(py, items)?.into_any())
            }
            Detail::Subarray { base, shape } => {
                let descr = PyDescr::from_dtype(py, base);
                let writeable = owner.is_some_and(|a| a.flags().contains(ArrayFlags::WRITEABLE));
                let memory = RawArray::contiguous(data.cast_mut(), shape, base.clone(), writeable);
                let how = NewArray {
                    base: owner.map(|a| a.as_any().clone()),
                    ..NewArray::default()
                };
                let view = new_array(&descr, &memory, how)?;
                if owner.is_some() {
                    return Ok(view.into_any());
                }
                let copy = transfer::to_new(&view.raw(), base, Order::Keep).or_raise()?;
                Ok(PyArray::from_allocated(py, copy)?.into_any())
            }
            _ => {
                let bytes = std::slice::from_raw_parts(data, dtype.itemsize());
                new_bytes(py, bytes).map(Bound::into_any)
            }
        }
    }
}

macro_rules! int_item {
    ($($t:ty)*) => {$(
        impl Item for $t {
            fn to_python(self, py: Python<'_>) -> PyResult<Obj<'_>> {
                Ok(self.into_pyobject(py)?.into_any())
            }

            fn from_python(obj: &Obj<'_>, num: TypeNum) -> PyResult<$t> {
                // Arrays wrap around like C casts, for the sake of the default
                // fill value of masked integer arrays.
                if !obj.is_instance_of::<PyInt>() && obj.is_instance_of::<PyArray>() {
                    return Ok(c_integer(obj, num)?.0 as $t);
                }
                let obj = &as_int(obj)?;
                let (value, wrapped) = c_integer(obj, num)?;
                match <$t>::try_from(value) {
                    Ok(value) if !wrapped => Ok(value),
                    _ => Err(out_of_bounds(obj, num)?),
                }
            }
        }
    )*};
}

int_item!(i8 u8 i16 u16 i32 u32 i64 u64);

/// "Python integer 300 out of bounds for uint8"
#[cold]
pub fn out_of_bounds(value: &Obj<'_>, num: TypeNum) -> PyResult<PyErr> {
    let text = value.repr()?;
    Ok(PyOverflowError::new_err(format!(
        "Python integer {text} out of bounds for {}",
        DType::builtin_ref(num)
    )))
}

/// `int(obj)`
fn as_int<'py>(obj: &Obj<'py>) -> PyResult<Obj<'py>> {
    // SAFETY: a live object.
    unsafe { Bound::from_owned_ptr_or_err(obj.py(), ffi::PyNumber_Long(obj.as_ptr())) }
}

/// `MyPyLong_As@Type@WithWrap`: goes through the C type NumPy uses for `num`,
/// because the errors for huge numbers depend on it. The flag says that a
/// negative number wrapped around to an unsigned one.
fn c_integer(obj: &Obj<'_>, num: TypeNum) -> PyResult<(i128, bool)> {
    let py = obj.py();
    let int = as_int(obj)?;
    let ptr = int.as_ptr();
    let checked = |value: i128| match value {
        -1 => PyErr::take(py).map_or(Ok(-1), Err),
        value => Ok(value),
    };
    // SAFETY: `ptr` is an int.
    unsafe {
        let unsigned = match num {
            TypeNum::ULongLong => i128::from(ffi::PyLong_AsUnsignedLongLong(ptr)),
            TypeNum::UInt | TypeNum::ULong => ffi::PyLong_AsUnsignedLong(ptr) as c_ulong as i128,
            TypeNum::LongLong => {
                return Ok((checked(i128::from(ffi::PyLong_AsLongLong(ptr)))?, false));
            }
            _ => return Ok((checked(ffi::PyLong_AsLong(ptr) as c_long as i128)?, false)),
        };
        if ffi::PyErr_Occurred().is_null() {
            return Ok((unsigned, false));
        }
        ffi::PyErr_Clear();
        let signed = match num {
            TypeNum::ULongLong => i128::from(ffi::PyLong_AsLongLong(ptr)),
            _ => ffi::PyLong_AsLong(ptr) as i128,
        };
        Ok((checked(signed)?, true))
    }
}

/// `float(obj)`, where `None` is NaN (`MyPyFloat_AsDouble`).
pub fn as_f64(obj: &Obj<'_>) -> PyResult<f64> {
    if obj.is_none() {
        return Ok(f64::NAN);
    }
    // SAFETY: a live object; the result is a float.
    unsafe {
        let float = Bound::from_owned_ptr_or_err(obj.py(), ffi::PyNumber_Float(obj.as_ptr()))?;
        Ok(ffi::PyFloat_AS_DOUBLE(float.as_ptr()))
    }
}

/// Reports an overflow if a finite double became infinite.
fn narrowed(infinite: bool, from: f64) -> PyResult<()> {
    if infinite && !from.is_infinite() {
        errstate::report("cast", FpFlags::OVERFLOW).or_raise()?;
    }
    Ok(())
}

impl Item for f16 {
    fn to_python(self, py: Python<'_>) -> PyResult<Obj<'_>> {
        Ok(PyFloat::new(py, self.to_f64()).into_any())
    }

    fn from_python(obj: &Obj<'_>, _num: TypeNum) -> PyResult<f16> {
        let wide = as_f64(obj)?;
        let value = f16::from_f64(wide);
        narrowed(value.is_infinite(), wide)?;
        Ok(value)
    }
}

impl Item for f32 {
    fn to_python(self, py: Python<'_>) -> PyResult<Obj<'_>> {
        Ok(PyFloat::new(py, f64::from(self)).into_any())
    }

    fn from_python(obj: &Obj<'_>, _num: TypeNum) -> PyResult<f32> {
        let wide = as_f64(obj)?;
        let value = wide as f32;
        narrowed(value.is_infinite(), wide)?;
        Ok(value)
    }
}

impl Item for f64 {
    fn to_python(self, py: Python<'_>) -> PyResult<Obj<'_>> {
        Ok(PyFloat::new(py, self).into_any())
    }

    fn from_python(obj: &Obj<'_>, _num: TypeNum) -> PyResult<f64> {
        as_f64(obj)
    }
}

/// A Python complex number from a number, a string or `None`.
fn as_c128(obj: &Obj<'_>) -> PyResult<c128> {
    let py = obj.py();
    if obj.is_none() {
        return Ok(c128::new(f64::NAN, f64::NAN));
    }
    let is_bytes = obj.is_instance_of::<PyBytes>();
    let parsed;
    let obj = if is_bytes || obj.is_instance_of::<PyString>() {
        // `PyComplex_AsCComplex` does not take strings, the constructor does.
        let text = if is_bytes {
            decode(obj, c"utf-8")?
        } else {
            obj.clone()
        };
        parsed = py.get_type::<PyComplex>().call1((text,))?;
        &parsed
    } else {
        obj
    };
    // SAFETY: a live object.
    let value = unsafe { ffi::PyComplex_AsCComplex(obj.as_ptr()) };
    if value.real == -1.0
        && let Some(err) = PyErr::take(py)
    {
        return Err(err);
    }
    Ok(c128::new(value.real, value.imag))
}

impl Item for c64 {
    fn to_python(self, py: Python<'_>) -> PyResult<Obj<'_>> {
        Ok(PyComplex::from_doubles(py, f64::from(self.re), f64::from(self.im)).into_any())
    }

    fn from_python(obj: &Obj<'_>, _num: TypeNum) -> PyResult<c64> {
        let wide = as_c128(obj)?;
        let value = c64::new(wide.re as f32, wide.im as f32);
        if (value.re.is_infinite() && !wide.re.is_infinite())
            || (value.im.is_infinite() && !wide.im.is_infinite())
        {
            errstate::report("cast", FpFlags::OVERFLOW).or_raise()?;
        }
        Ok(value)
    }
}

impl Item for c128 {
    fn to_python(self, py: Python<'_>) -> PyResult<Obj<'_>> {
        Ok(PyComplex::from_doubles(py, self.re, self.im).into_any())
    }

    fn from_python(obj: &Obj<'_>, _num: TypeNum) -> PyResult<c128> {
        as_c128(obj)
    }
}

rustynumpy_core::math::extended_only! {
    impl Item for L {
        fn to_python(self, py: Python<'_>) -> PyResult<Obj<'_>> {
            Ok(scalar::new_scalar(py, self))
        }

        fn from_python(obj: &Obj<'_>, _: TypeNum) -> PyResult<Self> {
            as_long_double(obj)
        }
    }

    impl Item for rustynumpy_core::math::CLongDouble {
        fn to_python(self, py: Python<'_>) -> PyResult<Obj<'_>> {
            Ok(scalar::new_scalar(py, self))
        }

        fn from_python(obj: &Obj<'_>, _: TypeNum) -> PyResult<Self> {
            let x = as_c128(obj)?;
            Ok(Self::new(L::from_f64(x.re), L::from_f64(x.im)))
        }
    }
}

/// Decodes a bytes-like object strictly.
fn decode<'py>(obj: &Obj<'py>, encoding: &std::ffi::CStr) -> PyResult<Obj<'py>> {
    // SAFETY: valid C strings.
    unsafe {
        Bound::from_owned_ptr_or_err(
            obj.py(),
            ffi::PyUnicode_FromEncodedObject(obj.as_ptr(), encoding.as_ptr(), c"strict".as_ptr()),
        )
    }
}

/// Whether an object is an array with zero dimensions.
pub fn is_0d_array(obj: &Obj<'_>) -> bool {
    obj.cast::<PyArray>().is_ok_and(|a| a.ndim() == 0)
}

/// Sequences other than the types NumPy considers scalars
/// (`PySequence_NoString_Check`).
fn has_items(obj: &Obj<'_>) -> bool {
    is_sequence(obj)
        && !obj.is_instance_of::<PyBytes>()
        && !obj.is_instance_of::<PyString>()
        && !is_0d_array(obj)
}

/// Stores an object into an element, converting it like the dtype's scalar type
/// would (`setitem`). For values of another array type use
/// [`super::coercion::pack`], which casts.
///
/// # Safety
/// `data` must be a writable element, valid or zeroed.
pub unsafe fn setitem(dtype: &DType, obj: &Obj<'_>, data: *mut u8) -> PyResult<()> {
    let num = dtype.num();
    // SAFETY: guaranteed by the caller; the type number determines the layout.
    unsafe {
        match num {
            TypeNum::Bool => {
                let value = match scalar::typenum_of(obj) {
                    Some(TypeNum::Bool) => scalar::value::<u8>(obj),
                    _ => u8::from(obj.is_truthy().map_err(|err| explain(obj, err))?),
                };
                *data = value;
                Ok(())
            }
            TypeNum::LongDouble => {
                let value = match scalar::typenum_of(obj) {
                    Some(TypeNum::LongDouble) => scalar::value::<L>(obj),
                    _ if is_0d_array(obj) => return retry_with_scalar(dtype, obj, data),
                    _ => as_long_double(obj)?,
                };
                store(dtype, value, data);
                Ok(())
            }
            TypeNum::Object => {
                let slot = data.cast::<*mut ffi::PyObject>();
                let old = slot.read_unaligned();
                slot.write_unaligned(obj.clone().into_ptr());
                ffi::Py_XDECREF(old);
                Ok(())
            }
            TypeNum::String => set_bytes(dtype, obj, data),
            TypeNum::Unicode => set_unicode(dtype, obj, data),
            TypeNum::VString => set_vstring(dtype, obj, data),
            TypeNum::Void => set_void(dtype, obj, data),
            TypeNum::Datetime | TypeNum::Timedelta => {
                let meta = dtype.datetime_meta();
                let (_, value) = time::from_object(obj, time_kind(dtype), meta, Casting::SameKind)?;
                store(dtype, value, data);
                Ok(())
            }
            TypeNum::User(class) => (Hooks::of(class).setitem)(dtype, obj, data),
            num => match_numeric!(num, T => {
                // Scalars of the same type skip the detour through Python.
                let value = if num.is_inexact() && scalar::typenum_of(obj) == Some(num) {
                    scalar::value::<T>(obj)
                } else if num.is_complex() && is_0d_array(obj) {
                    return retry_with_scalar(dtype, obj, data);
                } else {
                    // `int()` has complained about anything but arrays itself.
                    let final_ = num.is_complex() || (num.is_integer() && !obj.is_instance_of::<PyArray>());
                    <T as Item>::from_python(obj, num).map_err(|err| if final_ { err } else { explain(obj, err) })?
                };
                store(dtype, value, data);
                Ok(())
            }, _ => unreachable!()),
        }
    }
}

/// Failures to convert sequences get a clearer error, with the original as its
/// cause.
#[cold]
fn explain(obj: &Obj<'_>, err: PyErr) -> PyErr {
    if !has_items(obj) {
        return err;
    }
    let better = PyValueError::new_err("setting an array element with a sequence.");
    better.set_cause(obj.py(), Some(err));
    better
}

/// 0-d arrays inside of sequences are replaced by their only element.
unsafe fn retry_with_scalar(dtype: &DType, obj: &Obj<'_>, data: *mut u8) -> PyResult<()> {
    let array = obj.cast::<PyArray>()?;
    // SAFETY: a 0-d array has one element, and the caller vouches for `data`.
    unsafe {
        let scalar = scalar::api::from_memory(array.data(), array.descr(), Some(obj))?;
        setitem(dtype, &scalar, data)
    }
}

/// `string_to_long_double`
fn as_long_double(obj: &Obj<'_>) -> PyResult<L> {
    let py = obj.py();
    if obj.is_instance_of::<PyInt>() && !obj.is_instance_of::<PyBool>() {
        let digits = py
            .get_type::<PyInt>()
            .call_method1("__repr__", (obj,))?
            .str()?;
        let parsed = native_strtold(digits.to_str()?.as_bytes());
        if parsed.range_error {
            runtime_warning(py, "overflow encountered in conversion from python long")?;
        }
        return Ok(parsed.value);
    }
    let text = if let Ok(bytes) = obj.cast::<PyBytes>() {
        bytes.as_bytes()
    } else if let Ok(text) = obj.cast::<PyString>() {
        text.to_str()?.as_bytes()
    } else {
        return as_f64(obj).map(L::from_f64);
    };
    let (value, range_error) = native_longdouble_from_bytes(text)
        .map_err(Error::from)
        .or_raise()?;
    if range_error {
        runtime_warning(py, "overflow encountered in conversion from string")?;
    }
    Ok(value)
}

unsafe fn set_bytes(dtype: &DType, obj: &Obj<'_>, data: *mut u8) -> PyResult<()> {
    if is_0d_array(obj) {
        // SAFETY: as for the caller.
        return unsafe { retry_with_scalar(dtype, obj, data) };
    }
    if has_items(obj) {
        return Err(PyValueError::new_err(
            "setting an array element with a sequence",
        ));
    }
    // SAFETY: both functions get live objects, the second one a `str`.
    let text = unsafe {
        let text = if obj.is_instance_of::<PyBytes>() {
            ffi::PyObject_Bytes(obj.as_ptr())
        } else if obj.is_instance_of::<PyString>() {
            ffi::PyUnicode_AsASCIIString(obj.as_ptr())
        } else {
            ffi::PyUnicode_AsASCIIString(obj.str()?.as_ptr())
        };
        Bound::from_owned_ptr_or_err(obj.py(), text)?
    };
    let bytes = text.cast::<PyBytes>()?.as_bytes();
    let n = bytes.len().min(dtype.itemsize());
    // SAFETY: the copy stays within the element.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, n);
        std::ptr::write_bytes(data.add(n), 0, dtype.itemsize() - n);
    }
    Ok(())
}

unsafe fn set_unicode(dtype: &DType, obj: &Obj<'_>, data: *mut u8) -> PyResult<()> {
    if is_0d_array(obj) {
        // SAFETY: as for the caller.
        return unsafe { retry_with_scalar(dtype, obj, data) };
    }
    if has_items(obj) {
        return Err(PyValueError::new_err(
            "setting an array element with a sequence",
        ));
    }
    let text = if obj.is_instance_of::<PyBytes>() {
        decode(obj, c"ASCII")?
    } else {
        obj.str()?.into_any()
    };
    // SAFETY: guaranteed by the caller.
    unsafe { write_text(dtype, text, data) }
}

/// Stores the characters of a `str` into an element of a `U` dtype, as many as fit.
///
/// # Safety
/// `data` must point to an element of `dtype` that may be written.
pub unsafe fn write_text(dtype: &DType, mut text: Obj<'_>, data: *mut u8) -> PyResult<()> {
    let (py, room) = (text.py(), dtype.itemsize() / 4);
    let mut len = text_len(&text).expect("a str");
    // SAFETY: `text` is a `str`. Its `len` characters are written without a zero behind them, to
    // the element or, if that is not aligned, first to a buffer.
    unsafe {
        if len > room {
            len = room;
            let beginning = ffi::PyUnicode_Substring(text.as_ptr(), 0, len as isize);
            text = Bound::from_owned_ptr_or_err(py, beginning)?;
        }
        let write = |chars: *mut u32| {
            if ffi::PyUnicode_AsUCS4(text.as_ptr(), chars, len as isize, 0).is_null() {
                return Err(PyErr::fetch(py));
            }
            Ok(())
        };
        if data.cast::<u32>().is_aligned() {
            write(data.cast())?;
        } else {
            let mut buffer = ucs4_buffer(len)?;
            write(buffer.as_mut_ptr())?;
            std::ptr::copy_nonoverlapping(buffer.as_ptr().cast::<u8>(), data, 4 * len);
        }
        if dtype.is_swapped() {
            transfer::swap_bytes(std::slice::from_raw_parts_mut(data, 4 * len), 4);
        }
        std::ptr::write_bytes(data.add(4 * len), 0, dtype.itemsize() - 4 * len);
    }
    Ok(())
}

/// Whether an object stands for the missing value of a `StringDType`
/// (`na_eq_cmp`).
pub fn is_missing_value(obj: &Obj<'_>, na: &Obj<'_>) -> PyResult<bool> {
    if obj.is(na) {
        return Ok(true);
    }
    if let (Ok(a), Ok(b)) = (obj.cast::<PyFloat>(), na.cast::<PyFloat>())
        && a.value().is_nan()
        && b.value().is_nan()
    {
        return Ok(true);
    }
    // Objects that cannot be compared are different.
    Ok(obj.eq(na).unwrap_or(false))
}

/// The text of an object stored into a `StringDType` array (`as_pystring`).
pub fn string_data<'py>(obj: &Obj<'py>, coerce: bool) -> PyResult<Bound<'py, PyString>> {
    if let Ok(text) = obj.cast::<PyString>() {
        // SAFETY: a str; subclasses are converted to plain strings.
        let exact = unsafe {
            Bound::from_owned_ptr_or_err(obj.py(), ffi::PyUnicode_FromObject(text.as_ptr()))?
        };
        return Ok(exact.cast_into::<PyString>()?);
    }
    if !coerce {
        return Err(PyValueError::new_err(
            "StringDType only allows string data when string coercion is disabled.",
        ));
    }
    if let Ok(bytes) = obj.cast_exact::<PyBytes>() {
        return Ok(decode(bytes.as_any(), c"utf-8")?.cast_into::<PyString>()?);
    }
    obj.str()
}

unsafe fn set_vstring(dtype: &DType, obj: &Obj<'_>, data: *mut u8) -> PyResult<()> {
    let info = dtype.vstring_info().expect("a StringDType");
    let value = match na_object(obj.py(), info) {
        Some(na) if is_missing_value(obj, &na)? => VString::MISSING,
        _ => VString::new(string_data(obj, info.coerce())?.to_str()?).or_raise()?,
    };
    // SAFETY: guaranteed by the caller.
    unsafe { vstring::store(data, value) };
    Ok(())
}

unsafe fn set_void(dtype: &DType, obj: &Obj<'_>, data: *mut u8) -> PyResult<()> {
    let py = obj.py();
    // An array of objects can be its own element.
    let _guard = Recursion::enter(py, c" while assigning to an element with fields")?;
    // SAFETY: fields and subarrays lie within the element.
    unsafe {
        match dtype.detail() {
            Detail::Struct { fields, .. } => {
                if let Ok(array) = obj.cast::<PyArray>() {
                    if array.size() != 1 {
                        return Err(PyValueError::new_err(
                            "setting an array element with a sequence.",
                        ));
                    }
                    return transfer::cast_element(array.dtype(), array.data(), dtype, data)
                        .or_raise();
                }
                if scalar::typenum_of(obj) == Some(TypeNum::Void) {
                    let from = scalar::api::descr_of(obj)?;
                    let value = scalar::value_ptr(obj.as_ptr(), TypeNum::Void);
                    return transfer::cast_element(from.dtype(), value, dtype, data).or_raise();
                }
                let Ok(tuple) = obj.cast::<PyTuple>() else {
                    // Any other scalar is assigned to every field.
                    for field in fields.iter() {
                        setitem(&field.dtype, obj, data.add(field.offset))?;
                    }
                    return Ok(());
                };
                if tuple.len() != fields.len() {
                    return Err(PyValueError::new_err(format!(
                        "could not assign tuple of length {} to structure with {} fields.",
                        tuple.len(),
                        fields.len()
                    )));
                }
                for (field, item) in fields.iter().zip(tuple.iter()) {
                    setitem(&field.dtype, &item, data.add(field.offset))?;
                }
                Ok(())
            }
            Detail::Subarray { base, shape } => {
                let descr = PyDescr::from_dtype(py, base);
                let memory = RawArray::contiguous(data, shape, base.clone(), true);
                let view = new_array(&descr, &memory, NewArray::default())?;
                assign::copy_object(&view, obj)
            }
            _ => {
                let view = View::of(obj, ffi::PyBUF_SIMPLE)?;
                let n = (view.len as usize).min(dtype.itemsize());
                // The object can be an array with this element.
                std::ptr::copy(view.buf.cast::<u8>(), data, n);
                std::ptr::write_bytes(data.add(n), 0, dtype.itemsize() - n);
                Ok(())
            }
        }
    }
}
