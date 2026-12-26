//! Elements that are not plain numbers, from and to Python objects: `getitem` and `setitem` of
//! long doubles, strings, dates, times, structures and `StringDType`
//! (`_core/src/multiarray/arraytypes.c.src`, `stringdtype/dtype.c`).
//!
//! `runtime::objects` calls this for the dtypes it does not know. Nested elements go back to it.

use std::slice;

use pyo3::exceptions::{PyRecursionError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyFloat, PyInt, PyString, PyTuple};
use rustynumpy_core::args::{Casting, Dims, Strides, c_strides, checked_nbytes, with_subarray};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::cast;
use rustynumpy_core::create;
use rustynumpy_core::dtype::{DType, DTypeClass, TypeNum};
use rustynumpy_core::scalar::Scalar;
use rustynumpy_core::storage::Storage;
use rustynumpy_core::strings::vstring;
use rustynumpy_core::warnings::Category;

use super::{attached, datetime, same_attachment, stringdtype, user};
use crate::runtime::warnings::warn;
use crate::runtime::{Object, OrRaise, objects, text};
use crate::scalars::types as scalar_types;
use crate::{array, coerce, scalars};

/// `arr.item()` for the element at `src`: `ObjectRuntime::load`.
///
/// # Safety
/// `src` must hold an element of `dtype`.
pub unsafe fn load<'py>(py: Python<'py>, dtype: &DType, src: *const u8) -> PyResult<Object<'py>> {
    // SAFETY: the caller promises an element. Texts are copied before Python code can run.
    let bytes = unsafe { slice::from_raw_parts(src, dtype.itemsize()) };
    match dtype.num() {
        TypeNum::String => Ok(PyBytes::new(py, without_zeros(bytes, 1)).into_any()),
        TypeNum::Unicode => {
            // SAFETY: any bytes are `u32`.
            let (before, aligned, _) = unsafe { without_zeros(bytes, 4).align_to::<u32>() };
            match before.is_empty() && dtype.is_native() {
                true => text::from_code_points(py, aligned),
                false => text::from_code_points(py, &code_points(dtype, bytes)),
            }
        }
        TypeNum::Void => {
            // SAFETY: passed on.
            unsafe { load_void(py, dtype, src) }
        }
        TypeNum::DateTime => {
            datetime::datetime_to_object(py, read_i64(dtype, bytes), dtype.datetime_meta())
        }
        TypeNum::TimeDelta => {
            datetime::timedelta_to_object(py, read_i64(dtype, bytes), dtype.datetime_meta())
        }
        TypeNum::VString => {
            // SAFETY: an element, whose text is copied at once.
            match unsafe { vstring::get(src) } {
                Some(text) => Ok(PyString::new(py, text).into_any()),
                None => Ok(missing(py, dtype)),
            }
        }
        TypeNum::User => match dtype.class() {
            // SAFETY: passed on.
            DTypeClass::User(class) => unsafe { user::load(py, class, dtype, src) },
            _ => unreachable!("the class of a user dtype"),
        },
        // Long doubles have no Python type of their own.
        _ => scalar(py, copied(dtype, src)?),
    }
}

/// `numpy.dtype.na_object`, or an empty text without one.
fn missing<'py>(py: Python<'py>, dtype: &DType) -> Object<'py> {
    match &dtype.vstring_params().na {
        Some(na) => attached(py, &na.object),
        None => PyString::new(py, "").into_any(),
    }
}

/// The NumPy scalar for the element of an array without dimensions.
fn scalar(py: Python<'_>, element: NdArray) -> PyResult<Object<'_>> {
    scalars::from_array0d(&array::new(py, element)?)
}

/// A copy of an element as an array without dimensions.
fn copied(dtype: &DType, src: *const u8) -> PyResult<NdArray> {
    let made = NdArray::zeros((), dtype).or_raise()?;
    let kernel = cast::get_cast(dtype, dtype, Default::default()).or_raise()?;
    // SAFETY: one element, valid according to the callers.
    unsafe { kernel.call(src, 0, made.data_ptr(), 0, 1) }.or_raise()?;
    Ok(made)
}

/// `item` of values without a plain Python type, for `ObjectRuntime::from_scalar`.
pub fn scalar_object<'py>(py: Python<'py>, value: &Scalar) -> PyResult<Object<'py>> {
    match value {
        Scalar::DateTime(value, meta) => datetime::datetime_to_object(py, *value, *meta),
        Scalar::TimeDelta(value, meta) => datetime::timedelta_to_object(py, *value, *meta),
        // SAFETY: the element of the array.
        Scalar::Void(element) => unsafe { objects::load(py, element.dtype(), element.data_ptr()) },
        Scalar::VString(_) => Ok(PyString::new(py, "").into_any()),
        _ => scalar(py, create::array(value.clone()).or_raise()?),
    }
}

/// The elements of a `U` element in native byte order, without the zeros at the end.
fn code_points(dtype: &DType, bytes: &[u8]) -> Vec<u32> {
    let swapped = !dtype.is_native();
    without_zeros(bytes, 4)
        .as_chunks()
        .0
        .iter()
        .map(|&c| {
            let c = u32::from_ne_bytes(c);
            if swapped { c.swap_bytes() } else { c }
        })
        .collect()
}

/// `bytes` up to the last item of `size` bytes that is not zero.
fn without_zeros(bytes: &[u8], size: usize) -> &[u8] {
    let end = bytes.iter().rposition(|&b| b != 0).map_or(0, |last| (last / size + 1) * size);
    &bytes[..end]
}

fn read_i64(dtype: &DType, bytes: &[u8]) -> i64 {
    let mut value = [0; 8];
    value.copy_from_slice(&bytes[..8]);
    let value = i64::from_ne_bytes(value);
    if dtype.is_native() { value } else { value.swap_bytes() }
}

/// `VOID_getitem`
///
/// # Safety
/// `src` must hold an element of `dtype`.
unsafe fn load_void<'py>(py: Python<'py>, dtype: &DType, src: *const u8) -> PyResult<Object<'py>> {
    if let Some(fields) = dtype.fields() {
        let values = fields
            .iter()
            // SAFETY: fields lie inside of the element.
            .map(|f| unsafe { objects::load(py, &f.dtype, src.add(f.offset)) })
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(PyTuple::new(py, values)?.into_any());
    }
    if dtype.subarray_parts().is_some() {
        // SAFETY: the view ends before this function does, and it is only read.
        let view = unsafe { subarray(dtype, src.cast_mut(), false)? };
        return array::new(py, view.copy().or_raise()?);
    }
    // SAFETY: the caller promises an element.
    let bytes = unsafe { slice::from_raw_parts(src, dtype.itemsize()) };
    Ok(PyBytes::new(py, bytes).into_any())
}

/// [`load`] for an element of an array or a part of it. What has a shape becomes a view of `owner`.
///
/// # Safety
/// `at` must hold an element of `dtype` inside of an element of `handle`, the array of `owner`.
pub unsafe fn load_part<'py>(
    owner: &Object<'py>,
    handle: &NdArray,
    dtype: &DType,
    at: *const u8,
) -> PyResult<Object<'py>> {
    let py = owner.py();
    if let Some(fields) = dtype.fields().filter(|_| dtype.num() == TypeNum::Void) {
        let values = fields
            .iter()
            // SAFETY: fields lie inside of the element.
            .map(|f| unsafe { load_part(owner, handle, &f.dtype, at.add(f.offset)) })
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(PyTuple::new(py, values)?.into_any());
    }
    let (base, shape) = dtype.array_parts();
    if !shape.is_empty() {
        let (shape, strides) = part_layout(&shape, base)?;
        // SAFETY: the element consists of these.
        let part = unsafe { handle.view_raw(at.cast_mut(), base.clone(), shape, strides) };
        return array::create(py, &array::NDARRAY.get(py)?, part, None, Some(owner.clone()));
    }
    // SAFETY: passed on.
    unsafe { objects::load(py, dtype, at) }
}

/// Shape and strides of the array that an element with these dimensions is.
fn part_layout(shape: &[usize], base: &DType) -> PyResult<(Dims, Strides)> {
    let shape = with_subarray(&[], shape).or_raise()?;
    checked_nbytes(&shape, base.itemsize()).or_raise()?;
    let strides = c_strides(&shape, base.itemsize());
    Ok((shape, strides))
}

/// The array that an element with a shape is.
///
/// # Safety
/// `at` must hold an element of `dtype`, which has a shape, as long as the result lives.
unsafe fn subarray(dtype: &DType, at: *mut u8, writeable: bool) -> PyResult<NdArray> {
    let (base, shape) = dtype.array_parts();
    let (shape, strides) = part_layout(&shape, base)?;
    // SAFETY: the memory is that of the element.
    unsafe {
        let storage = Storage::foreign(at, dtype.itemsize(), writeable, Box::new(()));
        let storage = if base.is_refcounted() { storage.with_references(base) } else { storage };
        Ok(NdArray::from_raw_parts(storage, at, base.clone(), shape, strides, writeable))
    }
}

/// `arr[()] = object` for the element at `dst`: `ObjectRuntime::store`.
///
/// # Safety
/// `dst` must hold an element of `dtype`.
pub unsafe fn store(object: &Object<'_>, dtype: &DType, dst: *mut u8) -> PyResult<()> {
    // SAFETY: the caller promises an element. It is written after all Python code ran.
    let element = || unsafe { slice::from_raw_parts_mut(dst, dtype.itemsize()) };
    let py = object.py();
    match dtype.num() {
        TypeNum::LongDouble => {
            let value = to_long_double(&innermost(object)?)?;
            write_doubles(dtype, element(), &[value]);
        }
        TypeNum::CLongDouble => {
            let object = innermost(object)?;
            let mut value = [0u8; 16];
            // SAFETY: a complex number of two doubles, like a complex long double here.
            unsafe { objects::store(&object, &DType::C128, value.as_mut_ptr())? };
            let part = |i: usize| {
                f64::from_bits(u64::from_ne_bytes(std::array::from_fn(|k| value[8 * i + k])))
            };
            write_doubles(dtype, element(), &[part(0), part(1)]);
        }
        TypeNum::String => {
            let bytes = to_bytes(&innermost(object)?)?;
            let bytes = bytes.as_bytes();
            let to = element();
            let len = bytes.len().min(to.len());
            to[..len].copy_from_slice(&bytes[..len]);
            to[len..].fill(0);
        }
        TypeNum::Unicode => {
            let text = to_text(&innermost(object)?)?;
            let len = text.len()?;
            for (i, to) in element().as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let c = match i < len {
                    // SAFETY: the index is in range.
                    true => unsafe { ffi::PyUnicode_ReadChar(text.as_ptr(), i as isize) },
                    false => 0,
                };
                let c = if dtype.is_native() { c } else { c.swap_bytes() };
                to.copy_from_slice(&c.to_ne_bytes());
            }
        }
        TypeNum::DateTime | TypeNum::TimeDelta => {
            let convert = match dtype.num() {
                TypeNum::DateTime => datetime::datetime_from_object,
                _ => datetime::timedelta_from_object,
            };
            let (value, _) = convert(object, Some(dtype.datetime_meta()), Casting::SameKind)?;
            let value = if dtype.is_native() { value } else { value.swap_bytes() };
            element().copy_from_slice(&value.to_ne_bytes());
        }
        TypeNum::VString => {
            let params = dtype.vstring_params();
            if let Some(na) = &params.na
                && same_attachment(py, &super::attach(object), &na.object)
            {
                // SAFETY: passed on.
                unsafe { vstring::set(dst, None) };
                return Ok(());
            }
            let text = stringdtype::text_of(object, !params.no_coerce)?;
            // SAFETY: passed on; the text belongs to the object.
            unsafe { vstring::set(dst, Some(text.to_str()?)) };
        }
        // SAFETY: passed on.
        TypeNum::Void => unsafe { store_void(object, dtype, dst)? },
        TypeNum::User => match dtype.class() {
            // SAFETY: passed on.
            DTypeClass::User(class) => unsafe { user::store(object, class, dtype, dst)? },
            _ => unreachable!("the class of a user dtype"),
        },
        // SAFETY: passed on; `objects` knows all other types.
        _ => return unsafe { objects::store(object, dtype, dst) },
    }
    Ok(())
}

fn write_doubles(dtype: &DType, to: &mut [u8], values: &[f64]) {
    for (to, value) in to.as_chunks_mut().0.iter_mut().zip(values) {
        let bits = value.to_bits();
        let bits = if dtype.is_native() { bits } else { bits.swap_bytes() };
        *to = bits.to_ne_bytes();
    }
}

/// The scalar in an array without dimensions, also through several layers of such arrays with
/// objects (`convert_to_scalar_and_retry`).
fn innermost<'py>(object: &Object<'py>) -> PyResult<Object<'py>> {
    let mut object = object.clone();
    for _ in 0..10_000 {
        let Some(handle) = array::extract(&object).filter(|a| a.ndim() == 0) else {
            return Ok(object);
        };
        let scalar = scalars::from_array0d(&object)?;
        if handle.dtype().num() != TypeNum::Object && array::is_array(&scalar) {
            // An element without a scalar type of its own.
            return natural(object.py(), &handle);
        }
        object = scalar;
    }
    Err(PyRecursionError::new_err("arrays inside of arrays without an end"))
}

/// The element of an array as an object that is no NumPy scalar.
fn natural<'py>(py: Python<'py>, handle: &NdArray) -> PyResult<Object<'py>> {
    let plain = match handle.dtype().num() {
        TypeNum::LongDouble => handle.astype(&DType::F64).or_raise()?,
        TypeNum::CLongDouble => handle.astype(&DType::C128).or_raise()?,
        _ => handle.clone(),
    };
    // SAFETY: the element of the array.
    unsafe { objects::load(py, plain.dtype(), plain.data_ptr()) }
}

/// `string_to_long_double`: like `float(object)`, with the messages of C for strings.
fn to_long_double(object: &Object<'_>) -> PyResult<f64> {
    if object.is_instance_of::<PyInt>() && !object.is_instance_of::<PyBool>() {
        // The nearest double: a long double is one here.
        // SAFETY: a valid object.
        let value = unsafe { ffi::PyLong_AsDouble(object.as_ptr()) };
        if value == -1.0 && PyErr::take(object.py()).is_some() {
            let what = "overflow encountered in conversion from python long";
            warn(object.py(), Category::Runtime, what)?;
            let negative = object.lt(0)?;
            return Ok(if negative { f64::NEG_INFINITY } else { f64::INFINITY });
        }
        return Ok(value);
    }
    if let Ok(text) = object.cast::<PyString>() {
        return cast::long_double_from_str(text.to_str()?.as_bytes()).or_raise();
    }
    if let Ok(bytes) = object.cast::<PyBytes>() {
        return cast::long_double_from_str(bytes.as_bytes()).or_raise();
    }
    if let Ok(float) = object.cast_exact::<PyFloat>() {
        return Ok(float.value());
    }
    if object.is_none() {
        return Ok(f64::NAN);
    }
    // SAFETY: a valid object; the call returns a new reference or fails.
    let float =
        unsafe { Bound::from_owned_ptr_or_err(object.py(), ffi::PyNumber_Float(object.as_ptr()))? };
    float.extract()
}

/// `PySequence_NoString_Check`
fn refuse_sequence(object: &Object<'_>) -> PyResult<()> {
    // SAFETY: a valid object.
    let is_sequence = unsafe { ffi::PySequence_Check(object.as_ptr()) } != 0
        && !object.is_instance_of::<PyString>()
        && !object.is_instance_of::<PyBytes>()
        && !(array::extract(object).is_some_and(|a| a.ndim() == 0));
    match is_sequence {
        true => Err(PyValueError::new_err("setting an array element with a sequence")),
        false => Ok(()),
    }
}

/// `STRING_setitem`
fn to_bytes<'py>(object: &Object<'py>) -> PyResult<Bound<'py, PyBytes>> {
    refuse_sequence(object)?;
    if let Ok(bytes) = object.cast_exact::<PyBytes>() {
        return Ok(bytes.clone());
    }
    let py = object.py();
    let text;
    // SAFETY: valid objects; the calls return new references or fail.
    let made = unsafe {
        if object.is_instance_of::<PyBytes>() {
            ffi::PyObject_Bytes(object.as_ptr())
        } else if object.is_instance_of::<PyString>() {
            ffi::PyUnicode_AsASCIIString(object.as_ptr())
        } else {
            text = object.str()?;
            ffi::PyUnicode_AsASCIIString(text.as_ptr())
        }
    };
    // SAFETY: a new reference, or null with an exception.
    Ok(unsafe { Bound::from_owned_ptr_or_err(py, made)? }.cast_into()?)
}

/// `UNICODE_setitem`
fn to_text<'py>(object: &Object<'py>) -> PyResult<Bound<'py, PyString>> {
    refuse_sequence(object)?;
    if let Ok(bytes) = object.cast::<PyBytes>() {
        return PyString::from_encoded_object(bytes, Some(c"ASCII"), Some(c"strict"));
    }
    object.str()
}

/// `VOID_setitem`
///
/// # Safety
/// `dst` must hold an element of `dtype`.
unsafe fn store_void(object: &Object<'_>, dtype: &DType, dst: *mut u8) -> PyResult<()> {
    if let Some(fields) = dtype.fields() {
        let source = match array::extract(object) {
            Some(source) => Some(source),
            None if scalar_types::VOID.is_instance(object) => Some(coerce::to_array(object, None)?),
            None => None,
        };
        if let Some(source) = source {
            if source.size() != 1 {
                return Err(PyValueError::new_err("setting an array element with a sequence."));
            }
            // SAFETY: two elements.
            return unsafe { cast::cast_raw(source.dtype(), dtype, source.data_ptr(), dst) }
                .or_raise();
        }
        let items = object.cast::<PyTuple>().ok();
        if let Some(items) = items
            && items.len() != fields.len()
        {
            return Err(PyValueError::new_err(format!(
                "could not assign tuple of length {} to structure with {} fields.",
                items.len(),
                fields.len()
            )));
        }
        for (i, field) in fields.iter().enumerate() {
            let item = match items {
                Some(items) => items.get_item(i)?,
                None => object.clone(),
            };
            // SAFETY: fields lie inside of the element.
            unsafe { objects::store(&item, &field.dtype, dst.add(field.offset))? };
        }
        return Ok(());
    }
    if dtype.subarray_parts().is_some() {
        // SAFETY: the view does not outlive the element.
        let view = unsafe { subarray(dtype, dst, true)? };
        return coerce::copy_object(&view, object);
    }
    let mut view = ffi::Py_buffer::new();
    // SAFETY: the buffer is released after its bytes have been copied, which can overlap the
    // element.
    unsafe {
        if ffi::PyObject_GetBuffer(object.as_ptr(), &mut view, ffi::PyBUF_SIMPLE) != 0 {
            return Err(PyErr::fetch(object.py()));
        }
        let len = (view.len as usize).min(dtype.itemsize());
        if len > 0 {
            dst.copy_from(view.buf.cast(), len);
        }
        dst.add(len).write_bytes(0, dtype.itemsize() - len);
        ffi::PyBuffer_Release(&mut view);
    }
    Ok(())
}
