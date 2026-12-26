//! Filling arrays from Python objects (`PyArray_Pack` in `_core/src/multiarray/array_coercion.c`,
//! `PyArray_AssignFromCache` in `ctors.c`, `PyArray_CopyObject` in `arrayobject.c`).

use std::iter::Peekable;
use std::vec::IntoIter;

use pyo3::exceptions::PyRuntimeError;
use pyo3::ffi;
use pyo3::prelude::*;
use rustynumpy_core::args::{Dims, Order, Strides};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::cast::cast_raw;
use rustynumpy_core::dtype::{DType, TypeArg, TypeNum};

use super::Request;
use super::discover::{Cache, Cached, Items, changed_length, discover};
use super::scalar::{class_of, dtype_of};
use crate::array;
use crate::runtime::{Object, OrRaise, objects};
use crate::scalars::types;

/// Write an object to an element (`PyArray_Pack`).
///
/// The dtype converts the objects it knows itself. Others go through the dtype that they have on
/// their own, so that a number of NumPy is cast like an array. Objects with `__array__` are not
/// converted.
///
/// # Safety
/// `at` must be the address of an element of `dtype`, which stays valid while Python code runs.
#[inline]
pub unsafe fn pack(value: &Object<'_>, dtype: &DType, at: *mut u8) -> PyResult<()> {
    if dtype.num() == TypeNum::Object {
        // SAFETY: passed on.
        return unsafe { objects::store(value, dtype, at) };
    }
    let own = dtype.class();
    let class = class_of(value, Some(own), false)?;
    match class {
        Some(class) if class != own => {
            let dtype_of_value = dtype_of(value, class)?;
            let made = element(&dtype_of_value, value)?;
            // SAFETY: both are single elements.
            unsafe { cast_raw(&dtype_of_value, dtype, made.data_ptr(), at) }.or_raise()
        }
        None if array::is_exact(value) && array::this(value).borrow().ndim() == 0 => {
            let array = array::this(value).handle();
            // SAFETY: both are single elements.
            unsafe { cast_raw(array.dtype(), dtype, array.data_ptr(), at) }.or_raise()
        }
        // SAFETY: passed on.
        _ => unsafe { objects::store(value, dtype, at) },
    }
}

/// A new array without dimensions that holds the value as the dtype converts it.
pub fn element(dtype: &DType, value: &Object<'_>) -> PyResult<NdArray> {
    let made = NdArray::zeros((), dtype).or_raise()?;
    // SAFETY: a new element.
    unsafe { objects::store(value, dtype, made.data_ptr())? };
    Ok(made)
}

/// Fill an array with what [`discover`] found in a sequence (`PyArray_AssignFromCache`).
///
/// `dest` has the shape that was found and can have a subarray dtype.
pub fn assign_from_cache(dest: &NdArray, cache: Cache<'_>) -> PyResult<()> {
    let mut cache = cache.into_iter().peekable();
    if let Some(first) = cache.next() {
        let dest = Dest { array: dest, simple: Simple::of(dest.dtype()) };
        dest.assign(first, 0, dest.array.data_ptr(), &mut cache)?;
    }
    match cache.next() {
        None => Ok(()),
        Some(_) => Err(PyRuntimeError::new_err(
            "Inconsistent object during array creation? Content of sequences changed (cache not \
             consumed).",
        )),
    }
}

/// The array that is filled.
struct Dest<'a> {
    array: &'a NdArray,
    simple: Simple,
}

impl Dest<'_> {
    /// Fill what `at` is the first element of, once the first `depth` axes have an index.
    fn assign<'py>(
        &self,
        part: Cached<'py>,
        depth: usize,
        at: *mut u8,
        cache: &mut Peekable<IntoIter<Cached<'py>>>,
    ) -> PyResult<()> {
        let py = part.value.py();
        let dtype = self.array.dtype();
        let (shape, strides) = (&self.array.shape()[depth..], &self.array.strides()[depth..]);
        if !part.is_sequence {
            let (shape, strides) = (Dims::from_slice(shape), Strides::from_slice(strides));
            // SAFETY: a part of the array.
            let dest = unsafe { self.array.view_raw(at, dtype.clone(), shape, strides) };
            return dest.assign(&array::this(&part.value).handle()).or_raise();
        }
        let (Some(&length), Some(&stride)) = (shape.first(), strides.first()) else {
            return Err(changed_length());
        };
        let items = Items::new(&part.value);
        for i in 0..length {
            // Python code that ran for the last item can have changed the list.
            if items.len() != length {
                return Err(changed_length());
            }
            let at = at.wrapping_offset(i as isize * stride);
            if shape.len() > 1 {
                let next = cache.next().ok_or_else(changed_length)?;
                self.assign(next, depth + 1, at, cache)?;
                continue;
            }
            let item = items.get_raw(i).ok_or_else(changed_length)?;
            // SAFETY: the list holds the item, and `at` is an element of the array.
            if unsafe { self.simple.store(item, at) } {
                continue;
            }
            // SAFETY: as above.
            let item = unsafe { Bound::from_borrowed_ptr(py, item) };
            // SAFETY: an element of the array, which nobody else can free.
            unsafe { pack(&item, dtype, at)? };
            // This was an array or like one. Lists that contain themselves come again at another
            // depth.
            cache.next_if(|next| next.converted.is(&item) && next.depth == part.depth + 1);
        }
        Ok(())
    }
}

/// Conversions that neither fail nor run Python code, for lists of numbers.
#[derive(Clone, Copy)]
pub(super) enum Simple {
    Double,
    Single,
    Long,
    Int,
    Bool,
    Other,
}

impl Simple {
    #[inline]
    pub fn of(dtype: &DType) -> Simple {
        match dtype.num() {
            _ if !dtype.is_native() => Simple::Other,
            TypeNum::Double => Simple::Double,
            TypeNum::Float => Simple::Single,
            TypeNum::Long | TypeNum::LongLong if dtype.itemsize() == 8 => Simple::Long,
            TypeNum::Int => Simple::Int,
            TypeNum::Bool => Simple::Bool,
            _ => Simple::Other,
        }
    }

    /// Write the object if it is of the type for this dtype; false if it needs the long way.
    ///
    /// # Safety
    /// `item` must be a valid object and `at` the address of an element of the dtype.
    #[inline(always)]
    pub unsafe fn store(self, item: *mut ffi::PyObject, at: *mut u8) -> bool {
        // SAFETY: the type is checked first.
        unsafe {
            let ty = ffi::Py_TYPE(item);
            match self {
                Simple::Double
                    if ty == &raw mut ffi::PyFloat_Type || ty == types::FLOAT64.as_ptr() =>
                {
                    at.cast::<f64>().write_unaligned(ffi::PyFloat_AS_DOUBLE(item));
                }
                Simple::Single if ty == &raw mut ffi::PyFloat_Type => {
                    return store_single(ffi::PyFloat_AS_DOUBLE(item), at);
                }
                Simple::Double | Simple::Single | Simple::Long | Simple::Int
                    if ty == &raw mut ffi::PyLong_Type =>
                {
                    let mut overflow = 0;
                    let value = ffi::PyLong_AsLongLongAndOverflow(item, &mut overflow);
                    if overflow != 0 {
                        return false;
                    }
                    match self {
                        Simple::Long => at.cast::<i64>().write_unaligned(value),
                        Simple::Int => match i32::try_from(value) {
                            Ok(value) => at.cast::<i32>().write_unaligned(value),
                            Err(_) => return false,
                        },
                        Simple::Double => at.cast::<f64>().write_unaligned(value as f64),
                        _ => return store_single(value as f64, at),
                    }
                }
                Simple::Bool | Simple::Double | Simple::Single | Simple::Long | Simple::Int
                    if ty == &raw mut ffi::PyBool_Type =>
                {
                    let value = item == ffi::Py_True();
                    match self {
                        Simple::Double => at.cast::<f64>().write_unaligned(value.into()),
                        Simple::Single => at.cast::<f32>().write_unaligned(value.into()),
                        Simple::Long => at.cast::<i64>().write_unaligned(value.into()),
                        Simple::Int => at.cast::<i32>().write_unaligned(value.into()),
                        _ => *at = value.into(),
                    }
                }
                _ => return false,
            }
        }
        true
    }
}

/// False for numbers that are too large, which need a warning.
///
/// # Safety
/// `at` must be the address of a `float32`.
#[inline(always)]
unsafe fn store_single(value: f64, at: *mut u8) -> bool {
    let single = value as f32;
    if single.is_infinite() && value.is_finite() {
        return false;
    }
    // SAFETY: the caller promises an element.
    unsafe { at.cast::<f32>().write_unaligned(single) };
    true
}

/// `dest[...] = value` (`PyArray_CopyObject`). The caller has checked that `dest` may be written to.
pub fn copy_object(dest: &NdArray, value: &Object<'_>) -> PyResult<()> {
    let dtype = dest.dtype();
    let request = Request::from(TypeArg::Instance(dtype.clone()));
    // There is no use for more dimensions than the array has, except that a single array may have
    // more of length one.
    let mut found = discover(value, dest.ndim(), &request, None)?;
    match &found.cache[..] {
        [] => {
            if dest.ndim() == 0 {
                // SAFETY: the only element of the array, whose memory `dest` keeps alive.
                return unsafe { pack(value, dtype, dest.data_ptr()) };
            }
            let made = NdArray::zeros((), dtype).or_raise()?;
            // SAFETY: a new element.
            unsafe { pack(value, made.dtype(), made.data_ptr())? };
            dest.assign(&made).or_raise()
        }
        [only] if !only.is_sequence => dest.assign(&array::this(&only.value).handle()).or_raise(),
        _ if found.shape[..] == *dest.shape() => {
            assign_from_cache(dest, std::mem::take(&mut found.cache))
        }
        _ => {
            let order = if dest.is_f_contiguous() { Order::F } else { Order::C };
            let made = NdArray::zeros_order(&found.shape, dtype, order).or_raise()?;
            assign_from_cache(&made, std::mem::take(&mut found.cache))?;
            dest.assign(&made).or_raise()
        }
    }
}
