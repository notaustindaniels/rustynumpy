//! Basic object protocol of arrays (`arrayobject.c`, `strfuncs.c`,
//! `sequence.c`).

use super::ctors::{Layout, Memory, Options, allocate, fill_none, view_memory};
use super::{ArrayObject, ctors};
use crate::descr::construct::from_object;
use crate::prelude::*;
use crate::support::convert::{Chunk, buffer_arg, optional_shape_arg, order_arg, shape_arg};
use crate::support::{deprecated, runtime_warning};
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use rustynumpy_core::{dims, transfer};
use std::ffi::c_int;
use std::ptr::null_mut;

/// `ndarray(shape, dtype=None, buffer=None, offset=0, strides=None, order=None)`
pub fn new<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = cls.py();
    let ([shape], [dtype, buffer, offset, strides, order]) = args.parse_required(
        "ndarray",
        ["shape"],
        ["|dtype", "|buffer", "|offset", "|strides", "|order"],
    )?;
    let mut shape = shape_arg(shape)?;
    let descr = match dtype.filter(|dtype| !dtype.is_none()) {
        Some(dtype) => from_object(dtype, false)?,
        None => PyDescr::builtin(py, TypeNum::Double),
    };
    let buffer = buffer_arg(buffer)?;
    let offset = offset.map_or(Ok(0), |offset| offset.extract::<i64>())? as isize;
    let strides = optional_shape_arg(strides)?;
    let fortran = order_arg(order, Order::C)? == Order::F;
    let itemsize = descr.dtype().itemsize() as isize;
    if let Some(strides) = &strides {
        if strides.len() != shape.len() {
            return Err(PyValueError::new_err(
                "strides, if given, must be the same length as shape",
            ));
        }
        let (nbytes, offset) = buffer
            .as_ref()
            .map_or((0, 0), |buffer| (buffer.len as isize, offset));
        if !strides_fit(itemsize, nbytes, offset, &shape, strides) {
            return Err(PyValueError::new_err(
                "strides is incompatible with shape of requested array and size of buffer",
            ));
        }
    }
    let Some(Chunk {
        data,
        len,
        writeable,
        base,
    }) = buffer
    else {
        let layout = match &strides {
            Some(strides) => Layout::Strides(strides),
            None => Layout::fortran(fortran),
        };
        let options = Options {
            subtype: Some(cls),
            allow_empty_string: true,
            ..Options::default()
        };
        let array = allocate(py, descr.dtype(), &shape, layout, options)?;
        fill_none(&array)?;
        return Ok(array.into_any());
    };
    if descr.dtype().num() == TypeNum::VString {
        return Err(PyTypeError::new_err(format!(
            "cannot create a {} array from a buffer",
            descr.str()?
        )));
    }
    if shape[..] == [-1] {
        if itemsize == 0 {
            return Err(PyValueError::new_err("itemsize cannot be zero in type"));
        }
        shape[0] = (len as isize - offset) / itemsize;
    } else if strides.is_none()
        && (len as isize)
            < offset.saturating_add(
                itemsize.saturating_mul(dims::checked_product(&shape).unwrap_or(isize::MAX)),
            )
    {
        return Err(PyTypeError::new_err(
            "buffer is too small for requested array",
        ));
    }
    let mut flags = ArrayFlags::NONE;
    flags.set(ArrayFlags::WRITEABLE, writeable);
    flags.set(ArrayFlags::F_CONTIGUOUS, fortran);
    let memory = Memory {
        data: data.wrapping_offset(offset),
        strides: strides.as_deref(),
        flags,
        base: Some(base),
        subtype: Some(cls),
        finalize: None,
    };
    // SAFETY: the size of the buffer was checked, and the base keeps it alive.
    unsafe { view_memory(&descr, &shape, memory).map(Bound::into_any) }
}

/// Whether an array with this layout stays inside a buffer of `nbytes` in which
/// it starts at `offset` (`PyArray_CheckStrides`). With `nbytes` 0 the buffer is
/// just large enough for a contiguous array.
pub fn strides_fit(
    itemsize: isize,
    nbytes: isize,
    offset: isize,
    shape: &[isize],
    strides: &[isize],
) -> bool {
    let nbytes = match nbytes {
        0 => match dims::checked_product(shape).and_then(|n| n.checked_mul(itemsize)) {
            Some(n) => n,
            None => return false,
        },
        n => n,
    };
    let (mut low, mut high) = (0isize, 0isize);
    for (&n, &stride) in shape.iter().zip(strides) {
        if n == 0 {
            // Without elements nothing is out of bounds.
            return true;
        }
        let Some(extent) = (n - 1).checked_mul(stride) else {
            return false;
        };
        let bound = if extent < 0 { &mut low } else { &mut high };
        match bound.checked_add(extent) {
            Some(sum) => *bound = sum,
            None => return false,
        }
    }
    high.checked_add(itemsize)
        .is_some_and(|end| end <= nbytes - offset)
        && low >= -offset
}

/// `repr(arr)`, done by `numpy._core.arrayprint`.
pub fn repr<'py>(array: &Arr<'py>) -> PyResult<Obj<'py>> {
    imported!(array.py(), "._core.arrayprint", "_default_array_repr")?.call1((array,))
}

pub fn str<'py>(array: &Arr<'py>) -> PyResult<Obj<'py>> {
    imported!(array.py(), "._core.arrayprint", "_default_array_str")?.call1((array,))
}

pub fn iter<'py>(array: &Arr<'py>) -> PyResult<Obj<'py>> {
    if array.ndim() == 0 {
        return Err(PyTypeError::new_err("iteration over a 0-d array"));
    }
    // SAFETY: returns a new reference or fails.
    unsafe { Bound::from_owned_ptr_or_err(array.py(), ffi::PySeqIter_New(array.as_ptr())) }
}

pub fn len(array: &Arr<'_>) -> PyResult<usize> {
    match array.dims() {
        [] => Err(PyTypeError::new_err("len() of unsized object")),
        [n, ..] => Ok(*n as usize),
    }
}

/// `value in arr`
pub fn contains(array: &Arr<'_>, value: &Obj<'_>) -> PyResult<bool> {
    let equal = ctors::ensure_any_array(&array.as_any().rich_compare(value, CompareOp::Eq)?)?;
    equal.call_method0(intern!(array.py(), "any"))?.is_truthy()
}

/// `PyArray_FailUnlessWriteable`
#[inline]
pub fn require_writeable(array: &Arr<'_>, name: &str) -> PyResult<()> {
    let flags = array.flags();
    if !flags.contains(ArrayFlags::WRITEABLE) {
        return Err(PyValueError::new_err(format!("{name} is read-only")));
    }
    might_be_written(array)
}

/// Warns once about writing to the result of `np.broadcast_arrays`
/// (`array_might_be_written`). For functions of the engine that check themselves whether an
/// array is writeable: they cannot tell the array object that there was a warning.
#[inline]
pub fn might_be_written(array: &Arr<'_>) -> PyResult<()> {
    if array.flags().contains(ArrayFlags::WARN_ON_WRITE) {
        warn_on_write(array)?;
    }
    Ok(())
}

/// Whether the `WRITEABLE` flag of an array may be set (`_IsWriteable`): not if
/// it is a view of memory that is read-only.
pub fn can_be_writeable(array: &Arr<'_>) -> bool {
    let mut array = array.clone();
    let mut first = true;
    loop {
        if !first && array.flags().contains(ArrayFlags::WRITEABLE) {
            return true;
        }
        let base = match array.base() {
            Some(base) if !array.flags().contains(ArrayFlags::OWNDATA) => base.clone(),
            // Memory of its own, or from C code that knows what it is doing.
            _ => return first,
        };
        first = false;
        match base.cast_into::<PyArray>() {
            Ok(base) => array = base,
            Err(err) => return buffer_is_writeable(&err.into_inner()),
        }
    }
}

fn buffer_is_writeable(obj: &Obj<'_>) -> bool {
    let mut view = ffi::Py_buffer::new();
    // SAFETY: the view is only released if the call succeeds.
    unsafe {
        if ffi::PyObject_GetBuffer(
            obj.as_ptr(),
            &mut view,
            ffi::PyBUF_WRITABLE | ffi::PyBUF_SIMPLE,
        ) < 0
        {
            ffi::PyErr_Clear();
            return false;
        }
        ffi::PyBuffer_Release(&mut view);
    }
    true
}

#[cold]
fn warn_on_write(array: &Arr<'_>) -> PyResult<()> {
    deprecated(
        array.py(),
        "Numpy has detected that you (may be) writing to an array with\n\
         overlapping memory from np.broadcast_arrays. If this is intentional\n\
         set the WRITEABLE flag True or make a copy immediately before writing.",
    )?;
    let mut array = array.clone();
    loop {
        array.set_flag(ArrayFlags::WARN_ON_WRITE, false);
        match array
            .base()
            .and_then(|base| base.cast::<PyArray>().ok())
            .cloned()
        {
            Some(base) => array = base,
            None => return Ok(()),
        }
    }
}

/// Makes `copy` a temporary stand-in for `base`, which cannot be written to
/// until the copy is written back (`PyArray_SetWritebackIfCopyBase`).
pub fn set_writeback_base<'py>(copy: &Arr<'py>, base: &Arr<'py>) -> PyResult<()> {
    if copy.base().is_some() {
        return Err(PyValueError::new_err(
            "Cannot set array with existing base to WRITEBACKIFCOPY",
        ));
    }
    base.require_writeable("WRITEBACKIFCOPY base")?;
    if base.flags().contains(ArrayFlags::WARN_ON_WRITE) {
        copy.set_flag(ArrayFlags::WARN_ON_WRITE, true);
    }
    // SAFETY: the array takes over a new reference. Unlike the base of a view,
    // this must be the very object the copy was made for.
    unsafe { (*copy.as_array_ptr()).base = base.clone().into_ptr() };
    copy.set_flag(ArrayFlags::WRITEBACKIFCOPY, true);
    base.set_flag(ArrayFlags::WRITEABLE, false);
    Ok(())
}

/// Writes a temporary copy back to the array it was made for
/// (`PyArray_ResolveWritebackIfCopy`). Returns whether there was anything to do.
pub fn resolve_writeback(array: &Arr<'_>) -> PyResult<bool> {
    // SAFETY: a live array.
    unsafe { resolve_writeback_raw(array.py(), array.as_array_ptr()) }
}

/// # Safety
/// `obj` must point to an array whose fields are intact; it is not used as a
/// Python object.
unsafe fn resolve_writeback_raw(py: Python<'_>, obj: *mut ArrayObject) -> PyResult<bool> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if (*obj).base.is_null() || !ArrayFlags((*obj).flags).contains(ArrayFlags::WRITEBACKIFCOPY)
        {
            return Ok(false);
        }
        (*obj).flags &= !ArrayFlags::WRITEBACKIFCOPY.0;
        let base = std::mem::replace(&mut (*obj).base, null_mut());
        let base = Bound::from_owned_ptr(py, base).cast_into_unchecked::<PyArray>();
        base.set_flag(ArrayFlags::WRITEABLE, true);
        let nd = (*obj).nd as usize;
        let (shape, strides) = match nd {
            0 => (&[][..], &[][..]),
            nd => (
                std::slice::from_raw_parts((*obj).dimensions, nd),
                std::slice::from_raw_parts((*obj).strides, nd),
            ),
        };
        let descr = Borrowed::from_ptr(py, (*obj).descr).cast_unchecked::<PyDescr>();
        let src = RawArray::new((*obj).data, shape, strides, descr.dtype().clone(), false);
        transfer::assign_array(&base.raw(), &src, None, Casting::Unsafe).or_raise()?;
    }
    Ok(true)
}

/// Gives up on writing a copy back (`PyArray_DiscardWritebackIfCopy`).
pub fn discard_writeback(array: &Arr<'_>) {
    if !array.flags().contains(ArrayFlags::WRITEBACKIFCOPY) {
        return;
    }
    if let Some(base) = array.base().and_then(|base| base.cast::<PyArray>().ok()) {
        base.set_flag(ArrayFlags::WRITEABLE, true);
    }
    array.set_flag(ArrayFlags::WRITEBACKIFCOPY, false);
    // SAFETY: the array gives up its reference.
    unsafe {
        let base = std::mem::replace(&mut (*array.as_array_ptr()).base, null_mut());
        ffi::Py_XDECREF(base);
    }
}

/// Frees what `memoryview`s of an array needed.
///
/// # Safety
/// Only during deallocation.
pub unsafe fn release_buffer_info(array: *mut ArrayObject) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let info = std::mem::replace(&mut (*array).buffer_info, null_mut());
        if !info.is_null() {
            super::buffer::release_info(info);
        }
    }
}

/// Handles copies that were never written back while they are deallocated.
///
/// # Safety
/// Only during deallocation, while all fields are intact.
pub unsafe fn finish_writeback(py: Python<'_>, array: *mut ArrayObject) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if (*array).flags & ArrayFlags::WRITEBACKIFCOPY.0 as c_int == 0 {
            return;
        }
        let result = runtime_warning(
            py,
            "WRITEBACKIFCOPY detected in clearing of array.  Required call to PyArray_ResolveWritebackIfCopy or \
             PyArray_DiscardWritebackIfCopy is missing.",
        );
        if let Err(err) = result.and_then(|()| resolve_writeback_raw(py, array).map(|_| ())) {
            err.write_unraisable(py, None);
        }
    }
}
