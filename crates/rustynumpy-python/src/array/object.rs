//! Basic object protocol of arrays (`arrayobject.c`, `strfuncs.c`,
//! `sequence.c`).

use super::ArrayObject;
use super::ctors::{Layout, Memory, Options, allocate, fill_none, view_memory, without_memory};
use crate::descr::construct::optional_descr;
use crate::prelude::*;
use crate::support::convert::{
    Chunk, buffer_arg, optional_shape_arg, order_arg, parsed_long_long, shape_arg,
};
use crate::support::{View, deprecated, runtime_warning, warn_hook};
use pyo3::exceptions::{PyTypeError, PyValueError};
use rustynumpy_core::alloc::allocation_size;
use rustynumpy_core::raw::{WRITE_WARNING, strides_for};
use rustynumpy_core::shape::strides_fit;
use rustynumpy_core::warn::{WarningKind, with_hook};
use rustynumpy_core::{dims, transfer};
use std::cell::Cell;
use std::ffi::c_int;
use std::ptr::null_mut;

/// `ndarray(shape, dtype=None, buffer=None, offset=0, strides=None, order=None)`
/// (`array_new`)
pub fn new<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = cls.py();
    let (shape, descr, buffer, offset, strides, order) = args.parse_c_with(
        "ndarray",
        ["shape"],
        ["dtype", "buffer", "offset", "strides", "order"],
        |[shape], [dtype, buffer, offset, strides, order]| {
            Ok((
                shape_arg(shape?)?,
                optional_descr(dtype)?,
                buffer_arg(buffer)?,
                offset.map_or(Ok(0), parsed_long_long)? as isize,
                optional_shape_arg(strides)?,
                order_arg(order, Order::C)?,
            ))
        },
    )?;
    let descr = descr.unwrap_or_else(|| PyDescr::builtin(py, TypeNum::Double));
    let order = match order {
        Order::F => Order::F,
        _ => Order::C,
    };
    // To NumPy, one at the address 0 is none.
    let buffer = buffer.filter(|buffer| !buffer.data.is_null());
    let itemsize = descr.dtype().itemsize();
    if let Some(strides) = &strides {
        if strides.len() != shape.len() {
            return Err(PyValueError::new_err(
                "strides, if given, must be the same length as shape",
            ));
        }
        // No memory stands for as much as an array without gaps needs.
        let (nbytes, offset) = match &buffer {
            Some(buffer) if buffer.len != 0 => (buffer.len as isize, offset),
            Some(_) => (nbytes_of(&shape, itemsize), offset),
            None => (nbytes_of(&shape, itemsize), 0),
        };
        let memory = offset.wrapping_neg()..nbytes.wrapping_sub(offset);
        if !strides_fit(&shape, strides, itemsize, memory) {
            return Err(PyValueError::new_err(
                "strides is incompatible with shape of requested array and size of buffer",
            ));
        }
    }
    let strides = strides.filter(|strides| !strides.is_empty());
    match buffer {
        Some(buffer) => over_buffer(cls, &descr, shape, buffer, offset, strides, order),
        None => {
            let is_element = |(&len, &stride): (&isize, &isize)| {
                len == 1 || itemsize == 0 || stride % itemsize as isize == 0
            };
            if let Some(strides) = &strides
                && descr.dtype().has_refs()
                && !shape.contains(&0)
                && !shape.iter().zip(strides).all(is_element)
            {
                return Err(PyValueError::new_err(
                    "strides is not compatible with the references in memory",
                ));
            }
            let layout = match &strides {
                Some(strides) => Layout::Strides(strides),
                None => Layout::fortran(order == Order::F),
            };
            let options = Options {
                subtype: Some(cls),
                allow_empty_string: true,
                ..Options::default()
            };
            let array = allocate(py, descr.dtype(), &shape, layout, options)?;
            fill_none(&array)?;
            Ok(array.into_any())
        }
    }
}

/// The number of bytes of an array, whether it can exist or not.
fn nbytes_of(shape: &[isize], itemsize: usize) -> isize {
    dims::product(shape).wrapping_mul(itemsize as isize)
}

/// The part of [`new`] for a buffer.
fn over_buffer<'py>(
    cls: &Bound<'py, PyType>,
    descr: &Descr<'py>,
    mut shape: Dims,
    buffer: Chunk<'py>,
    offset: isize,
    strides: Option<Dims>,
    order: Order,
) -> PyResult<Obj<'py>> {
    let dtype = descr.dtype();
    let itemsize = dtype.itemsize();
    if dtype.num() == TypeNum::VString {
        return Err(PyTypeError::new_err(format!(
            "cannot create a {} array from a buffer",
            descr.str()?
        )));
    }
    let len = buffer.len as isize;
    let too_small = || PyTypeError::new_err("buffer is too small for requested array");
    if shape[..] == [-1] {
        if itemsize == 0 {
            // NumPy crashes.
            return Err(PyValueError::new_err("itemsize cannot be zero in type"));
        }
        shape[0] = len.wrapping_sub(offset) / itemsize as isize;
    } else if strides.is_none() && len < offset.wrapping_add(nbytes_of(&shape, itemsize)) {
        return Err(too_small());
    }

    // NumPy does not look any closer, and has arrays outside of the buffer with a negative
    // offset, with strides for an empty buffer, and with strides and the shape -1.
    let nbytes = allocation_size(&shape, itemsize).or_raise()?;
    let memory = offset.wrapping_neg()..len.wrapping_sub(offset);
    let whole;
    let steps = match &strides {
        Some(strides) => strides,
        None => {
            whole = strides_for(&shape, itemsize, order);
            &whole
        }
    };
    if nbytes > 0 && !strides_fit(&shape, steps, itemsize, memory) {
        return Err(too_small());
    }
    if nbytes > 0 && dtype.has_refs() && !has_valid_objects(&buffer.base, dtype, offset, steps) {
        return Err(PyValueError::new_err(
            "cannot create an OBJECT array from memory buffer",
        ));
    }

    let hold = buffer.hold;
    let mut flags = ArrayFlags::NONE;
    flags.set(ArrayFlags::WRITEABLE, buffer.writeable);
    flags.set(ArrayFlags::F_CONTIGUOUS, order == Order::F);
    let memory = Memory {
        data: buffer.data.wrapping_offset(offset),
        strides: strides.as_deref(),
        flags,
        base: Some(buffer.base),
        subtype: Some(cls),
        finalize: None,
    };
    if memory.data.is_null() {
        return without_memory(descr, &shape, memory, true).map(Bound::into_any);
    }
    // SAFETY: all elements lie in the buffer, which the base keeps alive.
    let array = unsafe { view_memory(descr, &shape, memory)? };
    hold.while_alive(&array);
    Ok(array.into_any())
}

/// Whether the elements of an array in the memory of `owner` are valid although they contain
/// references. Either they are such as this has itself, or there is nothing but zeros in a `bytes`
/// object, which nobody can change. They must not be empty.
pub fn has_valid_objects(owner: &Obj<'_>, dtype: &DType, offset: isize, strides: &[isize]) -> bool {
    if let Ok(bytes) = owner.cast_exact::<PyBytes>() {
        return bytes.as_bytes().iter().all(|&byte| byte == 0);
    }
    let itemsize = dtype.itemsize() as isize;
    let is_same_dtype = owner
        .cast::<PyArray>()
        .is_ok_and(|owner| owner.dtype() == dtype);
    let mut steps = strides.iter().chain([&offset]);
    is_same_dtype && steps.all(|step| step % itemsize == 0)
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
/// (`array_might_be_written`), before a function of the engine that does not do so.
#[inline]
pub fn might_be_written(array: &Arr<'_>) -> PyResult<()> {
    let flags = array.flags();
    if flags.contains(ArrayFlags::WARN_ON_WRITE | ArrayFlags::WRITEABLE) {
        warn_on_write(array)?;
    }
    Ok(())
}

/// Runs a function of the engine that may give this warning when it comes to writing to one of
/// the arrays after the other. The engine cannot tell the array objects that this has happened.
pub fn writing_to<R>(outputs: &[&Arr<'_>], f: impl FnOnce() -> R) -> R {
    thread_local! {
        static WARNINGS: Cell<usize> = const { Cell::new(0) };
    }
    fn hook(kind: WarningKind, message: &str) -> rustynumpy_core::Result<()> {
        warn_hook(kind, message)?;
        if message == WRITE_WARNING {
            WARNINGS.set(WARNINGS.get() + 1);
        }
        Ok(())
    }
    let marked = |out: &&&Arr<'_>| out.flags().contains(ArrayFlags::WARN_ON_WRITE);
    let marked: SmallVec<[&&Arr<'_>; 4]> = outputs.iter().filter(marked).collect();
    if marked.is_empty() {
        return f();
    }
    let outer = WARNINGS.replace(0);
    let result = with_hook(hook, f);
    for out in marked.into_iter().take(WARNINGS.replace(outer)) {
        do_not_warn_again(out);
    }
    result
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
    View::of(obj, ffi::PyBUF_WRITABLE | ffi::PyBUF_SIMPLE).is_ok()
}

#[cold]
fn warn_on_write(array: &Arr<'_>) -> PyResult<()> {
    deprecated(array.py(), WRITE_WARNING)?;
    do_not_warn_again(array);
    Ok(())
}

/// Clears the flag of an array and of those that it is a view of.
fn do_not_warn_again(array: &Arr<'_>) {
    let mut next = Some(array.clone());
    while let Some(array) = next {
        array.set_flag(ArrayFlags::WARN_ON_WRITE, false);
        next = array
            .base()
            .and_then(|base| base.cast::<PyArray>().ok())
            .cloned();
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
    // SAFETY: the array has no base yet. Unlike the base of a view, this must be the very object
    // the copy was made for.
    unsafe { super::set_base(copy, base) };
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
        let base = super::take_base(py, obj).expect("there is one");
        let base = base.bind(py).cast_unchecked::<PyArray>();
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
        transfer::copy_as_flat(&base.raw(), &src, Order::C).or_raise()?;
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
    // SAFETY: the array has memory of its own.
    drop(unsafe { super::take_base(array.py(), array.as_array_ptr()) });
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
