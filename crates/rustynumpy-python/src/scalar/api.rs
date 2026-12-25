//! Conversions between scalars, elements and 0-d arrays (`scalarapi.c`).

use super::*;
use crate::support::to_pyerr;
use rustynumpy::dtype::Detail;
use rustynumpy::{refs, transfer};

/// Creates the array scalar for an element in memory (`PyArray_Scalar`).
///
/// Structured `void` scalars become views of `base` when one is given; all other
/// scalars copy the element. Object elements are returned as they are.
///
/// # Safety
/// `data` must point to a valid element. If `base` is given it must keep `data`
/// alive.
pub unsafe fn from_memory<'py>(data: *const u8, descr: &Descr<'py>, base: Option<&Obj<'py>>) -> PyResult<Obj<'py>> {
    let py = descr.py();
    let dtype = descr.dtype();
    let num = dtype.num();
    match num {
        // SAFETY: a bool element is one byte.
        TypeNum::Bool => return Ok(types::bool_singleton(py, unsafe { *data } != 0)),
        // SAFETY: guaranteed by the caller.
        TypeNum::Object | TypeNum::VString => return unsafe { crate::array::element::getitem(py, dtype, data) },
        // SAFETY: guaranteed by the caller.
        TypeNum::Unicode => return unsafe { new_str(descr, data) },
        // SAFETY: guaranteed by the caller.
        TypeNum::String => return unsafe { new_bytes(descr, data) },
        // SAFETY: guaranteed by the caller.
        TypeNum::Void => return unsafe { new_void(descr, data, base) },
        _ => {}
    }
    // SAFETY: the scalar's value has the element's native representation.
    unsafe {
        let ty = descr.typeobj().as_type_ptr();
        let ptr = ((*ty).tp_alloc.expect("types have tp_alloc"))(ty, 0);
        let obj = Bound::from_owned_ptr_or_err(py, ptr)?;
        if let Some(meta) = dtype.datetime_meta() {
            (*ptr.cast::<DatetimeScalarObject>()).obmeta = meta;
        }
        let native = dtype.to_native();
        transfer::cast_element(dtype, data, &native, value_ptr(ptr, num)).map_err(to_pyerr)?;
        Ok(obj)
    }
}

unsafe fn new_str<'py>(descr: &Descr<'py>, data: *const u8) -> PyResult<Obj<'py>> {
    let py = descr.py();
    // SAFETY: a valid element; `str.__new__` makes the subclass instance.
    unsafe {
        let text = crate::array::element::getitem(py, descr.dtype(), data)?;
        let ty = descr.typeobj().as_type_ptr();
        let args = PyTuple::new(py, [text])?;
        let new = (*ty).tp_new.expect("str has tp_new");
        Bound::from_owned_ptr_or_err(py, new(ty, args.as_ptr(), std::ptr::null_mut()))
    }
}

unsafe fn new_bytes<'py>(descr: &Descr<'py>, data: *const u8) -> PyResult<Obj<'py>> {
    // SAFETY: a valid element of `itemsize` bytes; a bytes object of `n` items
    // has room for `n` bytes and a terminator, which `tp_alloc` zeroed.
    unsafe {
        let bytes = std::slice::from_raw_parts(data, descr.dtype().itemsize());
        let n = bytes.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        let ty = descr.typeobj().as_type_ptr();
        let ptr = ((*ty).tp_alloc.expect("types have tp_alloc"))(ty, n as isize);
        let obj = Bound::from_owned_ptr_or_err(descr.py(), ptr)?;
        std::ptr::copy_nonoverlapping(data, ffi::PyBytes_AsString(ptr).cast(), n);
        Ok(obj)
    }
}

unsafe fn new_void<'py>(descr: &Descr<'py>, data: *const u8, base: Option<&Obj<'py>>) -> PyResult<Obj<'py>> {
    let py = descr.py();
    let dtype = descr.dtype();
    if let Detail::Subarray { .. } = dtype.detail() {
        // SAFETY: guaranteed by the caller.
        return unsafe { crate::array::element::getitem(py, dtype, data) };
    }
    // SAFETY: every field is set before the object is used. An owned copy gets
    // its own references.
    unsafe {
        let ty = descr.typeobj().as_type_ptr();
        let ptr = ((*ty).tp_alloc.expect("types have tp_alloc"))(ty, 0);
        let obj = Bound::from_owned_ptr_or_err(py, ptr)?;
        let void = ptr.cast::<VoidScalarObject>();
        (*void).obval = std::ptr::null_mut();
        (*void).base = std::ptr::null_mut();
        (*void).buffer_info = std::ptr::null_mut();
        (*void).descr = descr.clone().into_ptr();
        ffi::Py_SET_SIZE(ptr.cast(), dtype.itemsize() as isize);
        let owned = ArrayFlags::CARRAY | ArrayFlags::F_CONTIGUOUS | ArrayFlags::OWNDATA;
        (*void).flags = owned.0;
        if let (Some(base), true) = (base, dtype.has_fields()) {
            let flags = base.cast::<PyArray>().map_or(owned, |a| a.flags());
            (*void).flags = flags.without(ArrayFlags::OWNDATA).0;
            (*void).base = base.clone().into_ptr();
            (*void).obval = data.cast_mut();
            return Ok(obj);
        }
        if dtype.itemsize() > 0 {
            let copy = libc::malloc(dtype.itemsize()).cast::<u8>();
            if copy.is_null() {
                return Err(pyo3::exceptions::PyMemoryError::new_err(()));
            }
            std::ptr::copy_nonoverlapping(data, copy, dtype.itemsize());
            refs::adopt_copy(dtype, copy);
            (*void).obval = copy;
        }
        Ok(obj)
    }
}

/// The dtype of an array scalar (`PyArray_DescrFromScalar`).
pub fn descr_of<'py>(obj: &Obj<'py>) -> PyResult<Descr<'py>> {
    let py = obj.py();
    let num = typenum_of(obj)
        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("expected an array scalar"))?;
    // SAFETY: the type number determines the layout.
    unsafe {
        let dtype = match num {
            TypeNum::Void => {
                let descr = (*obj.as_ptr().cast::<VoidScalarObject>()).descr;
                return Ok(Bound::from_borrowed_ptr(py, descr).cast_into_unchecked());
            }
            TypeNum::Datetime => DType::datetime64((*obj.as_ptr().cast::<DatetimeScalarObject>()).obmeta),
            TypeNum::Timedelta => DType::timedelta64((*obj.as_ptr().cast::<DatetimeScalarObject>()).obmeta),
            TypeNum::String => DType::bytes(ffi::PyBytes_Size(obj.as_ptr()) as usize),
            TypeNum::Unicode => DType::unicode(ffi::PyUnicode_GetLength(obj.as_ptr()) as usize),
            _ => DType::builtin(num),
        };
        Ok(PyDescr::from_dtype(py, &dtype))
    }
}

/// Stores the value of an array scalar into an element of its own dtype
/// (`PyArray_ScalarAsCtype`, but for every type).
///
/// # Safety
/// `dst` must be a writable, valid or zeroed element of `descr_of(obj)`'s dtype.
pub unsafe fn write_value(obj: &Obj<'_>, dst: *mut u8) -> PyResult<()> {
    let descr = descr_of(obj)?;
    let dtype = descr.dtype();
    match dtype.num() {
        // SAFETY: guaranteed by the caller.
        TypeNum::Unicode | TypeNum::Object => unsafe { crate::array::element::setitem(dtype, obj, dst) },
        num => {
            // SAFETY: the scalar's value is a valid native element.
            unsafe { transfer::copy_element(dtype, value_ptr(obj.as_ptr(), num), dst) };
            Ok(())
        }
    }
}

/// `arr[()]`: 0-d arrays become scalars, other arrays are returned unchanged
/// (`PyArray_Return`).
pub fn unwrap_0d<'py>(array: Arr<'py>) -> PyResult<Obj<'py>> {
    if array.ndim() != 0 {
        return Ok(array.into_any());
    }
    // SAFETY: a 0-d array has exactly one element, which `array` keeps alive.
    unsafe { from_memory(array.data(), array.descr(), Some(array.as_any())) }
}
