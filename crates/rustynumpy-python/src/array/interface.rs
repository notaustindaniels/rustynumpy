//! The `__array_interface__` and `__array_struct__` protocols (`getset.c`,
//! `common.c`, `ctors.c`).

use super::ctors::{Layout, Memory, Options, allocate, from_scalar, view_memory};
use super::object::has_same_objects;
use super::{coercion, set_layout};
use crate::descr::construct::from_object;
use crate::prelude::*;
use crate::scalar;
use crate::support::convert::int_arg;
use crate::support::{View, attr};
use pyo3::exceptions::*;
use pyo3::types::PyInt;
use rustynumpy_core::dims::MAXDIMS;
use rustynumpy_core::shape::strides_fit;
use rustynumpy_core::transfer;
use std::ffi::{c_char, c_int};
use std::ops::Range;
use std::ptr::{null, null_mut};

/// What the capsule in `__array_struct__` points to.
#[repr(C)]
pub struct PyArrayInterface {
    /// The number 2, to recognise the struct.
    pub two: c_int,
    pub nd: c_int,
    pub typekind: c_char,
    pub itemsize: c_int,
    pub flags: c_int,
    pub shape: *mut isize,
    pub strides: *mut isize,
    pub data: *mut u8,
    /// Only valid if `flags` contains [`HAS_DESCR`].
    pub descr: *mut ffi::PyObject,
}

/// `NPY_ARR_HAS_DESCR`
pub const HAS_DESCR: c_int = 0x800;

/// Frees a capsule made by [`struct_`].
unsafe extern "C" fn free_struct(capsule: *mut ffi::PyObject) {
    // SAFETY: the destructor runs once, and `struct_` allocated the parts.
    unsafe {
        let inter = ffi::PyCapsule_GetPointer(capsule, null()).cast::<PyArrayInterface>();
        if inter.is_null() {
            ffi::PyErr_WriteUnraisable(capsule);
            return;
        }
        ffi::Py_XDECREF(ffi::PyCapsule_GetContext(capsule).cast());
        ffi::Py_XDECREF((*inter).descr);
        libc::free((*inter).shape.cast());
        libc::free(inter.cast());
    }
}

/// `arr.__array_struct__`
pub fn struct_<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let (nd, dtype) = (slf.ndim(), slf.dtype());
    let mut flags = slf.flags();
    if flags.contains(ArrayFlags::WARN_ON_WRITE) {
        flags = flags.without(ArrayFlags::WARN_ON_WRITE | ArrayFlags::WRITEABLE);
    }
    flags = flags.without(ArrayFlags::WRITEBACKIFCOPY | ArrayFlags::OWNDATA);
    flags.set(ArrayFlags::NOTSWAPPED, dtype.is_native());
    let mut flags = flags.0 as c_int;
    let descr = match dtype.any_fields() {
        Some(_) => slf.descr().getattr(intern!(py, "descr")).ok(),
        None => None,
    };
    if descr.is_some() {
        // This also clears the other flags, as in NumPy.
        flags &= HAS_DESCR;
    }
    // SAFETY: everything is written before use. The capsule frees the struct and
    // keeps the array alive, whose memory it describes.
    unsafe {
        let mut shape = null_mut::<isize>();
        if nd > 0 {
            shape = libc::malloc(2 * nd * size_of::<isize>()).cast();
            if shape.is_null() {
                return Err(PyMemoryError::new_err(()));
            }
            shape.copy_from_nonoverlapping(slf.dims().as_ptr(), nd);
            shape
                .add(nd)
                .copy_from_nonoverlapping(slf.strides().as_ptr(), nd);
        }
        let inter = libc::malloc(size_of::<PyArrayInterface>()).cast::<PyArrayInterface>();
        if inter.is_null() {
            libc::free(shape.cast());
            return Err(PyMemoryError::new_err(()));
        }
        inter.write(PyArrayInterface {
            two: 2,
            nd: nd as c_int,
            typekind: dtype.kind() as c_char,
            itemsize: dtype.itemsize() as c_int,
            flags,
            shape,
            strides: if nd > 0 { shape.add(nd) } else { null_mut() },
            data: slf.data(),
            descr: descr.map_or(null_mut(), Bound::into_ptr),
        });
        let capsule = ffi::PyCapsule_New(inter.cast(), null(), Some(free_struct));
        let capsule = Bound::from_owned_ptr_or_err(py, capsule)?;
        ffi::PyCapsule_SetContext(capsule.as_ptr(), slf.clone().into_ptr().cast());
        Ok(capsule)
    }
}

/// The dict of the array interface, version 3 (`build_array_interface`).
fn describe<'py>(
    descr: &Descr<'py>,
    (address, readonly): (usize, bool),
    strides: Obj<'py>,
    shape: &[isize],
) -> PyResult<Obj<'py>> {
    let py = descr.py();
    let dict = PyDict::new(py);
    dict.set_item(intern!(py, "data"), (address, readonly))?;
    dict.set_item(intern!(py, "strides"), strides)?;
    let typestr = descr.getattr(intern!(py, "str"))?;
    let fields = match descr.getattr(intern!(py, "descr")) {
        Ok(fields) => fields,
        // Something that a list of fields cannot express.
        Err(_) => PyList::new(py, [("", &typestr)])?.into_any(),
    };
    dict.set_item(intern!(py, "descr"), fields)?;
    dict.set_item(intern!(py, "typestr"), typestr)?;
    dict.set_item(intern!(py, "shape"), PyTuple::new(py, shape)?)?;
    dict.set_item(intern!(py, "version"), 3)?;
    Ok(dict.into_any())
}

/// `arr.__array_interface__`
pub fn interface<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let flags = slf.flags();
    let writeable =
        flags.contains(ArrayFlags::WRITEABLE) && !flags.contains(ArrayFlags::WARN_ON_WRITE);
    let strides = match flags.contains(ArrayFlags::C_CONTIGUOUS) {
        true => py.None().into_bound(py),
        false => PyTuple::new(py, slf.strides())?.into_any(),
    };
    describe(
        slf.descr(),
        (slf.data() as usize, !writeable),
        strides,
        slf.dims(),
    )
}

/// `scalar.__array_struct__`
pub fn scalar_struct<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    struct_(&from_scalar(slf, None)?)
}

/// `scalar.__array_interface__`
pub fn scalar_interface<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let data = scalar::api::data_of(slf)?;
    describe(
        &scalar::api::descr_of(slf)?,
        (data as usize, true),
        PyTuple::empty(slf.py()).into_any(),
        &[],
    )
}

/// Converts objects with an `__array_struct__` (`PyArray_FromStructInterface`).
pub fn from_struct<'py>(obj: &Obj<'py>) -> PyResult<Option<Arr<'py>>> {
    let py = obj.py();
    let Some(attr) = attr::special_on_instance(obj, intern!(py, "__array_struct__"))? else {
        return Ok(None);
    };
    let invalid = || PyValueError::new_err("invalid __array_struct__");
    // SAFETY: a type check on a live object.
    if unsafe { ffi::PyCapsule_CheckExact(attr.as_ptr()) } == 0 {
        return if attr::is_unbound(obj, &attr) {
            Ok(None)
        } else {
            Err(invalid())
        };
    }
    // SAFETY: by the protocol, unnamed capsules hold this struct.
    let inter = unsafe {
        let inter =
            ffi::PyCapsule_GetPointer(attr.as_ptr(), std::ptr::null()).cast::<PyArrayInterface>();
        if inter.is_null() {
            let _ = PyErr::take(py);
            return Err(invalid());
        }
        &*inter
    };
    if inter.two != 2 {
        return Err(invalid());
    }
    let flags = ArrayFlags(inter.flags);
    let mut descr = None;
    if inter.flags & HAS_DESCR != 0 && !inter.descr.is_null() {
        // SAFETY: a live object by the protocol. Bad descriptions are ignored.
        descr = from_object(&unsafe { Bound::from_borrowed_ptr(py, inter.descr) }, false).ok();
    }
    let descr = match descr {
        Some(descr) => descr,
        None => {
            let native = flags.contains(ArrayFlags::NOTSWAPPED);
            let order = if native == cfg!(target_endian = "little") {
                '<'
            } else {
                '>'
            };
            let kind = inter.typekind as u8 as char;
            // NumPy takes the number of bytes for that of characters, and then reads what
            // comes after the elements.
            let size = inter.itemsize / if kind == 'U' { 4 } else { 1 };
            let typestr = format!("{order}{kind}{size}");
            from_object(PyString::new(py, &typestr).as_any(), false)?
        }
    };
    let nd = usize::try_from(inter.nd).unwrap_or(usize::MAX);
    if nd > MAXDIMS {
        return Err(PyValueError::new_err(format!(
            "number of dimensions must be within [0, {MAXDIMS}]"
        )));
    }
    // SAFETY: arrays of `nd` lengths by the protocol; the capsule and the object
    // together keep the memory alive.
    unsafe {
        let read = |ptr: *mut isize| match nd {
            0 => Dims::new(),
            nd => Dims::from_slice(std::slice::from_raw_parts(ptr, nd)),
        };
        let shape = read(inter.shape);
        let strides = (!inter.strides.is_null()).then(|| read(inter.strides));
        let memory = Memory {
            data: inter.data,
            strides: strides.as_deref(),
            flags,
            base: Some(PyTuple::new(py, [obj, &attr])?.into_any()),
            subtype: None,
            finalize: None,
        };
        view_memory(&descr, &shape, memory).map(Some)
    }
}

/// Whether `descr` says no more than the type string it comes with
/// (`_is_default_descr`).
fn is_default_descr(descr: &Obj<'_>, typestr: &Obj<'_>) -> PyResult<bool> {
    let Ok(list) = descr.cast::<PyList>() else {
        return Ok(false);
    };
    if list.len() != 1 {
        return Ok(false);
    }
    let item = list.get_item(0)?;
    let Ok(tuple) = item.cast::<PyTuple>() else {
        return Ok(false);
    };
    if tuple.len() != 2
        || !tuple
            .get_item(0)?
            .cast::<PyString>()
            .is_ok_and(|name| name.len().is_ok_and(|n| n == 0))
    {
        return Ok(false);
    }
    typestr.eq(tuple.get_item(1)?)
}

/// Converts objects with an `__array_interface__` (`PyArray_FromInterface`).
pub fn from_interface<'py>(obj: &Obj<'py>) -> PyResult<Option<Arr<'py>>> {
    let py = obj.py();
    let Some(attr) = attr::special_on_instance(obj, intern!(py, "__array_interface__"))? else {
        return Ok(None);
    };
    let Ok(iface) = attr.cast::<PyDict>() else {
        if attr::is_unbound(obj, &attr) {
            return Ok(None);
        }
        return Err(PyValueError::new_err(
            "Invalid __array_interface__ value, must be a dict",
        ));
    };
    let descr = interface_descr(iface)?;
    let data = iface.get_item("data")?;
    let shape: Dims = match iface.get_item("shape")? {
        None if data.is_some() => {
            return Err(PyValueError::new_err("Missing __array_interface__ shape"));
        }
        None => Dims::new(),
        Some(shape) => {
            let Ok(shape) = shape.cast::<PyTuple>() else {
                return Err(PyTypeError::new_err("shape must be a tuple"));
            };
            if shape.len() > MAXDIMS {
                return Err(PyValueError::new_err(format!(
                    "number of dimensions must be within [0, {MAXDIMS}], got {}",
                    shape.len()
                )));
            }
            shape.iter().map(|n| int_arg(&n)).collect::<PyResult<_>>()?
        }
    };
    let mut buffer = None;
    let array = match data {
        Some(data) => {
            let memory;
            (memory, buffer) = interface_memory(obj, iface, data)?;
            interface_view(&descr, &shape, memory)?
        }
        None => interface_scalar(obj, &descr, &shape)?,
    };
    let mut layout = array.raw().detached();
    if let Some(strides) = iface.get_item("strides")?
        && !strides.is_none()
    {
        let Ok(strides) = strides.cast::<PyTuple>() else {
            return Err(PyTypeError::new_err("strides must be a tuple"));
        };
        if strides.len() != shape.len() {
            return Err(PyValueError::new_err(
                "mismatch in length of strides and shape",
            ));
        }
        // Those of a subarray dtype stay as they are.
        for (stride, n) in layout.strides.iter_mut().zip(strides.iter()) {
            *stride = int_arg(&n)?;
        }
    }
    layout.update_flags();
    if let Some(buffer) = buffer {
        check_buffer(&layout, &array, buffer)?;
    }
    // SAFETY: the object vouches for its memory. Arrays with memory of their own have at most
    // one element.
    unsafe { set_layout(&array, &layout)? };
    Ok(Some(array))
}

/// The dtype of an `__array_interface__`.
fn interface_descr<'py>(iface: &Bound<'py, PyDict>) -> PyResult<Descr<'py>> {
    let Some(typestr) = iface.get_item("typestr")? else {
        return Err(PyValueError::new_err("Missing __array_interface__ typestr"));
    };
    if !typestr.is_instance_of::<PyBytes>() && !typestr.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "__array_interface__ typestr must be a string",
        ));
    }
    let descr = from_object(&typestr, false)?;
    if descr.dtype().num() == TypeNum::Void
        && let Some(fields) = iface.get_item("descr")?
        && !is_default_descr(&fields, &typestr)?
        && !fields.is_none()
    {
        // More detailed than raw bytes.
        return from_object(&fields, false);
    }
    Ok(descr)
}

/// Makes sure that an array has all its elements in a buffer, whose bytes are counted from the
/// first element. NumPy does not look, and uses whatever comes before or after the buffer, or
/// numbers in the place of references.
fn check_buffer(layout: &RawArray, array: &Arr<'_>, buffer: Range<isize>) -> PyResult<()> {
    let (shape, strides, itemsize) = (&layout.shape, &layout.strides, layout.itemsize());
    if layout.size() == 0 || itemsize == 0 {
        return Ok(());
    }
    if !strides_fit(shape, strides, itemsize, buffer.clone()) {
        return Err(PyValueError::new_err(
            "the buffer in __array_interface__ is too small for its shape and strides",
        ));
    }
    let is_valid = |owner| has_same_objects(owner, &layout.dtype, -buffer.start, strides);
    if layout.dtype.has_refs() && !array.base().is_some_and(is_valid) {
        return Err(PyValueError::new_err(
            "cannot create an OBJECT array from memory buffer",
        ));
    }
    Ok(())
}

/// The memory that the `data` of an `__array_interface__` stands for. If it is a buffer, its
/// bytes are also returned, counted from the first element.
fn interface_memory<'py>(
    obj: &Obj<'py>,
    iface: &Bound<'py, PyDict>,
    data: Obj<'py>,
) -> PyResult<(Memory<'py, 'py>, Option<Range<isize>>)> {
    let py = obj.py();
    let mut flags = ArrayFlags::BEHAVED;
    let base;
    let mut buffer = None;
    let mut ptr: *mut u8;
    if let Ok(tuple) = data.cast::<PyTuple>() {
        if tuple.len() != 2 {
            return Err(PyTypeError::new_err(
                "__array_interface__ data must be a 2-tuple with (data pointer integer, read-only flag)",
            ));
        }
        let address = tuple.get_item(0)?;
        if !address.is_instance_of::<PyInt>() {
            return Err(PyTypeError::new_err(
                "first element of __array_interface__ data tuple must be an integer.",
            ));
        }
        // SAFETY: a live integer.
        ptr = unsafe { ffi::PyLong_AsVoidPtr(address.as_ptr()) }.cast();
        if ptr.is_null()
            && let Some(err) = PyErr::take(py)
        {
            return Err(err);
        }
        flags.set(ArrayFlags::WRITEABLE, !tuple.get_item(1)?.is_truthy()?);
        base = obj.clone();
    } else {
        base = if data.is_none() { obj.clone() } else { data };
        // Like NumPy this relies on the memory staying where it is while the object lives.
        let (view, writeable) = View::writeable_or_not(&base, ffi::PyBUF_SIMPLE)?;
        flags.set(ArrayFlags::WRITEABLE, writeable);
        ptr = view.buf.cast();
        let mut offset = 0;
        if let Some(number) = iface.get_item("offset")? {
            offset = number.extract().map_err(|_| {
                PyTypeError::new_err("__array_interface__ offset must be an integer")
            })?;
        }
        ptr = ptr.wrapping_offset(offset);
        buffer = Some(offset.wrapping_neg()..view.len.wrapping_sub(offset));
    }
    let memory = Memory {
        data: ptr,
        strides: None,
        flags,
        base: Some(base),
        subtype: None,
        finalize: None,
    };
    Ok((memory, buffer))
}

/// An array around the memory of an `__array_interface__`.
fn interface_view<'py>(
    descr: &Descr<'py>,
    shape: &[isize],
    memory: Memory<'_, 'py>,
) -> PyResult<Arr<'py>> {
    if !memory.data.is_null() {
        // SAFETY: the object vouches for the memory.
        return unsafe { view_memory(descr, shape, memory) };
    }
    let array = allocate(
        descr.py(),
        descr.dtype(),
        shape,
        Layout::C,
        Options::default(),
    )?;
    if array.size() != 0 && array.itemsize() != 0 {
        return Err(PyValueError::new_err(
            "data is NULL but array contains data, in older versions of NumPy this may have used the scalar path.  \
             To get the scalar path you must leave the data field undefined.",
        ));
    }
    // As in NumPy, this array has both its own memory and a base.
    if let Some(base) = memory.base {
        // SAFETY: a new array, which has no base yet.
        unsafe { (*array.as_array_ptr()).base = base.into_ptr() };
    }
    Ok(array)
}

/// An array with the object itself as its only element, for an `__array_interface__`
/// without `data`.
fn interface_scalar<'py>(
    obj: &Obj<'py>,
    descr: &Descr<'py>,
    shape: &[isize],
) -> PyResult<Arr<'py>> {
    let array = allocate(
        obj.py(),
        descr.dtype(),
        shape,
        Layout::C,
        Options::default(),
    )?;
    if array.size() > 1 {
        return Err(PyValueError::new_err(
            "cannot coerce scalar to array with size > 1",
        ));
    }
    // NumPy also writes to the memory of arrays without elements.
    let element = Allocated::zeros(&[], array.dtype().clone(), Order::C).or_raise()?;
    // SAFETY: a new element for a new array.
    unsafe {
        coercion::pack(array.dtype(), obj, element.data)?;
        transfer::assign_array(&array.raw(), &element, None, Casting::Unsafe).or_raise()?;
    }
    Ok(array)
}
