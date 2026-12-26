//! The attributes of `numpy.ndarray` (`_core/src/multiarray/getset.c`, `array_device` in
//! `array_api_standard.c`).

use std::ffi::{c_char, c_int, c_void};
use std::ptr;

use pyo3::exceptions::{PyAttributeError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyString, PyTuple};
use rustynumpy_core::args::{Order, Strides};
use rustynumpy_core::array::overlap::{arrays_overlap, offset_bounds};
use rustynumpy_core::array::{ArrayFlags, NdArray};
use rustynumpy_core::create;
use rustynumpy_core::dtype::TypeNum;
use rustynumpy_core::object as objects;
use rustynumpy_core::strided::{LoopNest, NestOrder};
use rustynumpy_core::warnings::Category;

use super::{Array, buffer, create as create_array, flags, make, require_writeable, this, view_of};
use crate::coerce::{self, converters};
use crate::runtime::{Object, OrRaise, Property, imports, types, warnings};
use crate::ufunc::ops::{self, Op};
use crate::{dtype, nditer};

pub(super) static PROPERTIES: &[Property] = &[
    Property::read_only(c"ndim", |slf| number(slf.py(), this(slf).borrow().ndim())),
    Property::read_only(c"flags", |slf| flags::object(slf.py(), Some(slf))),
    Property::new(c"shape", shape, |slf, value| {
        let value = given(value, "shape")?;
        deprecated(
            slf.py(),
            "Setting the shape on a NumPy array has been deprecated in NumPy 2.5.\n\
             As an alternative, you can create a new view using np.reshape \
             (with copy=False if needed).",
        )?;
        set_shape(slf, value)
    }),
    Property::new(c"strides", strides, set_strides),
    Property::read_only(c"data", memory_view),
    Property::read_only(c"itemsize", |slf| number(slf.py(), this(slf).borrow().itemsize())),
    Property::read_only(c"size", |slf| number(slf.py(), this(slf).borrow().size())),
    Property::read_only(c"nbytes", |slf| number(slf.py(), this(slf).borrow().nbytes())),
    Property::read_only(c"base", |slf| {
        Ok(this(slf).base(slf.py()).unwrap_or_else(|| slf.py().None().into_bound(slf.py())))
    }),
    Property::new(
        c"dtype",
        |slf| this(slf).dtype_object(slf.py()),
        |slf, value| {
            let value = given(value, "dtype")?;
            deprecated(
                slf.py(),
                "Setting the dtype on a NumPy array has been deprecated in NumPy 2.5.\n\
             Instead of changing the dtype on an array x, create a new array with \
             x.view(new_dtype)",
            )?;
            set_dtype(slf, value)
        },
    ),
    Property::new(c"real", real, set_real),
    Property::new(c"imag", imag, set_imag),
    Property::new(c"flat", nditer::flatiter, set_flat),
    Property::read_only(c"ctypes", |slf| {
        let address = this(slf).borrow().data_ptr() as usize;
        imports::CTYPES.get(slf.py())?.call1((slf, address))
    }),
    Property::read_only(c"T", |slf| {
        let view = this(slf).borrow().t();
        view_of(slf, view)
    }),
    Property::read_only(c"mT", |slf| view_of(slf, this(slf).handle().m_t().or_raise()?)),
    Property::read_only(c"device", |slf| Ok(pyo3::intern!(slf.py(), "cpu").clone().into_any())),
    Property::read_only(c"__array_interface__", interface),
    Property::read_only(c"__array_struct__", |slf| interface_struct(slf, true)),
    Property::read_only(c"__array_priority__", |slf| {
        Ok(PyFloat::new(slf.py(), super::lookup::PRIORITY).into_any())
    }),
];

fn number(py: Python<'_>, value: usize) -> PyResult<Object<'_>> {
    Ok(value.into_pyobject(py)?.into_any())
}

fn deprecated(py: Python<'_>, message: &str) -> PyResult<()> {
    warnings::warn(py, Category::Deprecation, message)
}

/// The new value of an attribute that cannot be deleted.
fn given<'a, 'py>(value: Option<&'a Object<'py>>, name: &str) -> PyResult<&'a Object<'py>> {
    value.ok_or_else(|| PyAttributeError::new_err(format!("Cannot delete array {name}")))
}

fn shape<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    Ok(PyTuple::new(slf.py(), this(slf).borrow().shape())?.into_any())
}

fn strides<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    Ok(PyTuple::new(slf.py(), this(slf).borrow().strides())?.into_any())
}

/// `ndarray._set_shape(shape)` (`array_shape_set_internal`)
pub(super) fn set_shape(slf: &Object<'_>, value: &Object<'_>) -> PyResult<()> {
    let shape = converters::shape(value)?;
    if !super::is_exact(slf) {
        // NumPy gets the strides from a view that it makes with the new shape.
        let mut view = this(slf).handle();
        view.set_shape_unwarned(&shape).or_raise()?;
        super::view_of(slf, view)?;
    }
    this(slf).update(|a| a.set_shape_unwarned(&shape)).or_raise()
}

fn set_strides(slf: &Object<'_>, value: Option<&Object<'_>>) -> PyResult<()> {
    let value = given(value, "strides")?;
    let py = slf.py();
    deprecated(
        py,
        "Setting the strides on a NumPy array has been deprecated in NumPy 2.4.\n\
         As an alternative, you can create a new view using \
         np.lib.stride_tricks.as_strided.",
    )?;
    let Ok(Some(new)) = converters::optional_shape(value) else {
        return Err(PyTypeError::new_err("invalid strides"));
    };
    let handle = this(slf).handle();
    if new.len() != handle.ndim() {
        return Err(PyValueError::new_err(format!(
            "strides must be  same length as shape ({})",
            handle.ndim()
        )));
    }

    let incompatible = || PyValueError::new_err("strides is not compatible with available memory");
    // The memory is that of the object at the end of the chain of arrays, or that of its last
    // array.
    let mut owner = slf.clone();
    let mut outside = None;
    while let Some(base) = types::data::<Array>(&owner).and_then(|a| a.base(py)) {
        if !super::is_array(&base) {
            outside = buffer::Chunk::simple(&base);
            break;
        }
        owner = base;
    }
    let own = handle.data_ptr() as isize;
    let (offset, nbytes) = match outside {
        Some(chunk) => {
            let offset = own - chunk.pointer as isize;
            (offset, chunk.len as isize + offset)
        }
        None => {
            let owner = this(&owner).borrow();
            let (low, high) = offset_bounds(owner.itemsize(), owner.shape(), owner.strides());
            (own - (owner.data_ptr() as isize + low), high - low)
        }
    };
    if handle.dtype().is_refcounted() && handle.size() != 0 {
        // NumPy lets strides lead to places where no references are, and crashes there. They are at
        // the same place in each element of the owner, and in each part of it that is an array.
        let step = this(&owner).borrow().itemsize() as isize;
        let mut axes = handle.shape().iter().zip(handle.strides()).zip(new.iter());
        if !axes.all(|((&n, &old), &new)| n < 2 || new == old || new % step == 0) {
            return Err(incompatible());
        }
    }
    let shape: Vec<isize> = handle.shape().iter().map(|&n| n as isize).collect();
    let fits = usize::try_from(nbytes)
        .is_ok_and(|n| make::strides_fit(handle.itemsize(), n, offset, &shape, &new));
    let layout = handle.view_layout(0, handle.shape().into(), Strides::from_slice(&new));
    match layout {
        Ok(layout) if fits => {
            this(slf).update(|a| a.set_layout(&layout));
            Ok(())
        }
        _ => Err(incompatible()),
    }
}

/// `memoryview(a)`
pub(super) fn memory_view<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    // SAFETY: a valid object; the call returns a new reference or an exception.
    unsafe { Bound::from_owned_ptr_or_err(slf.py(), ffi::PyMemoryView_FromObject(slf.as_ptr())) }
}

/// `ndarray._set_dtype(dtype)` (`array_descr_set_internal`)
pub(super) fn set_dtype(slf: &Object<'_>, value: &Object<'_>) -> PyResult<()> {
    let Ok(new) = dtype::from_object(value) else {
        return Err(PyTypeError::new_err("invalid data-type for array"));
    };
    let array = this(slf);
    array.update(|a| a.set_dtype_unwarned(new)).or_raise()?;
    array.forget_dtype_object(slf.py());
    make::keep_dtype_object(slf, value);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// real and imaginary parts

/// Do arrays of the dtype have parts that are not simply the array itself and zeros?
fn has_parts(num: TypeNum) -> bool {
    num.is_complex() || num == TypeNum::Object
}

/// The part of an object array, which is a new array. Writing to it would have no effect on the
/// array, so that is refused.
fn object_part<'py>(slf: &Object<'py>, ufunc: &'static Op) -> PyResult<Object<'py>> {
    let part = ufunc.call(slf.py(), &[slf])?;
    if let Some(array) = types::data::<Array>(&part) {
        array.update(|a| _ = a.force_writeable(false));
    }
    Ok(part)
}

fn real<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let handle = this(slf).handle();
    match handle.dtype().num() {
        TypeNum::Object => object_part(slf, &ops::REAL),
        num if num.is_complex() => view_of(slf, handle.real().or_raise()?),
        _ => Ok(slf.clone()),
    }
}

fn set_real(slf: &Object<'_>, value: Option<&Object<'_>>) -> PyResult<()> {
    let value = given(value, "real part")?;
    let handle = this(slf).handle();
    let part = match handle.dtype().num() {
        TypeNum::Object => {
            return Err(PyTypeError::new_err("Cannot set real part when `.real` isn't a view."));
        }
        num if num.is_complex() => handle.real().or_raise()?,
        _ => handle,
    };
    set_part(slf, part, value)
}

/// `part[...] = value` for a view of the array. The value is converted before anything else. NumPy
/// even writes some values, such as lists, to read-only arrays.
fn set_part(slf: &Object<'_>, mut part: NdArray, value: &Object<'_>) -> PyResult<()> {
    if part.flags().contains(ArrayFlags::WRITEABLE) {
        require_writeable(slf, "assignment destination")?;
        part.set_flag(ArrayFlags::WARN_ON_WRITE, false);
    }
    coerce::copy_object(&part, value)
}

fn imag<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let handle = this(slf).handle();
    let dtype = handle.dtype();
    if dtype.num() == TypeNum::Object {
        return object_part(slf, &ops::IMAG);
    }
    if dtype.num().is_complex() {
        return view_of(slf, handle.imag().or_raise()?);
    }
    let order = if handle.flags().fnc() { Order::F } else { Order::C };
    let mut zeros = create::zeros_order(handle.shape(), dtype, order).or_raise()?;
    let _ = zeros.force_writeable(false);
    create_array(slf.py(), &slf.get_type(), zeros, Some(slf), None)
}

fn set_imag(slf: &Object<'_>, value: Option<&Object<'_>>) -> PyResult<()> {
    let value = given(value, "imaginary part")?;
    let handle = this(slf).handle();
    let num = handle.dtype().num();
    if !has_parts(num) {
        return Err(PyTypeError::new_err("Cannot set imaginary part of non-complex array."));
    }
    if num == TypeNum::Object {
        return Err(PyTypeError::new_err("Cannot set imaginary part when `.imag` isn't a view."));
    }
    set_part(slf, handle.imag().or_raise()?, value)
}

/// `a.flat = value`: the elements of `value` over and over again.
fn set_flat(slf: &Object<'_>, value: Option<&Object<'_>>) -> PyResult<()> {
    let value = given(value, "flat iterator")?;
    require_writeable(slf, "array")?;
    let source = coerce::to_array(value, Some(this(slf).borrow().dtype()))?;
    let dest = this(slf).handle();
    if source.size() == 0 || dest.size() == 0 {
        return Ok(());
    }
    dest.dtype().check_fields_copyswap().or_raise()?;
    // NumPy asks for a source in Fortran order here, which is a copy if it is in another one.
    let copied = dest.is_f_contiguous() && !source.is_f_contiguous();
    if !copied && arrays_overlap(&source, &dest) {
        repeat_in_place(&source, &dest);
        return Ok(());
    }
    if source.size() == 1 {
        return source.reshape(()).and_then(|source| dest.assign(&source)).or_raise();
    }
    create::resize(&source, dest.shape()).and_then(|source| dest.assign(&source)).or_raise()
}

/// Assign the elements of `source` one after the other to those of `dest`, although `dest` has some
/// of them: later ones are read after they were written to. Both have the same dtype and are not
/// empty.
fn repeat_in_place(source: &NdArray, dest: &NdArray) {
    fn addresses(a: &NdArray) -> Vec<*mut u8> {
        let mut all = Vec::with_capacity(a.size());
        let nest = LoopNest::new(a.shape(), &[(a.data_ptr(), a.strides())], NestOrder::C);
        let run = |at: &[*mut u8], step: &[isize], n: usize| {
            all.extend((0..n as isize).map(|i| at[0].wrapping_offset(i * step[0])));
            Ok(())
        };
        // SAFETY: nothing is read or written.
        let done = unsafe { nest.run(run) };
        debug_assert!(done.is_ok());
        all
    }
    let dtype = dest.dtype();
    let size = dtype.itemsize();
    let mut old = vec![0u128; size.div_ceil(size_of::<u128>())];
    let old = old.as_mut_ptr().cast::<u8>();
    for (from, to) in addresses(source).into_iter().cycle().zip(addresses(dest)) {
        // SAFETY: both are elements of the dtype in memory that the two arrays keep alive, `dest`
        // may be written to, and `old` has the size of an element. What the old element held is
        // released when `dest` is in order again.
        unsafe {
            objects::clone_elements(from, dtype, 1);
            ptr::copy_nonoverlapping(to, old, size);
            ptr::copy(from, to, size);
            objects::release_elements(old, dtype, 1);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// the array interface

/// May other libraries write to the array? Arrays that would warn say no.
fn is_plainly_writeable(flags: ArrayFlags) -> bool {
    flags.contains(ArrayFlags::WRITEABLE) && !flags.contains(ArrayFlags::WARN_ON_WRITE)
}

fn interface<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let handle = this(slf).handle();
    let dict = PyDict::new(py);
    let read_only = !is_plainly_writeable(handle.flags());
    dict.set_item("data", (handle.data_ptr() as usize, read_only))?;
    match handle.is_c_contiguous() {
        true => dict.set_item("strides", py.None())?,
        false => dict.set_item("strides", strides(slf)?)?,
    }
    let typestr = handle.dtype().typestr();
    dict.set_item(
        "descr",
        match handle.dtype().descr() {
            Ok(fields) => dtype::description(py, &fields)?,
            Err(_) => vec![("", &typestr)].into_pyobject(py)?,
        },
    )?;
    dict.set_item("typestr", &typestr)?;
    dict.set_item("shape", shape(slf)?)?;
    dict.set_item("version", 3)?;
    Ok(dict.into_any())
}

/// `PyArrayInterface`
#[repr(C)]
struct Interface {
    two: c_int,
    ndim: c_int,
    kind: c_char,
    itemsize: c_int,
    flags: c_int,
    shape: *const isize,
    strides: *const isize,
    data: *mut c_void,
    descr: *mut ffi::PyObject,
    /// What `shape` and `strides` point to: the array may get others.
    layout: Vec<isize>,
}

/// The array interface for C code. Scalars leave out the description of the fields.
pub(crate) fn interface_struct<'py>(slf: &Object<'py>, with_fields: bool) -> PyResult<Object<'py>> {
    /// `NPY_ARRAY_NOTSWAPPED`
    const NOT_SWAPPED: u32 = 0x0200;
    let py = slf.py();
    let handle = this(slf).handle();
    let mut flags = handle.flags();
    if !is_plainly_writeable(flags) {
        flags.remove(ArrayFlags::WRITEABLE);
    }
    flags.remove(ArrayFlags::WARN_ON_WRITE | ArrayFlags::WRITEBACKIFCOPY | ArrayFlags::OWNDATA);
    let mut flags = flags.bits() | if handle.dtype().is_swapped() { 0 } else { NOT_SWAPPED };
    let mut descr = ptr::null_mut();
    if with_fields
        && handle.dtype().has_fields()
        && let Ok(fields) = handle.dtype().descr()
    {
        descr = dtype::description(py, &fields)?.into_ptr();
        // NumPy means to set a flag for `descr` here, but clears all the others.
        flags = 0;
    }
    let ndim = handle.ndim();
    let layout: Vec<isize> = handle
        .shape()
        .iter()
        .map(|&n| n as isize)
        .chain(handle.strides().iter().copied())
        .collect();
    let (shape, strides) = match ndim {
        0 => (ptr::null(), ptr::null()),
        _ => (layout.as_ptr(), layout[ndim..].as_ptr()),
    };
    let interface = Box::new(Interface {
        two: 2,
        ndim: ndim as c_int,
        kind: handle.dtype().kind() as c_char,
        itemsize: handle.itemsize() as c_int,
        flags: flags as c_int,
        shape,
        strides,
        data: handle.data_ptr().cast(),
        descr,
        layout,
    });

    unsafe extern "C" fn free(capsule: *mut ffi::PyObject) {
        // SAFETY: the capsule was made below, with a boxed `Interface` and the array as context.
        unsafe {
            let interface = ffi::PyCapsule_GetPointer(capsule, ptr::null()).cast::<Interface>();
            ffi::Py_XDECREF(ffi::PyCapsule_GetContext(capsule).cast());
            if !interface.is_null() {
                let interface = Box::from_raw(interface);
                ffi::Py_XDECREF(interface.descr);
                drop(interface.layout);
            }
        }
    }
    // SAFETY: the pointer is not null, and `free` belongs to it.
    unsafe {
        let raw = Box::into_raw(interface);
        let capsule = ffi::PyCapsule_New(raw.cast(), ptr::null(), Some(free));
        if capsule.is_null() {
            drop(Box::from_raw(raw));
        }
        let capsule = Bound::from_owned_ptr_or_err(py, capsule)?;
        ffi::PyCapsule_SetContext(capsule.as_ptr(), slf.clone().into_ptr().cast());
        Ok(capsule)
    }
}

/// `to_device(device, /, *, stream=None)`
pub(crate) fn to_device<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    crate::parse_tuple!(args, kwargs, c"s|$O:to_device", [c"", c"stream"],
        device: crate::runtime::args::text(), stream: crate::runtime::args::optional());
    if stream.is_some_and(|s| !s.is_none()) {
        return Err(PyValueError::new_err("The stream argument in to_device() is not supported"));
    }
    match device {
        Some(device) if device != c"cpu" => Err(PyValueError::new_err(format!(
            "Unsupported device: {}. Only 'cpu' is accepted.",
            device.to_string_lossy()
        ))),
        _ => Ok(slf.clone()),
    }
}

/// `__array_namespace__(*, api_version=None)`
pub(crate) fn array_namespace<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    crate::parse_tuple!(args, kwargs, c"|$O:__array_namespace__", [c"api_version"],
        version: crate::runtime::args::optional());
    if let Some(version) = version.filter(|v| !v.is_none()) {
        let shown = crate::runtime::text::lossy(&version.str()?);
        if !version.is_instance_of::<PyString>() {
            return Err(PyValueError::new_err(format!(
                "Only None and strings are allowed as the Array API version, but received: {shown}."
            )));
        }
        if !matches!(&*shown, "2021.12" | "2022.12" | "2023.12" | "2024.12") {
            return Err(PyValueError::new_err(format!(
                "Version \"{shown}\" of the Array API Standard is not supported."
            )));
        }
    }
    Ok(slf.py().import("numpy")?.into_any())
}
