//! `ndarray` attributes (`getset.c`).

use super::convert::check_copyswap;
use super::ctors::{Layout, Memory, ObjectArg, Options, allocate, view_memory};
use super::{assign, object, set_dims, shape as shapes};
use crate::prelude::*;
use crate::support::convert::optional_shape_arg;
use crate::support::deprecated;
use pyo3::exceptions::*;
use rustynumpy_core::dtype::ByteOrderChange;
use rustynumpy_core::overlap;

/// The `tp_getset` table of `ndarray`.
pub fn table() -> *mut ffi::PyGetSetDef {
    getset!(PyArray {
        "ndim" => ndim;
        "shape" => shape, set set_shape;
        "strides" => strides, set set_strides;
        "data" => data;
        "itemsize" => itemsize;
        "size" => size;
        "nbytes" => nbytes;
        "base" => base;
        "dtype" => dtype, set set_dtype;
        "real" => real, set set_real;
        "imag" => imag, set set_imag;
        "flat" => flat, set set_flat;
        "ctypes" => ctypes;
        "T" => transposed;
        "mT" => matrix_transposed;
        "device" => device;
        "__array_interface__" => super::interface::interface;
        "__array_struct__" => super::interface::struct_;
        "__array_priority__" => priority;
        "flags" => super::flags::new;
    })
}

fn int_object(py: Python<'_>, value: usize) -> PyResult<Obj<'_>> {
    Ok(value.into_pyobject(py)?.into_any())
}

#[cold]
fn cannot_delete(what: &str) -> PyErr {
    PyAttributeError::new_err(format!("Cannot delete array {what}"))
}

pub fn ndim<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    int_object(slf.py(), slf.ndim())
}

pub fn shape<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    Ok(PyTuple::new(slf.py(), slf.dims())?.into_any())
}

pub fn strides<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    Ok(PyTuple::new(slf.py(), slf.strides())?.into_any())
}

pub fn data<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    // SAFETY: returns a new reference or fails.
    unsafe { Bound::from_owned_ptr_or_err(slf.py(), ffi::PyMemoryView_FromObject(slf.as_ptr())) }
}

pub fn itemsize<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    int_object(slf.py(), slf.itemsize())
}

pub fn size<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    int_object(slf.py(), slf.size())
}

pub fn nbytes<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    int_object(slf.py(), slf.size() * slf.itemsize())
}

pub fn base<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    Ok(slf
        .base()
        .cloned()
        .unwrap_or_else(|| slf.py().None().into_bound(slf.py())))
}

pub fn dtype<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    Ok(slf.descr().clone().into_any())
}

pub fn priority<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    Ok(0.0f64.into_pyobject(slf.py())?.into_any())
}

pub fn device<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    Ok(intern!(slf.py(), "cpu").clone().into_any())
}

pub fn ctypes<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let address = slf.data() as usize;
    imported!(slf.py(), "._core._internal", "_ctypes")?.call1((slf, address))
}

pub fn flat<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    crate::iter::flatiter::new(slf)
}

/// `arr.flat = value`: repeats the values as often as they fit.
pub fn set_flat<'py>(slf: &Arr<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let value = value.ok_or_else(|| cannot_delete("flat iterator"))?;
    check_copyswap(slf.dtype())?;
    // SAFETY: the array is alive, and the lock is held.
    unsafe { rustynumpy_core::index::set_flat(&slf.raw(), ObjectArg(value)).or_raise() }
}

pub fn transposed<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    shapes::permuted(slf, None).map(Bound::into_any)
}

pub fn matrix_transposed<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let nd = slf.ndim();
    if nd < 2 {
        return Err(PyValueError::new_err(
            "matrix transpose with ndim < 2 is undefined",
        ));
    }
    let mut axes: SmallVec<[usize; 8]> = (0..nd).collect();
    axes.swap(nd - 1, nd - 2);
    shapes::permuted(slf, Some(&axes)).map(Bound::into_any)
}

/// Changes the shape of an array itself (`array_shape_set_internal`).
pub fn set_shape_in_place<'py>(slf: &Arr<'py>, value: &Obj<'py>) -> PyResult<()> {
    let reshaped = shapes::reshape_to_object(slf, value)?;
    if reshaped.data() != slf.data() {
        return Err(PyAttributeError::new_err(
            "Incompatible shape for in-place modification. Use `.reshape()` to make a copy with the desired shape.",
        ));
    }
    // SAFETY: the layout is valid for the same memory.
    unsafe { set_dims(slf, reshaped.dims(), reshaped.strides())? };
    slf.update_flags();
    Ok(())
}

pub fn set_shape<'py>(slf: &Arr<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let value = value.ok_or_else(|| cannot_delete("shape"))?;
    deprecated(
        slf.py(),
        "Setting the shape on a NumPy array has been deprecated in NumPy 2.5.\n\
         As an alternative, you can create a new view using np.reshape (with copy=False if needed).",
    )?;
    set_shape_in_place(slf, value)
}

pub fn set_strides<'py>(slf: &Arr<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let py = slf.py();
    let value = value.ok_or_else(|| cannot_delete("strides"))?;
    deprecated(
        py,
        "Setting the strides on a NumPy array has been deprecated in NumPy 2.4.\n\
         As an alternative, you can create a new view using np.lib.stride_tricks.as_strided.",
    )?;
    let strides = match optional_shape_arg(Some(value)) {
        Ok(Some(strides)) => strides,
        _ => return Err(PyTypeError::new_err("invalid strides")),
    };
    if strides.len() != slf.ndim() {
        return Err(PyValueError::new_err(format!(
            "strides must be  same length as shape ({})",
            slf.ndim()
        )));
    }
    // The array may only use the memory of the array or buffer it is a view of.
    let mut owner = slf.clone();
    while let Some(base) = owner
        .base()
        .and_then(|base| base.cast::<PyArray>().ok())
        .cloned()
    {
        owner = base;
    }
    let mut available = None;
    if let Some(base) = owner.base() {
        let mut view = ffi::Py_buffer::new();
        // SAFETY: the view is only used if the call succeeds.
        unsafe {
            if ffi::PyObject_GetBuffer(base.as_ptr(), &mut view, ffi::PyBUF_SIMPLE) >= 0 {
                let offset = slf.data() as isize - view.buf as isize;
                available = Some((view.len + offset, offset));
                ffi::PyBuffer_Release(&mut view);
            } else {
                let _ = PyErr::take(py);
            }
        }
    }
    let (nbytes, offset) = available.unwrap_or_else(|| {
        let (low, high) = overlap::offset_bounds(owner.dims(), owner.strides(), owner.itemsize());
        (
            high - low,
            slf.data() as isize - (owner.data() as isize + low),
        )
    });
    if !object::strides_fit(
        slf.itemsize() as isize,
        nbytes,
        offset,
        slf.dims(),
        &strides,
    ) {
        return Err(PyValueError::new_err(
            "strides is not compatible with available memory",
        ));
    }
    let shape = Dims::from_slice(slf.dims());
    // SAFETY: the layout stays inside the available memory.
    unsafe { set_dims(slf, &shape, &strides)? };
    slf.update_flags();
    Ok(())
}

pub fn set_dtype<'py>(slf: &Arr<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let value = value.ok_or_else(|| cannot_delete("dtype"))?;
    deprecated(
        slf.py(),
        "Setting the dtype on a NumPy array has been deprecated in NumPy 2.5.\n\
         Instead of changing the dtype on an array x, create a new array with x.view(new_dtype)",
    )?;
    super::convert::set_dtype_in_place(slf, value)
}

/// The real or imaginary part of an array.
enum Part<'py> {
    /// Shares memory with the array.
    View(Arr<'py>),
    /// Objects have to be asked one by one.
    Computed,
    /// The array is real.
    Absent,
}

fn part<'py>(slf: &Arr<'py>, imag: bool) -> PyResult<Part<'py>> {
    let dtype = slf.dtype();
    if dtype.num() == TypeNum::Object {
        return Ok(Part::Computed);
    }
    if !dtype.num().is_complex() {
        return Ok(Part::Absent);
    }
    let order = if dtype.is_swapped() {
        ByteOrderChange::Swap
    } else {
        ByteOrderChange::Ignore
    };
    let real = dtype.num().real_part().expect("complex types have one");
    let real = DType::builtin(real).new_byteorder(order);
    let offset = if imag { real.itemsize() } else { 0 };
    let class = slf.get_type();
    let (shape, strides) = (
        Dims::from_slice(slf.dims()),
        Dims::from_slice(slf.strides()),
    );
    let memory = Memory {
        data: slf.data().wrapping_add(offset),
        strides: Some(&strides),
        flags: slf.flags(),
        base: Some(slf.clone().into_any()),
        subtype: Some(&class),
        finalize: Some(slf.as_any()),
    };
    // SAFETY: part of each element of the same memory.
    unsafe { view_memory(&PyDescr::from_dtype(slf.py(), &real), &shape, memory).map(Part::View) }
}

/// `np.real(arr)` or `np.imag(arr)` as a read-only array.
fn computed<'py>(slf: &Arr<'py>, name: &str) -> PyResult<Obj<'py>> {
    let result = crate::ufunc::lookup(slf.py(), name)?.call1((slf,))?;
    if let Ok(array) = result.cast::<PyArray>() {
        array.set_flag(ArrayFlags::WRITEABLE, false);
    }
    Ok(result)
}

pub fn real<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    match part(slf, false)? {
        Part::View(view) => Ok(view.into_any()),
        Part::Computed => computed(slf, "real"),
        Part::Absent => Ok(slf.clone().into_any()),
    }
}

pub fn imag<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    match part(slf, true)? {
        Part::View(view) => Ok(view.into_any()),
        Part::Computed => computed(slf, "imag"),
        Part::Absent => {
            let class = slf.get_type();
            let fortran = slf.raw().is_f_contiguous() && !slf.raw().is_c_contiguous();
            let options = Options {
                subtype: Some(&class),
                finalize: Some(slf.as_any()),
                zeroed: true,
                ..Options::default()
            };
            let zeros = allocate(
                slf.py(),
                slf.dtype(),
                slf.dims(),
                Layout::fortran(fortran),
                options,
            )?;
            zeros.set_flag(ArrayFlags::WRITEABLE, false);
            Ok(zeros.into_any())
        }
    }
}

pub fn set_real<'py>(slf: &Arr<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let value = value.ok_or_else(|| cannot_delete("real part"))?;
    match part(slf, false)? {
        Part::View(view) => assign::copy_into(&view, value),
        Part::Computed => Err(PyTypeError::new_err(
            "Cannot set real part when `.real` isn't a view.",
        )),
        Part::Absent => assign::copy_into(slf, value),
    }
}

pub fn set_imag<'py>(slf: &Arr<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let value = value.ok_or_else(|| cannot_delete("imaginary part"))?;
    match part(slf, true)? {
        Part::View(view) => assign::copy_into(&view, value),
        Part::Computed => Err(PyTypeError::new_err(
            "Cannot set imaginary part when `.imag` isn't a view.",
        )),
        Part::Absent => Err(PyTypeError::new_err(
            "Cannot set imaginary part of non-complex array.",
        )),
    }
}
