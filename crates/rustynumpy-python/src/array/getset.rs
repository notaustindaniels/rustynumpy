//! `ndarray` attributes (`getset.c`).

use crate::prelude::*;
use crate::support::todo;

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
        "flags" => get_flags;
    })
}

pub fn ndim<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.ndim"))
}

pub fn shape<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.shape"))
}

pub fn strides<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.strides"))
}

pub fn data<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.data"))
}

pub fn itemsize<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.itemsize"))
}

pub fn size<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.size"))
}

pub fn nbytes<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.nbytes"))
}

pub fn base<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.base"))
}

pub fn dtype<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.dtype"))
}

pub fn real<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.real"))
}

pub fn imag<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.imag"))
}

pub fn flat<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.flat"))
}

pub fn ctypes<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.ctypes"))
}

pub fn transposed<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.T"))
}

pub fn matrix_transposed<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.mT"))
}

pub fn device<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.device"))
}

pub fn priority<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.__array_priority__"))
}

pub fn get_flags<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("ndarray.flags"))
}

pub fn set_shape<'py>(slf: &Arr<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let _ = (slf, value);
    Err(todo("ndarray.shape"))
}

pub fn set_strides<'py>(slf: &Arr<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let _ = (slf, value);
    Err(todo("ndarray.strides"))
}

pub fn set_dtype<'py>(slf: &Arr<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let _ = (slf, value);
    Err(todo("ndarray.dtype"))
}

pub fn set_real<'py>(slf: &Arr<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let _ = (slf, value);
    Err(todo("ndarray.real"))
}

pub fn set_imag<'py>(slf: &Arr<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let _ = (slf, value);
    Err(todo("ndarray.imag"))
}

pub fn set_flat<'py>(slf: &Arr<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let _ = (slf, value);
    Err(todo("ndarray.flat"))
}
