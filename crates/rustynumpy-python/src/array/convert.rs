//! Conversions of whole arrays: copies, casts, views, raw bytes and lists
//! (`convert.c` and the corresponding parts of `methods.c`).

use crate::prelude::*;
use crate::support::todo;

pub fn copy_keeporder<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.__copy__"))
}

pub fn deepcopy<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.__deepcopy__"))
}

pub fn astype<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.astype"))
}

pub fn byteswap<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.byteswap"))
}

pub fn copy<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.copy"))
}

pub fn fill<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.fill"))
}

pub fn getfield<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.getfield"))
}

pub fn setfield<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.setfield"))
}

pub fn item<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.item"))
}

pub fn tobytes<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.tobytes"))
}

pub fn tofile<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.tofile"))
}

pub fn tolist<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.tolist"))
}

pub fn view<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.view"))
}

pub fn set_dtype<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray._set_dtype"))
}

pub fn setflags<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.setflags"))
}
