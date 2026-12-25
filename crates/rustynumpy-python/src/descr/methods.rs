//! Methods and attributes of `dtype` objects (`descriptor.c`, `hashdescr.c`).

use crate::prelude::*;
use crate::support::todo;

pub fn reduce<'py>(slf: &Descr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("dtype.__reduce__"))
}

pub fn setstate<'py>(slf: &Descr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("dtype.__setstate__"))
}

pub fn newbyteorder<'py>(slf: &Descr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("dtype.newbyteorder"))
}

pub fn class_getitem<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (cls, args);
    Err(todo("dtype.__class_getitem__"))
}

pub fn repr<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.__repr__"))
}

pub fn str<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.__str__"))
}

pub fn type_<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.type"))
}

pub fn kind<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.kind"))
}

pub fn char<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.char"))
}

pub fn num<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.num"))
}

pub fn byteorder<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.byteorder"))
}

pub fn itemsize<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.itemsize"))
}

pub fn alignment<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.alignment"))
}

pub fn flags<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.flags"))
}

pub fn subdtype<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.subdtype"))
}

pub fn descr<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.descr"))
}

pub fn typestr<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.str"))
}

pub fn name<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.name"))
}

pub fn base<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.base"))
}

pub fn shape<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.shape"))
}

pub fn ndim<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.ndim"))
}

pub fn isbuiltin<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.isbuiltin"))
}

pub fn isnative<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.isnative"))
}

pub fn isalignedstruct<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.isalignedstruct"))
}

pub fn fields<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.fields"))
}

pub fn metadata<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.metadata"))
}

pub fn names<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.names"))
}

pub fn hasobject<'py>(slf: &Descr<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("dtype.hasobject"))
}

pub fn set_names<'py>(slf: &Descr<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let _ = (slf, value);
    Err(todo("dtype.names"))
}

pub fn hash(slf: &Descr<'_>) -> PyResult<isize> {
    let _ = slf;
    Err(todo("dtype.__hash__"))
}

pub fn richcompare<'py>(slf: &Descr<'py>, other: &Obj<'py>, op: pyo3::basic::CompareOp) -> PyResult<Obj<'py>> {
    let _ = (slf, other, op);
    Err(todo("dtype comparison"))
}

/// Always true, even for a `dtype` of length 0.
pub fn truth(_slf: &Descr<'_>) -> PyResult<bool> {
    Ok(true)
}

/// Number of fields.
pub fn len(slf: &Descr<'_>) -> PyResult<usize> {
    Ok(slf.dtype().fields().map_or(0, <[_]>::len))
}

/// `dtype * n`
pub fn repeat<'py>(slf: &Descr<'py>, n: isize) -> PyResult<Obj<'py>> {
    let _ = (slf, n);
    Err(todo("dtype.__mul__"))
}

/// `dtype["field"]`, `dtype[0]`, `dtype[["a", "b"]]`
pub fn subscript<'py>(slf: &Descr<'py>, key: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, key);
    Err(todo("dtype.__getitem__"))
}
