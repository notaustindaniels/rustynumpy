//! `ndarray` methods: protocols, and reductions that forward to Python
//! (`methods.c`). Other methods live next to related code; [`table`] lists all.

use crate::prelude::*;
use crate::support::todo;

/// The `tp_methods` table of `ndarray`.
pub fn table() -> *mut ffi::PyMethodDef {
    methods!(PyArray {
        "__array__" => super::methods::get_array,
        "__array_finalize__" => super::methods::array_finalize,
        "__array_function__" => super::methods::array_function,
        "__array_namespace__" => super::methods::array_namespace,
        "__array_ufunc__" => super::methods::array_ufunc,
        "__array_wrap__" => super::methods::array_wrap,
        "__complex__" => super::methods::complex,
        "__copy__" => super::convert::copy_keeporder,
        "__deepcopy__" => super::convert::deepcopy,
        "__dlpack__" => super::dlpack::dlpack,
        "__dlpack_device__" => super::dlpack::dlpack_device,
        "__format__" => super::methods::format,
        "__reduce__" => super::pickle::reduce,
        "__reduce_ex__" => super::pickle::reduce_ex,
        "__setstate__" => super::pickle::setstate,
        "__sizeof__" => super::methods::sizeof,
        "_set_dtype" => super::convert::set_dtype,
        "_set_shape" => super::shape::set_shape,
        "all" => super::methods::all,
        "any" => super::methods::any,
        "argmax" => crate::index::select::argmax,
        "argmin" => crate::index::select::argmin,
        "argpartition" => crate::index::select::argpartition,
        "argsort" => crate::index::select::argsort,
        "astype" => super::convert::astype,
        "byteswap" => super::convert::byteswap,
        "choose" => crate::index::select::choose,
        "clip" => super::methods::clip,
        "compress" => crate::index::select::compress,
        "conj" => crate::index::select::conjugate,
        "conjugate" => crate::index::select::conjugate,
        "copy" => super::convert::copy,
        "cumprod" => crate::index::select::cumprod,
        "cumsum" => crate::index::select::cumsum,
        "diagonal" => crate::index::select::diagonal,
        "dot" => crate::index::select::dot,
        "dump" => super::pickle::dump,
        "dumps" => super::pickle::dumps,
        "fill" => super::convert::fill,
        "flatten" => super::shape::flatten,
        "getfield" => super::convert::getfield,
        "item" => super::convert::item,
        "max" => super::methods::max,
        "mean" => super::methods::mean,
        "min" => super::methods::min,
        "nonzero" => crate::index::select::nonzero,
        "partition" => crate::index::select::partition,
        "prod" => super::methods::prod,
        "put" => crate::index::select::put,
        "ravel" => super::shape::ravel,
        "repeat" => crate::index::select::repeat,
        "reshape" => super::shape::reshape,
        "resize" => super::shape::resize,
        "round" => crate::index::select::round,
        "searchsorted" => crate::index::select::searchsorted,
        "setfield" => super::convert::setfield,
        "setflags" => super::convert::setflags,
        "sort" => crate::index::select::sort,
        "squeeze" => super::shape::squeeze,
        "std" => super::methods::std,
        "sum" => super::methods::sum,
        "swapaxes" => super::shape::swapaxes,
        "take" => crate::index::select::take,
        "to_device" => super::methods::to_device,
        "tobytes" => super::convert::tobytes,
        "tofile" => super::convert::tofile,
        "tolist" => super::convert::tolist,
        "trace" => crate::index::select::trace,
        "transpose" => super::shape::transpose,
        "var" => super::methods::var,
        "view" => super::convert::view,
    } class { "__class_getitem__" => class_getitem })
}

pub fn get_array<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.__array__"))
}

pub fn array_finalize<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.__array_finalize__"))
}

pub fn array_wrap<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.__array_wrap__"))
}

pub fn array_ufunc<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.__array_ufunc__"))
}

pub fn array_function<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.__array_function__"))
}

pub fn sizeof<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.__sizeof__"))
}

pub fn complex<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.__complex__"))
}

pub fn format<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.__format__"))
}

pub fn all<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.all"))
}

pub fn any<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.any"))
}

pub fn max<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.max"))
}

pub fn min<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.min"))
}

pub fn sum<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.sum"))
}

pub fn prod<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.prod"))
}

pub fn mean<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.mean"))
}

pub fn std<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.std"))
}

pub fn var<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.var"))
}

pub fn clip<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.clip"))
}

pub fn array_namespace<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.__array_namespace__"))
}

pub fn to_device<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("ndarray.to_device"))
}

pub fn class_getitem<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (cls, args);
    Err(todo("ndarray.__class_getitem__"))
}
