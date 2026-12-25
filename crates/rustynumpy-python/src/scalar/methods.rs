//! Methods and attributes of array scalars (`scalartypes.c.src`).

use crate::prelude::*;
use crate::support::todo;

pub fn generic_methods() -> *mut ffi::PyMethodDef {
    methods!(PyAny {
        "tolist" => tolist,
        "item" => item,
        "tobytes" => tobytes,
        "tofile" => tofile,
        "byteswap" => byteswap,
        "astype" => astype,
        "getfield" => getfield,
        "setfield" => setfield,
        "copy" => copy,
        "resize" => resize,
        "__array__" => get_array,
        "__array_wrap__" => array_wrap,
        "__sizeof__" => sizeof,
        "__copy__" => shallow_copy,
        "__deepcopy__" => deepcopy,
        "__reduce__" => reduce,
        "__setstate__" => setstate,
        "dumps" => dumps,
        "dump" => dump,
        "fill" => fill,
        "transpose" => transpose,
        "take" => take,
        "put" => put,
        "repeat" => repeat,
        "choose" => choose,
        "sort" => sort,
        "argsort" => argsort,
        "searchsorted" => searchsorted,
        "argmax" => argmax,
        "argmin" => argmin,
        "reshape" => reshape,
        "squeeze" => squeeze,
        "view" => view,
        "swapaxes" => swapaxes,
        "max" => max,
        "min" => min,
        "mean" => mean,
        "trace" => trace,
        "diagonal" => diagonal,
        "clip" => clip,
        "conj" => conj,
        "conjugate" => conjugate,
        "nonzero" => nonzero,
        "std" => std,
        "var" => var,
        "sum" => sum,
        "cumsum" => cumsum,
        "prod" => prod,
        "cumprod" => cumprod,
        "all" => all,
        "any" => any,
        "compress" => compress,
        "flatten" => flatten,
        "ravel" => ravel,
        "round" => round,
        "__format__" => format,
        "setflags" => setflags,
        "__array_namespace__" => array_namespace,
        "to_device" => to_device,
    })
}

pub fn generic_getset() -> *mut ffi::PyGetSetDef {
    getset!(PyAny {
        "ndim" => ndim;
        "flags" => flags;
        "shape" => shape;
        "strides" => strides;
        "data" => data;
        "itemsize" => itemsize;
        "size" => size;
        "nbytes" => nbytes;
        "base" => base;
        "dtype" => dtype;
        "real" => real;
        "imag" => imag;
        "flat" => flat;
        "T" => transposed;
        "device" => device;
        "__array_interface__" => interface;
        "__array_struct__" => struct_;
        "__array_priority__" => priority;
    })
}

pub fn number_methods() -> *mut ffi::PyMethodDef {
    methods!(PyAny {} class { "__class_getitem__" => number_class_getitem })
}

pub fn integer_methods() -> *mut ffi::PyMethodDef {
    methods!(PyAny { "__round__" => integer_round, "is_integer" => integer_is_integer })
}

pub fn integer_getset() -> *mut ffi::PyGetSetDef {
    getset!(PyAny { "numerator" => numerator; "denominator" => denominator; })
}

pub fn floating_methods() -> *mut ffi::PyMethodDef {
    methods!(PyAny { "__round__" => floating_round })
}

/// Methods that only one concrete type has; null for none.
pub fn methods_for(num: TypeNum) -> *mut ffi::PyMethodDef {
    match num {
        TypeNum::Void => methods!(PyAny { "getfield" => void_getfield, "setfield" => void_setfield }),
        _ => std::ptr::null_mut(),
    }
}

pub fn void_getset() -> *mut ffi::PyGetSetDef {
    getset!(PyAny { "flags" => void_flags; "dtype" => void_dtype; "base" => void_base; })
}

pub fn void_mapping() -> *mut ffi::PyMappingMethods {
    crate::support::leak_table([ffi::PyMappingMethods {
        mp_length: Some(slot!(len PyAny, void_len)),
        mp_subscript: Some(slot!(subscript PyAny, void_subscript)),
        mp_ass_subscript: Some(slot!(assign PyAny, void_assign)),
    }])
}

pub fn void_sequence() -> *mut ffi::PySequenceMethods {
    // SAFETY: null slots are valid.
    let empty: ffi::PySequenceMethods = unsafe { std::mem::zeroed() };
    crate::support::leak_table([ffi::PySequenceMethods { sq_length: Some(slot!(len PyAny, void_len)), ..empty }])
}

/// `tp_hash`, or `None` to inherit.
pub fn hash_slot(num: TypeNum) -> Option<ffi::hashfunc> {
    let _ = num;
    None
}

/// `tp_repr`, or `None` to inherit.
pub fn repr_slot(num: TypeNum) -> Option<ffi::reprfunc> {
    let _ = num;
    None
}

/// `tp_str`, or `None` to inherit.
pub fn str_slot(num: TypeNum) -> Option<ffi::reprfunc> {
    let _ = num;
    None
}

pub fn richcompare<'py>(slf: &Obj<'py>, other: &Obj<'py>, op: pyo3::basic::CompareOp) -> PyResult<Obj<'py>> {
    let _ = (slf, other, op);
    Err(todo("scalar comparison"))
}

/// `scalar[()]` and `scalar[...]`
pub fn subscript<'py>(slf: &Obj<'py>, key: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, key);
    Err(todo("generic.__getitem__"))
}

pub fn void_len(slf: &Obj<'_>) -> PyResult<usize> {
    let _ = slf;
    Err(todo("void.__len__"))
}

pub fn void_subscript<'py>(slf: &Obj<'py>, key: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, key);
    Err(todo("void.__getitem__"))
}

pub fn void_assign<'py>(slf: &Obj<'py>, key: &Obj<'py>, value: Option<&Obj<'py>>) -> PyResult<()> {
    let _ = (slf, key, value);
    Err(todo("void.__setitem__"))
}

pub fn tolist<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.tolist"))
}

pub fn item<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.item"))
}

pub fn tobytes<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.tobytes"))
}

pub fn tofile<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.tofile"))
}

pub fn byteswap<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.byteswap"))
}

pub fn astype<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.astype"))
}

pub fn getfield<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.getfield"))
}

pub fn setfield<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.setfield"))
}

pub fn copy<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.copy"))
}

pub fn resize<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.resize"))
}

pub fn get_array<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.__array__"))
}

pub fn array_wrap<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.__array_wrap__"))
}

pub fn sizeof<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.__sizeof__"))
}

pub fn shallow_copy<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.__copy__"))
}

pub fn deepcopy<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.__deepcopy__"))
}

pub fn reduce<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.__reduce__"))
}

pub fn setstate<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.__setstate__"))
}

pub fn dumps<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.dumps"))
}

pub fn dump<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.dump"))
}

pub fn fill<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.fill"))
}

pub fn transpose<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.transpose"))
}

pub fn take<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.take"))
}

pub fn put<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.put"))
}

pub fn repeat<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.repeat"))
}

pub fn choose<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.choose"))
}

pub fn sort<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.sort"))
}

pub fn argsort<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.argsort"))
}

pub fn searchsorted<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.searchsorted"))
}

pub fn argmax<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.argmax"))
}

pub fn argmin<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.argmin"))
}

pub fn reshape<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.reshape"))
}

pub fn squeeze<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.squeeze"))
}

pub fn view<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.view"))
}

pub fn swapaxes<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.swapaxes"))
}

pub fn max<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.max"))
}

pub fn min<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.min"))
}

pub fn mean<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.mean"))
}

pub fn trace<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.trace"))
}

pub fn diagonal<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.diagonal"))
}

pub fn clip<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.clip"))
}

pub fn conj<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.conj"))
}

pub fn conjugate<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.conjugate"))
}

pub fn nonzero<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.nonzero"))
}

pub fn std<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.std"))
}

pub fn var<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.var"))
}

pub fn sum<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.sum"))
}

pub fn cumsum<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.cumsum"))
}

pub fn prod<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.prod"))
}

pub fn cumprod<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.cumprod"))
}

pub fn all<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.all"))
}

pub fn any<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.any"))
}

pub fn compress<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.compress"))
}

pub fn flatten<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.flatten"))
}

pub fn ravel<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.ravel"))
}

pub fn round<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.round"))
}

pub fn format<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.__format__"))
}

pub fn setflags<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.setflags"))
}

pub fn array_namespace<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.__array_namespace__"))
}

pub fn to_device<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("generic.to_device"))
}

pub fn ndim<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.ndim"))
}

pub fn flags<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.flags"))
}

pub fn shape<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.shape"))
}

pub fn strides<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.strides"))
}

pub fn data<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.data"))
}

pub fn itemsize<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.itemsize"))
}

pub fn size<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.size"))
}

pub fn nbytes<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.nbytes"))
}

pub fn base<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.base"))
}

pub fn dtype<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.dtype"))
}

pub fn real<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.real"))
}

pub fn imag<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.imag"))
}

pub fn flat<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.flat"))
}

pub fn transposed<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.T"))
}

pub fn device<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.device"))
}

pub fn interface<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.__array_interface__"))
}

pub fn struct_<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.__array_struct__"))
}

pub fn priority<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("generic.__array_priority__"))
}

pub fn numerator<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("integer.numerator"))
}

pub fn denominator<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("integer.denominator"))
}

pub fn void_flags<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("void.flags"))
}

pub fn void_dtype<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("void.dtype"))
}

pub fn void_base<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let _ = slf;
    Err(todo("void.base"))
}

pub fn integer_round<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("integer.__round__"))
}

pub fn integer_is_integer<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("integer.is_integer"))
}

pub fn floating_round<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("floating.__round__"))
}

pub fn void_getfield<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("void.getfield"))
}

pub fn void_setfield<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (slf, args);
    Err(todo("void.setfield"))
}

pub fn number_class_getitem<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let _ = (cls, args);
    Err(todo("number.__class_getitem__"))
}
