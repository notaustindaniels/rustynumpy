//! `ndarray` methods: protocols, and reductions that forward to Python
//! (`methods.c`). Other methods live next to related code; [`table`] lists all.

use super::convert;
use super::ctors::{Memory, no_copy_error, view_as, view_memory};
use crate::casting::can_cast_array_to;
use crate::descr::construct::optional_descr;
use crate::prelude::*;
use crate::scalar::api::unwrap_0d;
use crate::support::convert::{
    CopyMode, FastSequence, copy_arg, optional_bool_arg, text_arg, wrong_argument,
};
use crate::support::type_name_of;
use crate::ufunc::overrides::has_override;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::types::PyComplex;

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
        "__format__" => super::methods::format,
        "__reduce__" => super::pickle::reduce,
        "__reduce_ex__" => super::pickle::reduce_ex,
        "__setstate__" => super::pickle::setstate,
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
        "tofile" => super::file::tofile,
        "tolist" => super::convert::tolist,
        "trace" => crate::index::select::trace,
        "transpose" => super::shape::transpose,
        "var" => super::methods::var,
        "view" => super::convert::view,
    } none {
        "__dlpack_device__" => super::dlpack::dlpack_device,
        "__sizeof__" => super::methods::sizeof,
    } class { "__class_getitem__" => class_getitem })
}

/// `arr.__array__(dtype=None, *, copy=None)`
pub fn get_array<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (dtype, copy) =
        args.parse_c_with("__array__", [], ["dtype", "$copy"], |[], [dtype, copy]| {
            Ok((optional_descr(dtype)?, copy_arg(copy, CopyMode::IfNeeded)?))
        })?;
    let py = slf.py();
    let array = if slf.is_base_class() {
        slf.clone()
    } else {
        view_as(slf, Some(&super::ARRAY_TYPE.bind(py)))?
    };
    let dtype = dtype.map_or_else(|| slf.dtype().clone(), |descr| descr.dtype().clone());
    if copy != CopyMode::Always {
        if array.dtype().equiv(&dtype) {
            return Ok(array.into_any());
        }
        if copy == CopyMode::Never {
            return Err(no_copy_error());
        }
    }
    convert::cast_to(&array, &dtype, Order::C).map(Bound::into_any)
}

/// `arr.__array_finalize__(obj)` does nothing for `ndarray` itself.
pub fn array_finalize<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.one("ndarray.__array_finalize__")?;
    Ok(slf.py().None().into_bound(slf.py()))
}

/// The array and `return_scalar` from `__array_wrap__(array, context, return_scalar)`.
pub fn array_wrap_args<'a, 'py>(
    args: &Args<'a, 'py>,
    func: &str,
    return_scalar: bool,
) -> PyResult<(&'a Arr<'py>, bool)> {
    args.no_keywords(func)?;
    args.between("__array_wrap__", 1, 3)?;
    let array = &args.positional[0];
    let Ok(array) = array.cast::<PyArray>() else {
        return Err(wrong_argument(
            "__array_wrap__",
            1,
            full_name!(".ndarray"),
            array,
        ));
    };
    let return_scalar = optional_bool_arg(args.positional.get(2), return_scalar)?;
    Ok((array, return_scalar))
}

/// `arr.__array_wrap__(array, context=None, return_scalar=False)`: `array` with
/// the class of `arr`.
pub fn array_wrap<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (array, return_scalar) = array_wrap_args(args, "ndarray.__array_wrap__", false)?;
    if return_scalar && slf.is_base_class() && array.ndim() == 0 {
        return unwrap_0d(array.clone());
    }
    let class = slf.get_type();
    if class.is(array.get_type()) {
        return Ok(array.clone().into_any());
    }
    let (shape, strides) = (
        Dims::from_slice(array.dims()),
        Dims::from_slice(array.strides()),
    );
    let memory = Memory {
        data: array.data(),
        strides: Some(&strides),
        flags: array.flags(),
        base: Some(array.clone().into_any()),
        subtype: Some(&class),
        finalize: Some(slf.as_any()),
    };
    // SAFETY: the same memory, which the base keeps alive.
    unsafe { view_memory(&array.descr().clone(), &shape, memory).map(Bound::into_any) }
}

/// Whether any argument, output or mask of a ufunc call has an `__array_ufunc__`
/// of its own (`any_array_ufunc_overrides`).
fn any_ufunc_override(args: &Args<'_, '_>) -> bool {
    let out = args.keyword("out");
    let in_out = match out.map(|out| (out, out.cast_exact::<PyTuple>())) {
        Some((_, Ok(outputs))) => outputs.iter().any(|out| has_override(&out)),
        Some((out, Err(_))) => has_override(out),
        None => false,
    };
    in_out
        || args
            .positional
            .iter()
            .chain(args.keyword("where"))
            .any(has_override)
}

/// `arr.__array_ufunc__(ufunc, method, *inputs, **kwargs)`
pub fn array_ufunc<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let [ufunc, method, inputs @ ..] = args.positional else {
        return Err(PyTypeError::new_err(
            "__array_ufunc__ requires at least 2 arguments",
        ));
    };
    let inputs = Args {
        positional: inputs,
        ..*args
    };
    if any_ufunc_override(&inputs) {
        return Ok(py.NotImplemented().into_bound(py));
    }
    let Ok(method) = method.cast::<PyString>() else {
        return Err(PyTypeError::new_err(format!(
            "attribute name must be string, not '{}'",
            type_name_of(method)
        )));
    };
    ufunc
        .getattr(method)?
        .call(inputs.positional_tuple()?, inputs.keyword_dict()?.as_ref())
}

/// `arr.__array_function__(func, types, args, kwargs)`
pub fn array_function<'py>(_slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([func, types, positional, keywords], []) = args.parse_c(
        "__array_function__",
        ["func", "types", "args", "kwargs"],
        [],
    )?;
    let Ok(positional) = positional.cast_exact::<PyTuple>() else {
        return Err(PyTypeError::new_err("args must be a tuple."));
    };
    let Ok(keywords) = keywords.cast_exact::<PyDict>() else {
        return Err(PyTypeError::new_err("kwargs must be a dict."));
    };
    let types = FastSequence::new(
        types,
        c"types argument to ndarray.__array_function__ must be iterable",
    )?;
    crate::function_override::default_array_function(
        func,
        types.as_any(),
        positional.as_any(),
        Some(keywords.as_any()),
    )
}

/// Bytes used by the array object and the memory it owns.
pub fn sizeof<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    // SAFETY: a live type object.
    let basic = unsafe { (*slf.get_type_ptr()).tp_basicsize } as usize;
    let mut size = basic + 2 * slf.ndim() * size_of::<isize>();
    if slf.flags().contains(ArrayFlags::OWNDATA) {
        size += slf.size() * slf.itemsize();
    }
    Ok(size.into_pyobject(slf.py())?.into_any())
}

/// `complex(arr)`
pub fn complex<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("ndarray.__complex__")?;
    let py = slf.py();
    super::number::check_convertible_to_scalar(slf)?;
    let target = DType::builtin(TypeNum::CDouble);
    let is_object = slf.dtype().num().is_object();
    if !is_object && !can_cast_array_to(slf, &target, Casting::SameKind) {
        return Err(PyTypeError::new_err(format!(
            "Unable to convert {} to complex",
            slf.descr().repr()?
        )));
    }
    if is_object {
        // SAFETY: the array has one element.
        let value = unsafe { super::element::getitem(py, slf.dtype(), slf.data())? };
        return py.get_type::<PyComplex>().call1((value,));
    }
    let converted = convert::cast_to(slf, &target, Order::C)?;
    // SAFETY: the array has one element of the target type.
    unsafe { super::element::getitem(py, &target, converted.data()) }
}

/// `format(arr, spec)`
pub fn format<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    args.no_keywords("ndarray.__format__")?;
    let [spec] = args.exactly("__format__")?;
    if slf.ndim() == 0 {
        let value = unwrap_0d(slf.clone())?;
        return imported_from!(py, "builtins", "format")?.call1((value, spec));
    }
    let method = intern!(py, "__format__");
    // SAFETY: a type of the interpreter.
    let object = unsafe { Bound::from_borrowed_ptr(py, (&raw mut ffi::PyBaseObject_Type).cast()) };
    object.call_method1(method, (slf, spec))
}

/// Methods implemented in `numpy._core._methods`, which are called with the array
/// as an additional first argument (`NPY_FORWARD_NDARRAY_METHOD`).
macro_rules! forwarded {
    ($($name:ident => $target:literal),* $(,)?) => {$(
        pub fn $name<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
            forward(slf, args, imported!(slf.py(), "._core._methods", $target)?)
        }
    )*};
}

/// Calls `func(arr, *args, **kwargs)`.
pub fn forward<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>, func: &Obj<'py>) -> PyResult<Obj<'py>> {
    let mut all: SmallVec<[*mut ffi::PyObject; 8]> = SmallVec::new();
    all.push(slf.as_ptr());
    all.extend(args.positional.iter().chain(args.values).map(Bound::as_ptr));
    let names = match args.names {
        [] => None,
        names => Some(PyTuple::new(slf.py(), names)?),
    };
    // SAFETY: follows the vectorcall protocol.
    unsafe {
        let names = names.as_ref().map_or(std::ptr::null_mut(), Bound::as_ptr);
        let result = ffi::PyObject_Vectorcall(
            func.as_ptr(),
            all.as_ptr(),
            1 + args.positional.len(),
            names,
        );
        Bound::from_owned_ptr_or_err(slf.py(), result)
    }
}

forwarded! {
    all => "_all",
    any => "_any",
    max => "_amax",
    min => "_amin",
    sum => "_sum",
    prod => "_prod",
    mean => "_mean",
    std => "_std",
    var => "_var",
    clip => "_clip",
}

/// `obj.__array_namespace__(*, api_version=None)` of arrays and scalars.
pub fn namespace<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([], [version]) = args.parse_c("__array_namespace__", [], ["$api_version"])?;
    if let Some(version) = version.filter(|version| !version.is_none()) {
        let Ok(text) = version.cast::<PyString>() else {
            return Err(PyValueError::new_err(format!(
                "Only None and strings are allowed as the Array API version, but received: {}.",
                version.str()?
            )));
        };
        if !["2021.12", "2022.12", "2023.12", "2024.12"].contains(&&*text.to_string_lossy()) {
            return Err(PyValueError::new_err(format!(
                "Version \"{text}\" of the Array API Standard is not supported."
            )));
        }
    }
    Ok(py.import(package!())?.into_any())
}

pub fn array_namespace<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    namespace(slf.py(), args)
}

/// Checks the arguments of `to_device(device, /, *, stream=None)`.
pub fn check_to_device(args: &Args<'_, '_>) -> PyResult<()> {
    let (device, stream) =
        args.parse_c_with("to_device", [""], ["$stream"], |[device], [stream]| {
            Ok((text_arg(device?, "to_device", 1)?, stream))
        })?;
    if stream.is_some_and(|stream| !stream.is_none()) {
        return Err(PyValueError::new_err(
            "The stream argument in to_device() is not supported",
        ));
    }
    if device != "cpu" {
        return Err(PyValueError::new_err(format!(
            "Unsupported device: {device}. Only 'cpu' is accepted."
        )));
    }
    Ok(())
}

pub fn to_device<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    check_to_device(args)?;
    Ok(slf.clone().into_any())
}

/// `ndarray[shape, dtype]` in type annotations.
pub fn class_getitem<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let item = args.one("ndarray.__class_getitem__")?;
    let count = item.cast::<PyTuple>().map_or(1, |items| items.len());
    if count == 0 || count > 2 {
        return Err(PyTypeError::new_err(format!(
            "Too {} arguments for {}",
            if count > 2 { "many" } else { "few" },
            crate::support::py_type_name(cls)
        )));
    }
    // SAFETY: returns a new reference or fails.
    unsafe {
        Bound::from_owned_ptr_or_err(cls.py(), ffi::Py_GenericAlias(cls.as_ptr(), item.as_ptr()))
    }
}
