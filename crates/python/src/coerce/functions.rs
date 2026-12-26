//! `np.array`, `np.zeros`, `np.arange` and their relatives
//! (`_core/src/multiarray/multiarraymodule.c`, and `_discover_array_parameters` in
//! `array_coercion.c`).

use std::ffi::CStr;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rustynumpy_core::args::{Casting, MAXDIMS, Order};
use rustynumpy_core::create::{self, CopytoOpts};
use rustynumpy_core::dtype::{DType, TypeArg};
use rustynumpy_core::error::Error;

use super::converters::{self, CopyMode};
use super::discover::discover;
use super::from_any::{Conversion, Need, from_any, from_object, sized};
use super::{Request, memory};
use crate::array::{self, NDARRAY};
use crate::dtype;
use crate::parse_args;
use crate::runtime::args::{any, boolean, int};
use crate::runtime::objects::type_name;
use crate::runtime::{Args, Method, Object, OrRaise, call};
use crate::ufunc::array_function;

/// The result of the argument `like=` for the function `np.<name>`, if it has one.
fn taken_over<'py>(
    name: &str,
    like: Option<&Object<'py>>,
    args: Args<'_, 'py>,
) -> PyResult<Option<Object<'py>>> {
    match like {
        Some(like) if !like.is_none() => array_function::creation(name, like, args),
        _ => Ok(None),
    }
}

fn copy_flag(mode: CopyMode) -> Option<bool> {
    match mode {
        CopyMode::Always => Some(true),
        CopyMode::Never => Some(false),
        CopyMode::IfNeeded => None,
    }
}

/// The only argument, if there are no others: most calls have one.
#[inline]
fn single<'a, 'py>(args: &Args<'a, 'py>) -> Option<&'a Object<'py>> {
    match args.positional() {
        [only] if args.keyword_values().is_empty() => Some(only),
        _ => None,
    }
}

/// `np.array(object, dtype=None, *, copy=True, order='K', subok=False, ndmin=0, ndmax=0, like=None)`
pub fn array<'py>(_: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    if let Some(object) = single(&args) {
        let how = Conversion { copy: Some(true), ..Default::default() };
        return from_object(object, &Request::default(), &how);
    }
    parse_args!(args, "array",
        object: "object" => any,
        request: "|dtype" => Request::parse; Request::default(),
        copy: "$copy" => converters::copy_mode; CopyMode::Always,
        order: "$order" => converters::order; None,
        subok: "$subok" => boolean; false,
        ndmin: "$ndmin" => int; 0,
        ndmax: "$ndmax" => int; MAXDIMS as i32,
        like: "$like" ? any,
    );
    if let Some(result) = taken_over("array", like, args)? {
        return Ok(result);
    }
    if !(0..=MAXDIMS as i32).contains(&ndmax) {
        return Err(PyValueError::new_err(format!(
            "ndmax must be in the range [0, NPY_MAXDIMS ({MAXDIMS})] "
        )));
    }
    let how = Conversion {
        copy: copy_flag(copy),
        order: order.unwrap_or(Order::K),
        subok,
        ndmin: ndmin as isize,
        ndmax: ndmax as isize,
    };
    from_object(object, &request, &how)
}

/// A function like `np.asarray`. The parser needs to know the name when it is compiled.
macro_rules! as_array {
    ($name:literal, $args:expr, $subok:expr) => {{
        if let Some(object) = single(&$args) {
            let how = Conversion { subok: $subok, ..Default::default() };
            return from_object(object, &Request::default(), &how);
        }
        parse_args!($args, $name,
            object: "a" => any,
            request: "|dtype" => Request::parse; Request::default(),
            order: "|order" => converters::order; None,
            _device: "$device" ? converters::device,
            copy: "$copy" => converters::copy_mode; CopyMode::IfNeeded,
            like: "$like" ? any,
        );
        if let Some(result) = taken_over($name, like, $args)? {
            return Ok(result);
        }
        let order = order.unwrap_or(Order::K);
        let how = Conversion { copy: copy_flag(copy), order, subok: $subok, ..Default::default() };
        from_object(object, &request, &how)
    }};
}

/// The entry for a function like `np.asarray`, which returns arrays as they are if there are no other
/// arguments.
pub const fn keeps_arrays<F>(name: &'static CStr, function: F) -> Method
where
    F: for<'a, 'py> Fn(&'a Object<'py>, Args<'a, 'py>) -> PyResult<Object<'py>> + Copy,
{
    /// Such calls take a few nanoseconds, so that the preparations for Rust code would show.
    unsafe extern "C" fn entry<F>(
        slf: *mut ffi::PyObject,
        args: *const *mut ffi::PyObject,
        count: isize,
        names: *mut ffi::PyObject,
    ) -> *mut ffi::PyObject
    where
        F: for<'a, 'py> Fn(&'a Object<'py>, Args<'a, 'py>) -> PyResult<Object<'py>> + Copy,
    {
        // SAFETY: Python passes `count` objects and perhaps the names of more.
        unsafe {
            if count == 1 && names.is_null() && ffi::Py_TYPE(*args) == NDARRAY.as_ptr() {
                return ffi::Py_NewRef(*args);
            }
            call::fastcall_keywords::<F>(slf, args, count, names)
        }
    }
    let _ = function;
    // SAFETY: the function returns a new reference, or null and an exception.
    unsafe { Method::raw_fastcall_keywords(name, entry::<F>) }
}

/// `np.asarray(a, dtype=None, order=None, *, device=None, copy=None, like=None)`
pub fn asarray<'py>(_: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    as_array!("asarray", args, false)
}

/// `np.asanyarray(a, dtype=None, order=None, *, device=None, copy=None, like=None)`
pub fn asanyarray<'py>(_: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    as_array!("asanyarray", args, true)
}

macro_rules! as_contiguous {
    ($name:literal, $args:expr, $order:expr) => {{
        let how = Conversion { order: $order, ndmin: 1, ..Default::default() };
        if let Some(object) = single(&$args) {
            return from_object(object, &Request::default(), &how);
        }
        parse_args!($args, $name,
            object: "a" => any,
            request: "|dtype" => Request::parse; Request::default(),
            like: "$like" ? any,
        );
        if let Some(result) = taken_over($name, like, $args)? {
            return Ok(result);
        }
        from_object(object, &request, &how)
    }};
}

/// `np.ascontiguousarray(a, dtype=None, *, like=None)`
pub fn ascontiguousarray<'py>(_: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    as_contiguous!("ascontiguousarray", args, Order::C)
}

/// `np.asfortranarray(a, dtype=None, *, like=None)`
pub fn asfortranarray<'py>(_: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    as_contiguous!("asfortranarray", args, Order::F)
}

macro_rules! filled {
    ($name:literal, $slf:expr, $args:expr, $make:expr) => {{
        parse_args!($args, $name,
            shape: "shape" => converters::shape,
            request: "|dtype" => Request::parse; Request::default(),
            order: "|order" => converters::order; None,
            _device: "$device" ? converters::device,
            like: "$like" ? any,
        );
        if let Some(result) = taken_over($name, like, $args)? {
            return Ok(result);
        }
        let order = order.unwrap_or(Order::C);
        if !matches!(order, Order::C | Order::F) {
            return Err(PyValueError::new_err("only 'C' or 'F' order is permitted"));
        }
        let dtype = match &request.arg {
            None => DType::F64,
            Some(TypeArg::Class(class)) => sized(class.default_dtype()),
            Some(TypeArg::Instance(dtype)) => sized(dtype.clone()),
        };
        let shape = array::make::lengths(&shape)?;
        let handle = $make(&shape, &dtype, order).or_raise()?;
        let made = array::new($slf.py(), handle)?;
        request.keep(&made);
        Ok(made)
    }};
}

/// `np.zeros(shape, dtype=float, order='C', *, device=None, like=None)`
pub fn zeros<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    filled!("zeros", slf, args, create::zeros_order)
}

/// `np.empty(shape, dtype=float, order='C', *, device=None, like=None)`
pub fn empty<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    filled!("empty", slf, args, |shape: &[usize], dtype, order| {
        let made = create::empty_order(shape, dtype, order)?;
        memory::fill_with_none(&made);
        Ok::<_, Error>(made)
    })
}

/// `np.arange([start,] stop[, step,], dtype=None, *, device=None, like=None)`
pub fn arange<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "arange",
        start: "|start" ? any,
        stop: "|stop" ? any,
        step: "|step" ? any,
        request: "|dtype" ? any,
        device: "$device" ? any,
        like: "$like" ? any,
    );
    let dtype = request.map_or(Ok(None), dtype::optional_from_object)?;
    device.map(converters::device).transpose()?;
    if let Some(result) = taken_over("arange", like, args)? {
        return Ok(result);
    }
    let missing = || PyTypeError::new_err("arange() requires stop to be specified.");
    let (start, stop) = match (start, stop) {
        (_, None) if args.positional().is_empty() => return Err(missing()),
        (Some(start), stop) => (start, stop),
        (None, stop) => (stop.ok_or_else(missing)?, None),
    };
    let made = super::arange::arange(
        start,
        stop.filter(|stop| !stop.is_none()),
        step.filter(|step| !step.is_none()),
        dtype,
    )?;
    let made = array::new(slf.py(), made)?;
    if let Some(request) = request {
        array::keep_dtype_object(&made, request);
    }
    Ok(made)
}

/// `_discover_array_parameters(object, dtype=None)`: the dtype and shape of `np.array(object)`.
pub fn discover_array_parameters<'py>(
    slf: &Object<'py>,
    args: Args<'_, 'py>,
) -> PyResult<Object<'py>> {
    parse_args!(args, "_discover_array_parameters",
        object: "" => any,
        request: "|dtype" => Request::parse; Request::default(),
    );
    let py = slf.py();
    let found = discover(object, MAXDIMS, &request, Some(false))?;
    let dtype = match (request.object, found.dtype) {
        (Some(object), _) => object,
        (None, Some(dtype)) => dtype::object(py, &dtype)?,
        (None, None) => py.None().into_bound(py),
    };
    let shape = PyTuple::new(py, found.shape.iter())?.into_any();
    Ok(PyTuple::new(py, [dtype, shape])?.into_any())
}

/// `np.copyto(dst, src, casting='same_kind', where=True)`
pub fn copyto<'py>(_: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "copyto",
        dst: "dst" => any,
        src: "src" => any,
        casting: "|casting" => converters::casting; Casting::SameKind,
        mask: "|where" ? any,
    );
    if !array::is_array(dst) {
        return Err(PyTypeError::new_err(format!(
            "copyto() argument 1 must be a numpy.ndarray, not {}",
            type_name(dst)
        )));
    }
    let src = super::operand(src)?;
    let where_ = match mask {
        // The mask may only be cast safely: integers are refused.
        Some(mask) => {
            let request = Request::of(Some(&DType::BOOL));
            let (mask, _) = from_any(mask, &request, 0, MAXDIMS, Need::default())?;
            Some(array::this(&mask).handle())
        }
        None => None,
    };
    let opts = CopytoOpts { casting, where_, ..CopytoOpts::default() };
    // Conversions of objects run Python code, which can replace the array inside.
    create::copyto_with(&array::this(dst).handle(), src, &opts).or_raise()?;
    Ok(args.py().None().into_bound(args.py()))
}
