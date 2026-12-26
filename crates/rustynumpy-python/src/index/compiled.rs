//! Helpers for `numpy.lib` (`compiled_base.c`).

use crate::array::coercion;
use crate::array::convert::check_copyswap;
use crate::array::ctors::*;
use crate::array::object::writing_to;
use crate::iter::nditer;
use crate::prelude::*;
use crate::scalar::api::unwrap_0d;
use crate::support::convert::*;
use crate::support::{detach_unless, foreign, imported_from};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::types::PyInt;
use rustynumpy_core::compiled::{self, Bincount, BitOrder, Interpolation, Ordinate, PackedBits};
use rustynumpy_core::dims::MAXDIMS;
use rustynumpy_core::index;
use rustynumpy_core::math::c128;
use std::borrow::Borrow;
use std::ffi::{CStr, CString, c_char, c_int};

/// `_place(input, mask, vals)`
pub fn place<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (array, mask, values) = args.parse_c_with(
        "place",
        ["input", "mask", "vals"],
        [],
        |[array, mask, values], []| {
            let array = array?;
            let array = array
                .cast::<PyArray>()
                .map_err(|_| wrong_argument("place", 1, full_name!(".ndarray"), array))?;
            Ok((array, mask?, values?))
        },
    )?;
    check_copyswap(array.dtype())?;
    // SAFETY: the array is valid.
    writing_to(&[array], || unsafe {
        index::place(&array.raw(), ObjectArg(mask), ObjectArg(values))
    })
    .or_raise()?;
    Ok(py.None().into_bound(py))
}

/// A one-dimensional array with elements of type `dtype` (`PyArray_ContiguousFromAny`).
fn vector<'py>(obj: &Obj<'py>, dtype: &DType) -> PyResult<Arr<'py>> {
    Ok(from_any(obj, &Wanted::from(dtype), 1, 1, ArrayFlags::DEFAULT.into())?.0)
}

pub fn bincount<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([list], [weights, minlength]) =
        args.parse_required("bincount", ["list"], ["|weights", "|minlength"])?;
    let values = match list.cast::<PyArray>() {
        Ok(array) => array.clone(),
        Err(_) => {
            // An empty list has no integers in it, but that does not matter.
            let array = from_any(list, &Wanted::ANYTHING, 1, 1, ArrayFlags::DEFAULT.into())?.0;
            if array.size() > 0 {
                array
            } else {
                vector(list, &DType::intp())?
            }
        }
    };
    let casting = if values.dtype().num().is_integer() {
        ArrayFlags::FORCECAST
    } else {
        ArrayFlags::NONE
    };
    let flags = ArrayFlags::DEFAULT | casting;
    let values = from_any(
        values.as_any(),
        &Wanted::from(&DType::intp()),
        1,
        1,
        flags.into(),
    )?
    .0;
    let minlength = match minlength {
        Some(minlength) if minlength.is_none() => {
            return Err(PyTypeError::new_err("use 0 instead of None for minlength"));
        }
        Some(minlength) => int_arg(minlength)?,
        None => 0,
    };
    let raw = values.raw();
    // SAFETY: the array is valid.
    let bins = unsafe { Bincount::new(&raw, minlength) }.or_raise()?;
    let weights = match weights.filter(|weights| !weights.is_none() && !bins.is_empty()) {
        Some(weights) => Some(vector(weights, &DType::of::<f64>())?),
        None => None,
    };
    let weights = weights.as_ref().map(|weights| weights.raw());
    let result = detach_unless(py, false, raw.size(), || match &weights {
        None => bins.count(),
        // SAFETY: the array is valid.
        Some(weights) => unsafe { bins.sum(weights) },
    });
    Ok(PyArray::from_allocated(py, result.or_raise()?)?.into_any())
}

/// `_monotonicity(x)`
pub fn monotonicity<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([x], []) = args.parse_c("_monotonicity", ["x"], [])?;
    let x = vector(x, &DType::of::<f64>())?;
    let raw = x.raw();
    // SAFETY: the array is valid.
    let direction = detach_unless(py, false, raw.size(), || unsafe {
        compiled::monotonicity(&raw)
    })
    .or_raise()?;
    Ok(PyInt::new(py, direction).into_any())
}

/// The value for points outside of the known ones.
type Fill<T> = fn(&Obj<'_>) -> PyResult<T>;

fn interpolate<'py, T: Ordinate>(
    args: &Args<'_, 'py>,
    name: &str,
    fill: Fill<T>,
) -> PyResult<Obj<'py>> {
    let ([x, xp, fp], [left, right]) =
        args.parse_required(name, ["x", "xp", "fp"], ["|left", "|right"])?;
    let double = DType::of::<f64>();
    let fp = vector(fp, &DType::of::<T>())?;
    let xp = vector(xp, &double)?;
    let x = from_any(x, &Wanted::from(&double), 0, 0, ArrayFlags::DEFAULT.into())?.0;
    let (raw, xp, fp) = (x.raw(), xp.raw(), fp.raw());
    // SAFETY: the arrays are valid.
    let points = unsafe { Interpolation::<T>::new(&raw, &xp, &fp) }.or_raise()?;
    let value = |obj: Option<&Obj<'py>>| match obj {
        Some(obj) if !obj.is_none() && !points.is_empty() => fill(obj).map(Some),
        _ => Ok(None),
    };
    let (left, right) = (value(left)?, value(right)?);
    let result = detach_unless(args.py(), false, raw.size(), || {
        points.evaluate(left, right)
    })
    .or_raise()?;
    unwrap_0d(PyArray::from_allocated(args.py(), result)?)
}

pub fn interp<'py>(_: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    interpolate::<f64>(args, "interp", |obj| obj.extract())
}

pub fn interp_complex<'py>(_: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    interpolate::<c128>(args, "interp_complex", |obj| {
        // SAFETY: both return -1 with an exception set if they fail.
        let part = |part: unsafe extern "C" fn(*mut ffi::PyObject) -> f64| unsafe {
            let value = part(obj.as_ptr());
            PyErr::take(obj.py()).map_or(Ok(value), Err)
        };
        Ok(c128 {
            re: part(ffi::PyComplex_RealAsDouble)?,
            im: part(ffi::PyComplex_ImagAsDouble)?,
        })
    })
}

/// An array of whatever integers were given (`astype_anyint`). The engine checks
/// that they are integers.
fn any_int<'py>(obj: &Obj<'py>) -> PyResult<Arr<'py>> {
    if let Ok(array) = obj.cast::<PyArray>() {
        return Ok(array.clone());
    }
    if coercion::discover(obj, MAXDIMS, None, None, CopyMode::IfNeeded)?
        .dtype
        .is_none()
    {
        return Err(index::empty_sequence_error()).or_raise();
    }
    as_any_array(obj)
}

pub fn ravel_multi_index<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (indices, dims, mode, order) = args.parse_c_with(
        "ravel_multi_index",
        ["multi_index", "dims"],
        ["mode", "order"],
        |[indices, dims], [mode, order]| {
            let (indices, dims) = (indices?, shape_arg(dims?)?);
            Ok((indices, dims, mode, order_arg(order, Order::C)?))
        },
    )?;
    if dims.len() + 1 > MAXDIMS {
        return Err(PyValueError::new_err(
            "too many dimensions passed to ravel_multi_index",
        ));
    }
    let modes = clipmode_sequence_arg(mode, dims.len())?;
    let count = indices
        .len()
        .ok()
        .filter(|_| is_sequence(indices))
        .unwrap_or(usize::MAX);
    // A wrong number of indices is reported by the engine once it gets there.
    let count = if count == dims.len() {
        count
    } else {
        usize::from(dims.is_empty())
    };
    let mut arrays = Vec::new();
    let items = (0..count).map(|i| {
        let array = indices
            .get_item(i)
            .and_then(|item| any_int(&item))
            .map_err(foreign)?;
        let raw = array.raw().detached();
        arrays.push(array);
        Ok(raw)
    });
    // SAFETY: `arrays` keeps the arrays alive.
    let result =
        unsafe { index::ravel_multi_index(items, &dims, |axis| modes[axis], order) }.or_raise()?;
    unwrap_0d(nditer::output_for(py, result, &arrays)?)
}

/// An array object along with its description for the engine.
struct HeldArray<'py> {
    raw: RawArray,
    _array: Arr<'py>,
}

impl Borrow<RawArray> for HeldArray<'_> {
    fn borrow(&self) -> &RawArray {
        &self.raw
    }
}

pub fn unravel_index<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (indices, shape, order) = args.parse_c_with(
        "unravel_index",
        ["indices", "shape"],
        ["order"],
        |[indices, shape], [order]| {
            let (indices, shape) = (indices?, shape_arg(shape?)?);
            Ok((indices, shape, order_arg(order, Order::C)?))
        },
    )?;
    let convert = || {
        let array = any_int(indices).map_err(foreign)?;
        Ok(HeldArray {
            raw: array.raw().detached(),
            _array: array,
        })
    };
    // SAFETY: the array is kept alive.
    let result = unsafe { index::unravel_index(convert, &shape, order) }.or_raise()?;
    let result = PyArray::from_allocated(py, result)?;
    let raw = result.raw();
    let last = raw.ndim() - 1;
    let views = (0..shape.len()).map(|axis| {
        let view = raw.index_axis(last, axis as isize);
        // SAFETY: a view of `result`, which is its base.
        unwrap_0d(unsafe { PyArray::from_raw(&view, result.as_any(), None, None)? })
    });
    Ok(PyTuple::new(py, views.collect::<PyResult<Vec<_>>>()?)?.into_any())
}

/// `add_docstring(obj, docstring)`: documents functions, types and descriptors
/// written in Rust from Python code.
pub fn add_docstring<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([obj, text], []) = args.parse_required("add_docstring", ["", ""], [])?;
    let none = py.None().into_bound(py);
    let flags = imported_from!(py, "sys", "flags")?;
    if flags.getattr(intern!(py, "optimize"))?.extract::<c_int>()? > 1 {
        return Ok(none);
    }
    let Ok(text) = text.cast::<PyString>() else {
        return Err(PyTypeError::new_err(
            "argument docstring of add_docstring should be a str",
        ));
    };
    let differs =
        |what: &str| PyRuntimeError::new_err(format!("{what} already has a different docstring"));
    if let Ok(class) = obj.cast::<PyType>()
        // SAFETY: a plain C API call on a live object.
        && unsafe { ffi::PyType_HasFeature(class.as_type_ptr(), ffi::Py_TPFLAGS_HEAPTYPE) != 0 }
    {
        // Such a class releases the memory of its docstring when it goes.
        return document_class(class, text);
    }
    // SAFETY: each struct is only accessed after its type was checked. The
    // string is kept alive forever by the reference that is leaked.
    unsafe {
        let ptr = obj.as_ptr();
        let ty = ffi::Py_TYPE(ptr);
        let field: Option<(*mut *const c_char, *const c_char)> =
            if ty == &raw mut ffi::PyCFunction_Type {
                let def = (*ptr.cast::<ffi::PyCFunctionObject>()).m_ml;
                Some((&raw mut (*def).ml_doc, (*def).ml_name))
            } else if ffi::PyType_Check(ptr) != 0 {
                let ty = ptr.cast::<ffi::PyTypeObject>();
                Some((&raw mut (*ty).tp_doc, (*ty).tp_name))
            } else if ty == &raw mut ffi::PyMemberDescr_Type {
                let def = (*ptr.cast::<ffi::PyMemberDescrObject>()).d_member;
                Some(((&raw mut (*def).doc).cast(), (*def).name))
            } else if ty == &raw mut ffi::PyGetSetDescr_Type {
                let def = (*ptr.cast::<ffi::PyGetSetDescrObject>()).d_getset;
                Some((&raw mut (*def).doc, (*def).name))
            } else if ty == &raw mut ffi::PyMethodDescr_Type {
                let def = (*ptr.cast::<ffi::PyMethodDescrObject>()).d_method;
                Some((&raw mut (*def).ml_doc, (*def).ml_name))
            } else {
                None
            };
        if let Some((field, name)) = field {
            let doc = ffi::PyUnicode_AsUTF8(text.as_ptr());
            if doc.is_null() {
                return Err(PyErr::fetch(py));
            }
            if (*field).is_null() {
                *field = doc;
                ffi::Py_INCREF(text.as_ptr());
            } else if CStr::from_ptr(*field).to_bytes().ends_with(b"\n--\n\n") {
                // It is only a signature so far. The interpreter gives one to C functions that
                // have no parameters or just one, but not to ours.
                let both = [*field, doc].map(|text| CStr::from_ptr(text).to_bytes());
                *field = CString::new(both.concat())?.into_raw();
            } else if CStr::from_ptr(*field) != CStr::from_ptr(doc) {
                let name = CStr::from_ptr(name).to_string_lossy();
                return Err(PyRuntimeError::new_err(format!(
                    "{name} method already has a different docstring"
                )));
            }
            if ffi::PyType_Check(ptr) != 0 {
                let dict = (*ptr.cast::<ffi::PyTypeObject>()).tp_dict;
                if !dict.is_null() && ffi::PyDict_CheckExact(dict) != 0 {
                    let dict = Borrowed::from_ptr(py, dict).cast_unchecked::<PyDict>();
                    let key = intern!(py, "__doc__");
                    if dict.get_item(key)?.is_some_and(|doc| doc.is_none()) {
                        dict.set_item(key, text)?;
                    }
                }
            }
            return Ok(none);
        }
    }
    let key = intern!(py, "__doc__");
    if let Some(old) = obj.getattr_opt(key)?
        && !old.is_none()
        && old.ne(text)?
    {
        return Err(differs("object"));
    }
    match obj.setattr(key, text) {
        Ok(()) => Ok(none),
        Err(_) => Err(PyTypeError::new_err(
            "Cannot set a docstring for that object",
        )),
    }
}

/// `add_docstring` for a class that was made by Python code.
fn document_class<'py>(
    class: &Bound<'py, PyType>,
    text: &Bound<'py, PyString>,
) -> PyResult<Obj<'py>> {
    let py = class.py();
    let key = intern!(py, "__doc__");
    let old = class.getattr(key)?;
    if old.is_none() {
        class.setattr(key, text)?;
    } else if old.ne(text)? {
        return Err(PyRuntimeError::new_err(format!(
            "{} method already has a different docstring",
            class.name()?
        )));
    }
    Ok(py.None().into_bound(py))
}

/// A result of the same class as `array`, which does not get to know that array.
fn as_class_of<'py>(array: &Arr<'py>, result: Allocated) -> PyResult<Obj<'py>> {
    let class = (!array.is_base_class()).then(|| array.get_type());
    PyArray::from_allocated_as(array.py(), result, class.as_ref(), None).map(Bound::into_any)
}

pub fn packbits<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (array, axis, order) = args.parse_c_with(
        "pack",
        ["in"],
        ["axis", "bitorder"],
        |[array], [axis, order]| {
            let (array, axis) = (array?, axis_arg(axis)?);
            let order = order.map(|order| text_arg(order, "pack", 3)).transpose()?;
            Ok((array, axis, order))
        },
    )?;
    let order = order.map_or(Ok(BitOrder::Big), |order| {
        BitOrder::for_packing(order).or_raise()
    })?;
    let array = as_any_array(array)?;
    let raw = array.raw();
    // SAFETY: the array is valid.
    let result = detach_unless(py, false, raw.size(), || unsafe {
        compiled::packbits(&raw, axis, order)
    });
    as_class_of(&array, result.or_raise()?)
}

pub fn unpackbits<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (array, axis, count, order) = args.parse_c_with(
        "unpack",
        ["in"],
        ["axis", "count", "bitorder"],
        |[array], [axis, count, order]| {
            let (array, axis) = (array?, axis_arg(axis)?);
            let order = order
                .map(|order| text_arg(order, "unpack", 4))
                .transpose()?;
            Ok((array, axis, count, order))
        },
    )?;
    let order = order.map_or(Ok(BitOrder::Big), |order| {
        BitOrder::for_unpacking(order).or_raise()
    })?;
    let array = as_any_array(array)?;
    let raw = array.raw();
    // SAFETY: the array is valid.
    let bits = unsafe { PackedBits::new(&raw, axis) }.or_raise()?;
    let count = count
        .filter(|count| !count.is_none())
        .map(int_arg)
        .transpose()?;
    let result = detach_unless(py, false, raw.size(), || bits.unpack(count, order));
    as_class_of(&array, result.or_raise()?)
}
