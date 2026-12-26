//! From Python objects to arrays (`_core/src/multiarray/array_coercion.c`, `ctors.c`).
//!
//! | function | what it is |
//! |---|---|
//! | [`from_any`] | `np.asanyarray(object, dtype)`: an array object |
//! | [`to_array`] | the same as a handle, for functions that only read |
//! | [`copy_object`] | `dest[...] = object` |
//! | [`converters`] | arguments that are not arrays |
//!
//! Sequences, plain Python scalars, arrays and objects with `__array__` are understood.

pub mod converters;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyComplex, PyFloat, PyInt, PyList, PyString, PyTuple};
use rustynumpy_core::args::{Casting, Dims, Order, Strides};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::create::{self, ArangeOpts, ArrayOpts, CopytoOpts, IntoArray, Nested};
use rustynumpy_core::dtype::{DType, TypeNum};
use rustynumpy_core::element::c128;
use rustynumpy_core::operand::Operand;
use rustynumpy_core::scalar::Scalar;

use crate::array;
use crate::dtype;
use crate::parse_args;
use crate::runtime::args::{any, boolean};
use crate::runtime::{Args, Object, OrRaise, objects, pyint};
use crate::scalars;
use crate::ufunc::array_function;

/// The value of an object that is not an array for the core crates. With `objects` every value that
/// is no list or tuple, or is nested deeper than `depth`, stands for itself.
fn nested(object: &Object<'_>, objects: bool, depth: usize) -> PyResult<Nested> {
    if let Some(array) = array_of(object)? {
        return Ok(Nested::Array(array));
    }
    if depth > 0 || !objects {
        let items = |items: Vec<Object<'_>>| {
            items
                .iter()
                .map(|item| nested(item, objects, depth.saturating_sub(1)))
                .collect::<PyResult<Vec<_>>>()
        };
        if let Ok(list) = object.cast::<PyList>() {
            return Ok(Nested::List(items(list.iter().collect())?));
        }
        if let Ok(tuple) = object.cast::<PyTuple>() {
            return Ok(Nested::Tuple(items(tuple.iter().collect())?));
        }
    }
    if objects {
        return Ok(objects::to_element(object.clone()).into_nested());
    }
    let scalar = |value: Scalar| create::array(value).or_raise().map(Nested::Values);
    if object.is_instance_of::<PyBool>() {
        Ok(object.is_truthy()?.into_nested())
    } else if let Ok(int) = object.cast::<PyInt>() {
        Ok(pyint::from_python(int)?.into_nested())
    } else if object.is_instance_of::<PyFloat>() {
        Ok(object.extract::<f64>()?.into_nested())
    } else if let Ok(value) = object.cast::<PyComplex>() {
        use pyo3::types::PyComplexMethods;
        Ok(c128::new(value.real(), value.imag()).into_nested())
    } else if let Ok(text) = object.cast::<PyString>() {
        scalar(Scalar::Str(code_points(text)))
    } else if let Ok(bytes) = object.cast::<PyBytes>() {
        scalar(Scalar::Bytes(bytes.as_bytes().to_vec()))
    } else {
        Ok(objects::to_element(object.clone()).into_nested())
    }
}

fn code_points(text: &Bound<'_, PyString>) -> Vec<u32> {
    let length = text.len().unwrap_or(0) as isize;
    // SAFETY: the index is in range.
    (0..length).map(|i| unsafe { pyo3::ffi::PyUnicode_ReadChar(text.as_ptr(), i) }).collect()
}

/// An array, or what the method `__array__` of an object returns.
pub(crate) fn array_of(object: &Object<'_>) -> PyResult<Option<NdArray>> {
    if let Some(array) = array::extract(object) {
        return Ok(Some(array));
    }
    if scalars::is_scalar(object) {
        return scalars::to_array0d(object).map(Some);
    }
    let py = object.py();
    if object.is_instance_of::<pyo3::types::PyType>() {
        return Ok(None);
    }
    match object.getattr_opt(pyo3::intern!(py, "__array__"))? {
        Some(method) => Ok(array::extract(&method.call0()?)),
        None => Ok(None),
    }
}

/// `np.asarray(object, dtype)` as a handle; arrays that have the dtype are not copied.
pub fn to_array(object: &Object<'_>, dtype: Option<&DType>) -> PyResult<NdArray> {
    to_array_with(object, &ArrayOpts { dtype: dtype.cloned(), copy: None, ..Default::default() })
}

/// `np.array(object, copy=None, ndmax=1)`: a single value or a list of them.
pub fn to_vector(object: &Object<'_>) -> PyResult<NdArray> {
    to_array_with(object, &ArrayOpts { copy: None, ndmax: 1, ..Default::default() })
}

/// `np.array(object, ...)` with all its options.
pub fn to_array_with(object: &Object<'_>, opts: &ArrayOpts) -> PyResult<NdArray> {
    let objects = opts.dtype.as_ref().is_some_and(|d| d.num() == TypeNum::Object);
    create::array_with(nested(object, objects, opts.ndmax as usize)?, opts).or_raise()
}

/// `np.asanyarray(object, dtype)`: arrays that have the dtype are returned as they are
/// (`PyArray_FromAny` with `NPY_ARRAY_ENSUREARRAY` cleared).
pub fn from_any<'py>(object: &Object<'py>, dtype: Option<&DType>) -> PyResult<Object<'py>> {
    if array::is_array(object)
        && dtype.is_none_or(|d| array::this(object).borrow().dtype().is_equivalent(d))
    {
        return Ok(object.clone());
    }
    array::new(object.py(), to_array(object, dtype)?)
}

/// The operand for an argument of a ufunc: Python numbers keep their weak type.
pub fn operand(object: &Object<'_>) -> PyResult<Operand> {
    if let Some(array) = array_of(object)? {
        return Ok(Operand::Array(array));
    }
    if object.is_exact_instance_of::<PyInt>() {
        return Ok(pyint::from_index(object)?.into());
    }
    if object.is_exact_instance_of::<PyFloat>() {
        return Ok(object.extract::<f64>()?.into());
    }
    if object.is_exact_instance_of::<PyComplex>() {
        use pyo3::types::PyComplexMethods;
        let value = object.cast::<PyComplex>()?;
        return Ok(c128::new(value.real(), value.imag()).into());
    }
    to_array(object, None).map(Operand::Array)
}

/// `numpy.copyto(dst, src, casting='same_kind', where=True)`
pub fn copyto<'a, 'py>(_: &'a Object<'py>, args: Args<'a, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "copyto",
        dst: "dst" => any,
        src: "src" => any,
        casting: "|casting" => converters::casting; Casting::SameKind,
        mask: "|where" ? any,
    );
    if !array::is_array(dst) {
        return Err(PyTypeError::new_err(format!(
            "copyto() argument 1 must be a numpy.ndarray, not {}",
            objects::type_name(dst)
        )));
    }
    let src = operand(src)?;
    let where_ = mask.map(|mask| to_array(mask, Some(&DType::BOOL))).transpose()?;
    let opts = CopytoOpts { casting, where_, ..CopytoOpts::default() };
    // Conversions of objects run Python code, which can replace the array inside.
    let dst = array::extract(dst).unwrap_or_else(|| unreachable!("an array"));
    create::copyto_with(&dst, src, &opts).or_raise()?;
    Ok(args.py().None().into_bound(args.py()))
}

/// `dest[...] = value` (`PyArray_CopyObject`). The caller has checked that `dest` may be written to.
pub fn copy_object(dest: &NdArray, value: &Object<'_>) -> PyResult<()> {
    if let Some(source) = array_of(value)? {
        return dest.assign(&source).or_raise();
    }
    let dtype = dest.dtype();
    let num = dtype.num();
    let sequence = value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>();
    if dtype::is_plain(num) && (dest.ndim() == 0 || !sequence) {
        return dest.assign(&element(dtype, value)?).or_raise();
    }
    let opts = ArrayOpts {
        dtype: Some(dtype.clone()),
        copy: None,
        ndmax: dest.ndim() as isize,
        ..Default::default()
    };
    dest.assign(&to_array_with(value, &opts)?).or_raise()
}

/// A single element with a value, which may not be a sequence unless the dtype has fields: a new
/// array without dimensions (`PyArray_Pack`).
pub fn element(dtype: &DType, value: &Object<'_>) -> PyResult<NdArray> {
    let made = NdArray::zeros((), dtype).or_raise()?;
    // SAFETY: a new element.
    unsafe { store(value, &made, made.data_ptr())? };
    Ok(made)
}

/// Assign to one element of a writeable array (`PyArray_Pack`).
///
/// # Safety
/// `at` must be the address of an element of `array`.
pub unsafe fn store(value: &Object<'_>, array: &NdArray, at: *mut u8) -> PyResult<()> {
    let dtype = array.dtype();
    let num = dtype.num();
    // Objects are not looked at. Other arrays are cast, which differs from converting a number.
    if num == TypeNum::Object
        || (dtype::is_plain(num) && array_of(value)?.is_none_or(|array| array.ndim() != 0))
    {
        // SAFETY: the element is valid, and `array` keeps its memory alive.
        return unsafe { objects::store(value, dtype, at) };
    }
    match array_of(value)? {
        Some(source) => {
            // SAFETY: a single element of the array.
            let element = unsafe { array.view_raw(at, dtype.clone(), Dims::new(), Strides::new()) };
            element.fill(source).or_raise()
        }
        // SAFETY: the element is valid, and `array` keeps its memory alive.
        None => unsafe { objects::store(value, dtype, at) },
    }
}

// ---------------------------------------------------------------------------------------------
// module functions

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

/// `np.array(object, dtype=None, *, copy=True, order='K', subok=False, ndmin=0)`
pub fn array<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "array",
        object: "object" => any,
        dtype: "|dtype" ? any,
        copy: "$copy" => converters::copy_mode; converters::CopyMode::Always,
        order: "$order" => converters::order; None,
        subok: "$subok" => boolean; false,
        ndmin: "$ndmin" => converters::int; 0,
        like: "$like" ? any,
    );
    let wanted = dtype.map_or(Ok(None), dtype::optional_for_new_array)?;
    if let Some(result) = taken_over("array", like, args)? {
        return Ok(result);
    }
    let opts = ArrayOpts {
        dtype: wanted.clone(),
        copy: match copy {
            converters::CopyMode::Always => Some(true),
            converters::CopyMode::Never => Some(false),
            converters::CopyMode::IfNeeded => None,
        },
        order: order.unwrap_or(Order::K),
        ndmin: ndmin as isize,
        ..Default::default()
    };
    let result = to_array_with(object, &opts)?;
    if let Some(own) = array::extract(object)
        && opts.copy != Some(true)
        && own.data_ptr() == result.data_ptr()
        && own.ndim() == result.ndim()
        && (subok || array::is_exact(object))
    {
        return Ok(object.clone());
    }
    let made = match subok && array::is_array(object) {
        true => array::create(slf.py(), &object.get_type(), result, Some(object), None)?,
        false => array::new(slf.py(), result)?,
    };
    if let (true, Some(given)) = (wanted.is_some(), dtype) {
        array::keep_dtype_object(&made, given);
    }
    Ok(made)
}

/// `np.zeros(shape, dtype=float, order='C')`
pub fn zeros<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    filled(slf, args, true)
}

/// `np.empty(shape, dtype=float, order='C')`
pub fn empty<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    filled(slf, args, false)
}

fn filled<'py>(slf: &Object<'py>, args: Args<'_, 'py>, zero: bool) -> PyResult<Object<'py>> {
    parse_args!(args, "empty",
        shape: "shape" => converters::shape,
        dtype: "|dtype" ? any,
        order: "|order" => converters::order; None,
        _device: "$device" ? converters::device,
        like: "$like" ? any,
    );
    let wanted = dtype.map_or(Ok(DType::F64), dtype::for_new_array)?;
    if let Some(result) = taken_over(if zero { "zeros" } else { "empty" }, like, args)? {
        return Ok(result);
    }
    let shape = array::make::lengths(&shape)?;
    let order = order.unwrap_or(Order::C);
    let handle = match zero {
        true => create::zeros_order(&shape, &wanted, order),
        false => create::empty_order(&shape, &wanted, order),
    };
    let made = array::new(slf.py(), handle.or_raise()?)?;
    if let Some(given) = dtype {
        array::keep_dtype_object(&made, given);
    }
    Ok(made)
}

/// `np.arange([start,] stop[, step,], dtype=None)`
pub fn arange<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "arange",
        start: "|start" ? any,
        stop: "|stop" ? any,
        step: "|step" ? any,
        dtype: "|dtype" ? any,
        _device: "$device" ? converters::device,
        like: "$like" ? any,
    );
    let dtype = dtype.map_or(Ok(None), dtype::optional_for_new_array)?;
    if let Some(result) = taken_over("arange", like, args)? {
        return Ok(result);
    }
    let number = |given: Option<&Object<'py>>, default: i64| match given {
        Some(value) if !value.is_none() => operand(value),
        _ => Ok(Operand::from(default)),
    };
    let (start, stop) = match stop {
        Some(stop) if !stop.is_none() => (number(start, 0)?, operand(stop)?),
        _ => (Operand::from(0i64), number(start, 0)?),
    };
    let opts = ArangeOpts { dtype, ..Default::default() };
    array::new(slf.py(), create::arange_with(start, stop, number(step, 1)?, &opts).or_raise()?)
}
