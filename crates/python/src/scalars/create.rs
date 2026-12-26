//! `np.float32(object)` and the other constructors (`@name@_arrtype_new` and the like in
//! `_core/src/multiarray/scalartypes.c.src`).

use pyo3::exceptions::{PyOverflowError, PyTypeError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyBytesMethods, PyComplex, PyDict, PyFloat, PyInt, PyString, PyTuple, PyType,
};
use rustynumpy_core::args::Casting;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::datetime::calendar::NAT;
use rustynumpy_core::dtype::{DType, DateTimeMeta, TypeNum};
use rustynumpy_core::warnings::Category;

use super::layout::{self, Bool, Double, Kind, make, make_as};
use super::{make_bytes_as, read, types};
use crate::runtime::args::{optional, required, with};
use crate::runtime::{Object, OrRaise, objects, text, warnings};
use crate::{array, coerce, dtype, parse_tuple};

/// Call `tp_new` of a Python type for a class derived from it.
pub(super) fn superclass_new<'py>(
    base: *mut ffi::PyTypeObject,
    class: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let kwargs = kwargs.map_or(std::ptr::null_mut(), |k| k.as_ptr());
    // SAFETY: a static type with this slot and valid arguments; the call returns a new reference or
    // sets an exception.
    unsafe {
        let made = match (*base).tp_new {
            Some(new) => new(class.as_type_ptr(), args.as_ptr(), kwargs),
            None => unreachable!("Python's types have constructors"),
        };
        Bound::from_owned_ptr_or_err(class.py(), made)
    }
}

/// [`superclass_new`], or `None` if it does not understand a single argument that arrays may.
fn from_superclass<'py>(
    base: *mut ffi::PyTypeObject,
    class: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Option<Object<'py>>> {
    match superclass_new(base, class, args, kwargs) {
        Ok(made) => Ok(Some(made)),
        Err(error) => {
            let named = match kwargs {
                Some(kwargs) => kwargs.cast::<PyDict>().is_ok_and(|k| !k.is_empty()),
                None => false,
            };
            if args.cast::<PyTuple>()?.len() != 1 || named { Err(error) } else { Ok(None) }
        }
    }
}

/// Is the object exactly an `int`, `float` or `bool`? Those have a single value without a look at
/// their methods.
#[inline]
fn is_simple(object: &Object<'_>) -> bool {
    object.is_exact_instance_of::<PyInt>()
        || object.is_exact_instance_of::<PyFloat>()
        || object.is_exact_instance_of::<PyBool>()
}

/// Does an array see items in the object? It is none, and does not know how to become one.
fn is_sequence(object: &Object<'_>) -> bool {
    // SAFETY: a valid object.
    let has_items = unsafe { ffi::PySequence_Check(object.as_ptr()) != 0 };
    has_items && !object.is_instance_of::<PyString>() && !object.is_instance_of::<PyBytes>()
}

/// `np.array(object, dtype)` for a type of numbers: a scalar, or an array if there are dimensions.
fn convert<'py, K: Kind>(
    class: &Bound<'py, PyType>,
    object: &Object<'py>,
) -> PyResult<Object<'py>> {
    let dtype = DType::builtin(K::NUM);
    let is_single = || -> PyResult<bool> {
        Ok(is_simple(object) || (!is_sequence(object) && coerce::array_of(object)?.is_none()))
    };
    if is_single()? {
        let mut element = [0u64; 2];
        let at = element.as_mut_ptr().cast::<u8>();
        // SAFETY: numbers have at most 16 bytes.
        let value = unsafe {
            objects::store(object, &dtype, at)?;
            read::<K>(at)
        };
        return make_as::<K>(class, value);
    }
    let array = coerce::from_any(object, Some(&dtype))?;
    let handle = array::this(&array).handle();
    if handle.ndim() > 0 {
        return Ok(array);
    }
    // SAFETY: the element of an array without dimensions, whose dtype was asked for.
    let value = unsafe {
        match handle.dtype().is_swapped() {
            true => layout::read_swapped::<K>(handle.data_ptr()),
            false => read::<K>(handle.data_ptr()),
        }
    };
    make_as::<K>(class, value)
}

/// `np.<number>(value=0, /)`
pub(super) fn number<'py, K: Kind>(
    class: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"|O", [c""], object: optional());
    match object {
        Some(object) => convert::<K>(class, &object),
        // Also for subclasses.
        // SAFETY: all types have a value of zeros.
        None => make::<K>(class.py(), unsafe { read::<K>([0u8; 16].as_ptr()) }),
    }
}

/// `np.float64(value=0, /)`
pub(super) fn float64<'py>(
    class: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    if kwargs.is_none()
        && let Ok(args) = args.cast_exact::<PyTuple>()
        && let [value] = args.as_slice()
        && let Ok(value) = value.cast_exact::<PyFloat>()
    {
        return make_as::<Double>(class, value.value());
    }
    match from_superclass(&raw mut ffi::PyFloat_Type, class, args, kwargs)? {
        Some(made) => Ok(made),
        None => number::<Double>(class, args, kwargs),
    }
}

/// `np.complex64(real=0, imag=0, /)` and its relatives, except `np.clongdouble`.
pub(super) fn complex<'py, K: Kind>(
    class: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"|OO", [c"", c""], real: optional(), imag: optional());
    let py = class.py();
    let Some(imag) = imag else {
        return match real {
            Some(object) => convert::<K>(class, &object),
            // SAFETY: a value of zeros.
            None => make::<K>(py, unsafe { read::<K>([0u8; 16].as_ptr()) }),
        };
    };
    // SAFETY: a valid object.
    let is_part = |o: &Object<'_>| unsafe {
        ffi::PyNumber_Check(o.as_ptr()) != 0 && ffi::PyComplex_Check(o.as_ptr()) == 0
    };
    if !real.as_ref().is_some_and(is_part) || !is_part(&imag) {
        return Err(PyTypeError::new_err(format!(
            "Could not convert arguments into a complex scalar. '{}' given.",
            text::lossy(&args.repr()?)
        )));
    }
    convert::<K>(class, &py.get_type::<PyComplex>().call1(args.cast::<PyTuple>()?)?)
}

/// `np.bool(value=False, /)`, which returns one of two objects.
pub(super) fn boolean<'py>(
    class: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"|O:bool_", [c""], object: optional());
    let py = class.py();
    let Some(object) = object else { return layout::boolean(py, false) };
    if let Ok(value) = object.cast_exact::<PyBool>() {
        return layout::boolean(py, value.is_true());
    }
    convert::<Bool>(&types::BOOL.get(py)?, &object)
}

/// `np.str_(object='', /)`, `np.str_(object=b'', encoding='utf-8', errors='strict')`
pub(super) fn string<'py>(
    class: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    if let Some(made) = from_superclass(&raw mut ffi::PyUnicode_Type, class, args, kwargs)? {
        return Ok(made);
    }
    flexible(class, args, kwargs, &DType::STR0, |class, scalar| {
        let args = (scalar,).into_pyobject(class.py())?;
        superclass_new(&raw mut ffi::PyUnicode_Type, class, args.as_any(), None)
    })
}

/// `np.bytes_(object=b'', /)`, `np.bytes_(object='', encoding, errors='strict')`
pub(super) fn bytes<'py>(
    class: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    if let Some(made) = from_superclass(&raw mut ffi::PyBytes_Type, class, args, kwargs)? {
        return Ok(made);
    }
    flexible(class, args, kwargs, &DType::BYTES0, |class, scalar| {
        make_bytes_as(class, scalar.cast::<PyBytes>()?.as_bytes())
    })
}

/// Text from what an array makes of the only argument. `copy` makes an instance of a subclass.
fn flexible<'py>(
    class: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
    dtype: &DType,
    copy: impl FnOnce(&Bound<'py, PyType>, &Object<'py>) -> PyResult<Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"|O", [c""], object: required());
    let made = array::scalar_or_array(coerce::from_any(&object, Some(dtype))?)?;
    match array::is_array(&made) || made.get_type().is(class) {
        true => Ok(made),
        false => copy(class, &made),
    }
}

/// `np.object_(value=None, /)` returns the object, or an array of the items of a sequence.
pub(super) fn object<'py>(
    class: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"|O:object_", [c""], object: optional());
    let py = class.py();
    match object {
        None => Ok(py.None().into_bound(py)),
        Some(object) => array::scalar_or_array(coerce::from_any(&object, Some(&DType::OBJECT))?),
    }
}

/// The arguments of the two constructors for dates and times.
fn date_arguments<'py>(
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<(Option<Object<'py>>, Option<DateTimeMeta>)> {
    parse_tuple!(args, kwargs, c"|OO", [c"", c""], object: optional(), unit: optional());
    let meta = unit.map(|unit| dtype::datetime::meta_from_object(&unit)).transpose()?;
    Ok((object, meta))
}

/// `np.datetime64(value='NaT', unit=None, /)`. Subclasses make instances of `np.datetime64`, too.
pub(super) fn datetime64<'py>(
    class: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = class.py();
    let (object, meta) = date_arguments(args, kwargs)?;
    let (value, meta) = match object {
        Some(object) => dtype::datetime::datetime_from_object(&object, meta, Casting::SameKind)?,
        None => (NAT, no_value(py, meta)?),
    };
    layout::make_datetime(py, &types::DATETIME64, value, meta)
}

/// `np.timedelta64(value=0, unit=None, /)`
pub(super) fn timedelta64<'py>(
    class: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = class.py();
    let (object, meta) = date_arguments(args, kwargs)?;
    let (value, meta) = match object {
        Some(object) => dtype::datetime::timedelta_from_object(&object, meta, Casting::SameKind)?,
        None => (0, no_value(py, meta)?),
    };
    layout::make_datetime(py, &types::TIMEDELTA64, value, meta)
}

/// The units of a date or a time without a value.
fn no_value(py: Python<'_>, meta: Option<DateTimeMeta>) -> PyResult<DateTimeMeta> {
    let meta = meta.unwrap_or(DateTimeMeta::GENERIC);
    if meta.base == DateTimeMeta::GENERIC.base {
        let message = "The 'generic' unit for NumPy timedelta is deprecated, and will raise an \
                       error in the future. Please use a specific unit instead.";
        warnings::warn(py, Category::Deprecation, message)?;
    }
    Ok(meta)
}

/// Is it an integer, for which `np.void` makes as many zeros?
fn is_length(object: &Object<'_>) -> bool {
    object.is_instance_of::<PyInt>()
        || types::INTEGER.is_instance(object)
        || array::extract(object).is_some_and(|a| a.ndim() == 0 && a.dtype().num().is_integer())
}

/// `np.void(length_or_data, /, dtype=None)`
pub(super) fn void<'py>(
    class: &Bound<'py, PyType>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"O|O&:void", [c"", c"dtype"],
        object: required(),
        given: with(|o| match dtype::optional_from_object(o)? {
            Some(dtype) => Ok(Some((dtype, dtype_object(o)?.unbind()))),
            None => Ok(None),
        }),
    );
    let py = class.py();
    let given = given.flatten();
    if given.is_none() && is_length(&object) {
        let length = length_of(&object)?;
        let length = length.filter(|&n| n <= i32::MAX as u64).ok_or_else(|| {
            PyOverflowError::new_err(format!(
                "size must be non-negative and not greater than {}",
                i32::MAX
            ))
        })?;
        return layout::void_of_zeros(class, (length as usize).max(1));
    }
    let Some((dtype, dtype_object)) = given else {
        if let Ok(bytes) = object.cast_exact::<PyBytes>() {
            let bytes = bytes.as_bytes();
            let dtype = DType::void(bytes.len());
            let element = NdArray::zeros((), &dtype).or_raise()?;
            // SAFETY: a new element of this length.
            unsafe { element.data_ptr().copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
            // Not an instance of `class`: NumPy makes these by way of an array too.
            let class = types::VOID.get(py)?;
            return layout::make_void(&class, element, dtype::object(py, &dtype)?, None);
        }
        return array::scalar_or_array(coerce::from_any(&object, Some(&DType::VOID0))?);
    };
    if dtype.num() != TypeNum::Void || dtype.subarray_parts().is_some() {
        return Err(PyTypeError::new_err(format!(
            "void: descr must be a `void` dtype that is not a subarray dtype (structured or \
             unstructured). Got '{}'.",
            text::short_repr(dtype_object.bind(py), 100)?
        )));
    }
    let array = coerce::from_any(&object, Some(&dtype))?;
    array::keep_dtype_object(&array, dtype_object.bind(py));
    array::scalar_or_array(array)
}

/// The `numpy.dtype` for what was given as `dtype=`.
fn dtype_object<'py>(given: &Object<'py>) -> PyResult<Object<'py>> {
    match dtype::of(given) {
        Some(_) => Ok(given.clone()),
        None => dtype::object(given.py(), &dtype::from_object(given)?),
    }
}

/// `int(object)` if it fits.
fn length_of(object: &Object<'_>) -> PyResult<Option<u64>> {
    // SAFETY: a valid object; the call returns a new reference or sets an exception.
    let int =
        unsafe { Bound::from_owned_ptr_or_err(object.py(), ffi::PyNumber_Long(object.as_ptr()))? };
    Ok(int.extract::<u64>().ok())
}
