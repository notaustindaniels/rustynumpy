//! Casting and promotion functions (`convert_datatype.c`, `multiarraymodule.c`).

use crate::array::ctors::as_any_array;
use crate::array::element::setitem;
use crate::descr::construct::{from_object, optional_descr};
use crate::prelude::*;
use crate::scalar;
use crate::support::convert::casting_arg;
use crate::support::type_name_of;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::types::{PyComplex, PyFloat, PyInt};
use rustynumpy_core::dtype::{self, DTypeClass, OpType, can_cast_types};

/// The dtype of a class that holds any value of `dtype`, as `astype(class)`
/// needs it (`PyArray_CastDescrToDType`).
pub fn cast_descr_to_class(from: &DType, class: DTypeClass) -> PyResult<DType> {
    match class {
        DTypeClass::Num(num) => dtype::cast_to_class(from, num).or_raise(),
        class => Ok(class.default_dtype()),
    }
}

/// `PyArray_CanCastArrayTo`
pub fn can_cast_array_to(array: &Arr<'_>, to: &DType, casting: Casting) -> bool {
    can_cast_types(array.dtype(), to, casting)
}

/// `npy_set_invalid_cast_error`
pub fn invalid_cast_error(from: &DType, to: &DType, casting: Casting, scalar: bool) -> PyErr {
    let what = if scalar { "scalar" } else { "array data" };
    // SAFETY: called while handling a Python call.
    let py = unsafe { Python::assume_attached() };
    let repr = |dtype: &DType| -> PyResult<String> {
        Ok(PyDescr::from_dtype(py, dtype)
            .repr()?
            .to_string_lossy()
            .into_owned())
    };
    match (repr(from), repr(to)) {
        (Ok(from), Ok(to)) => PyTypeError::new_err(format!(
            "Cannot cast {what} from {from} to {to} according to the rule '{casting}'"
        )),
        (Err(err), _) | (_, Err(err)) => err,
    }
}

/// The error for values of a dtype that no dtype of a class is made for
/// (`PyArray_CastDescrToDType`).
#[cold]
pub fn no_instance_error(from: &DType, class: &Bound<'_, PyType>) -> PyErr {
    let texts = PyDescr::from_dtype(class.py(), from).str();
    match texts.and_then(|from| Ok((from, class.str()?))) {
        Ok((from, class)) => PyTypeError::new_err(format!(
            "cannot cast dtype {} to {}.",
            from.to_string_lossy(),
            class.to_string_lossy()
        )),
        Err(err) => err,
    }
}

/// The class of Python numbers that adapt to the arrays they are combined with
/// (NEP 50), `None` for everything else, including instances of subclasses.
#[inline]
pub fn weak_class(obj: &Obj<'_>) -> Option<DTypeClass> {
    if obj.is_exact_instance_of::<PyInt>() {
        Some(DTypeClass::PyInt)
    } else if obj.is_exact_instance_of::<PyFloat>() {
        Some(DTypeClass::PyFloat)
    } else if obj.is_exact_instance_of::<PyComplex>() {
        Some(DTypeClass::PyComplex)
    } else {
        None
    }
}

/// How an object takes part in the choice of a common dtype, given the array made
/// from it.
pub fn op_type(obj: &Obj<'_>, array: &Arr<'_>) -> OpType {
    match weak_class(obj) {
        Some(DTypeClass::PyInt) => OpType::PyInt,
        Some(DTypeClass::PyFloat) => OpType::PyFloat,
        Some(DTypeClass::PyComplex) => OpType::PyComplex,
        _ => OpType::Concrete(array.dtype().clone()),
    }
}

/// `PyArray_IsPythonNumber`
pub fn is_python_number(obj: &Obj<'_>) -> bool {
    obj.is_instance_of::<PyFloat>()
        || obj.is_instance_of::<PyComplex>()
        || obj.is_instance_of::<PyInt>()
}

/// Replaces the array made from a Python `int`, `float` or `complex` once the
/// dtype to use for it is known (`npy_update_operand_for_scalar`).
pub fn update_operand_for_scalar<'py>(
    array: Arr<'py>,
    scalar: &Obj<'py>,
    dtype: &DType,
    casting: Casting,
) -> PyResult<Arr<'py>> {
    if array.dtype().equiv(dtype) {
        return Ok(array);
    }
    let py = array.py();
    if casting == Casting::Equiv && !dtype.num().is_object() {
        return Err(PyTypeError::new_err(format!(
            "cannot cast Python {} to {} under the casting rule 'equiv'",
            type_name_of(scalar),
            PyDescr::from_dtype(py, dtype).str()?
        )));
    }
    let array = PyArray::empty(py, &[], dtype, Order::C)?;
    // SAFETY: a new array with one element.
    unsafe { setitem(dtype, scalar, array.data())? };
    Ok(array)
}

/// `can_cast(from_, to, casting='safe')`
pub fn can_cast<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([from, to], [casting]) = args.parse_required("can_cast", ["from_", "to"], ["|casting"])?;
    let to = optional_descr(Some(to))?;
    let casting = casting_arg(casting, Casting::Safe)?;
    let missing =
        || PyTypeError::new_err("did not understand one of the types; 'None' not accepted");
    let to = to.ok_or_else(missing)?;
    let to = to.dtype();
    let possible = if let Ok(array) = from.cast::<PyArray>() {
        can_cast_array_to(array, to, casting)
    } else if scalar::is_scalar(from) {
        let descr = from.getattr(intern!(py, "dtype"))?;
        let Ok(descr) = descr.cast::<PyDescr>() else {
            return Err(PyTypeError::new_err(
                "numpy_scalar.dtype did not return a dtype instance.",
            ));
        };
        can_cast_types(descr.dtype(), to, casting)
    } else if is_python_number(from) {
        return Err(PyTypeError::new_err(
            "can_cast() does not support Python ints, floats, and complex because the result used to depend on the \
             value.\nThis change was part of adopting NEP 50, we may explicitly allow them again in the future.",
        ));
    } else {
        // Any problem with the argument is reported the same way.
        let from = optional_descr(Some(from))
            .ok()
            .flatten()
            .ok_or_else(missing)?;
        can_cast_types(from.dtype(), to, casting)
    };
    Ok(PyBool::new(py, possible).to_owned().into_any())
}

/// `promote_types(type1, type2)`
pub fn promote_types<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    if args.has_keywords() {
        return Err(PyTypeError::new_err(concat!(
            package!(),
            ".promote_types() takes no keyword arguments"
        )));
    }
    let (a, b) = args.parse_with("promote_types", ["", ""], |[a, b]| {
        Ok((optional_descr(a)?, optional_descr(b)?))
    })?;
    let (Some(a), Some(b)) = (a, b) else {
        return Err(PyTypeError::new_err("did not understand one of the types"));
    };
    let result = dtype::promote_types(a.dtype(), b.dtype()).or_raise()?;
    Ok(PyDescr::from_dtype(py, &result).into_any())
}

/// `min_scalar_type(a)`
pub fn min_scalar_type<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("min_scalar_type")?;
    let [array] = args.exactly("min_scalar_type")?;
    let array = as_any_array(array)?;
    // SAFETY: a live array.
    let result = unsafe { dtype::min_scalar_type(&array.raw()) };
    Ok(PyDescr::from_dtype(py, &result).into_any())
}

/// `result_type(*arrays_and_dtypes)`
pub fn result_type<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    if args.positional.is_empty() {
        return Err(PyValueError::new_err(
            "at least one array or dtype is required",
        ));
    }
    let (mut arrays, mut dtypes) = (Vec::new(), Vec::new());
    let is_alone = args.positional.len() == 1;
    for obj in args.positional {
        if let Ok(array) = obj.cast::<PyArray>() {
            arrays.push(OpType::Concrete(array.dtype().clone()));
        } else if scalar::is_scalar(obj) || is_python_number(obj) {
            // A number on its own has the dtype of an array with it, which depends on its value.
            arrays.push(match weak_class(obj).filter(|_| !is_alone) {
                Some(DTypeClass::PyInt) => OpType::PyInt,
                Some(DTypeClass::PyFloat) => OpType::PyFloat,
                Some(DTypeClass::PyComplex) => OpType::PyComplex,
                _ => OpType::Concrete(as_any_array(obj)?.dtype().clone()),
            });
        } else {
            dtypes.push(OpType::Concrete(from_object(obj, false)?.dtype().clone()));
        }
    }
    dtypes.append(&mut arrays);
    let result = match (&dtypes[..], args.positional) {
        ([OpType::Concrete(dtype)], _) => dtype.to_native(),
        // A single Python number is not promoted, but gets the dtype of an array of it.
        ([_], [number]) => as_any_array(number)?.dtype().clone(),
        (ops, _) => dtype::result_type(ops).or_raise()?,
    };
    Ok(PyDescr::from_dtype(py, &result).into_any())
}

/// `_is_view_safe_cast(from, to)`
pub fn is_view_safe_cast<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords(full_name!("._core._multiarray_umath._is_view_safe_cast"))?;
    let [from, to] = args.positional else {
        return Err(PyTypeError::new_err(
            "_is_view_safe_cast() takes exactly two arguments",
        ));
    };
    let (Ok(from), Ok(to)) = (from.cast::<PyDescr>(), to.cast::<PyDescr>()) else {
        return Err(PyTypeError::new_err(
            "_is_view_safe_cast() arguments must be dtype instances",
        ));
    };
    Ok(
        PyBool::new(py, dtype::is_view_safe_cast(from.dtype(), to.dtype()))
            .to_owned()
            .into_any(),
    )
}
