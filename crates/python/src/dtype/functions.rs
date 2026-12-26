//! `can_cast`, `promote_types`, `result_type`, `min_scalar_type`, `typeinfo` and what `np.finfo`
//! is made of (`_core/src/multiarray/multiarraymodule.c`, `typeinfo.c`).

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict, PyFloat, PyInt, PyTuple};
use rustynumpy_core::args::Casting;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::create;
use rustynumpy_core::dtype::{
    DType, ResultArg, TypeNum, can_cast_dtypes, info, min_scalar_type as core_min,
    promote_types as core_promote, result_type as core_result, weak_cast_error,
};
use rustynumpy_core::operand::{Operand, WeakScalar};

use super::{builtin, from_object, object, of, optional_from_object};
use crate::coerce::converters;
use crate::parse_args;
use crate::runtime::args::{any, required, with};
use crate::runtime::{Args, Object, OrRaise, text};
use crate::{array, coerce, parse_tuple, scalars};

/// A result that may be one of the arguments: builtin dtypes and those without changes keep their
/// identity.
fn result<'py>(py: Python<'py>, dtype: &DType, given: &[&Object<'py>]) -> PyResult<Object<'py>> {
    for object in given {
        if of(object).is_some_and(|own| own.is_identical(dtype)) {
            return Ok((*object).clone());
        }
    }
    object(py, dtype)
}

fn is_python_number(object: &Object<'_>) -> bool {
    object.is_instance_of::<PyInt>()
        || object.is_instance_of::<PyFloat>()
        || object.is_instance_of::<PyComplex>()
}

/// `np.can_cast(from_, to, casting="safe")`
pub fn can_cast<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    parse_args!(args, "can_cast",
        from: "from_" => any,
        to: "to" => optional_from_object,
        casting: "|casting" => converters::casting; Casting::Safe,
    );
    let refused =
        || PyTypeError::new_err("did not understand one of the types; 'None' not accepted");
    let to = to.ok_or_else(refused)?;
    let from = if array::is_array(from) {
        array::this(from).borrow().dtype().clone()
    } else if scalars::is_scalar(from) {
        let dtype = from.getattr(pyo3::intern!(py, "dtype"))?;
        let own = of(&dtype).cloned();
        own.ok_or_else(|| {
            PyTypeError::new_err("numpy_scalar.dtype did not return a dtype instance.")
        })?
    } else if is_python_number(from) {
        return Err(weak_cast_error()).or_raise();
    } else {
        optional_from_object(from).ok().flatten().ok_or_else(refused)?
    };
    let possible = can_cast_dtypes(&from, &to, casting);
    Ok(pyo3::types::PyBool::new(py, possible).to_owned().into_any())
}

/// `np.promote_types(type1, type2)`
pub fn promote_types<'py>(slf: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    if let [first, second] = args
        && let (Some(a), Some(b)) = (of(first), of(second))
    {
        return result(slf.py(), &core_promote(a, b).or_raise()?, &[first, second]);
    }
    let args = Args::positional_only(slf.py(), args);
    parse_args!(args, "promote_types", first: "" => any, second: "" => any);
    let refused = || PyTypeError::new_err("did not understand one of the types");
    let (a, b) = (optional_from_object(first)?, optional_from_object(second)?);
    let (a, b) = (a.ok_or_else(refused)?, b.ok_or_else(refused)?);
    let promoted = core_promote(&a, &b).or_raise()?;
    result(slf.py(), &promoted, &[first, second])
}

/// `np.min_scalar_type(a)`
pub fn min_scalar_type<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"O:min_scalar_type", given: required());
    let array = coerce::to_array(&given, None)?;
    let dtype = core_min(Operand::Array(array.clone())).or_raise()?;
    if array::is_array(&given) {
        let own = array::this(&given).dtype_object(slf.py())?;
        return result(slf.py(), &dtype, &[&own]);
    }
    object(slf.py(), &dtype)
}

/// `np.datetime_data(dtype)`
pub fn datetime_data<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"O&:datetime_data", dtype: with(|object| from_object(object)));
    match dtype.as_ref() {
        Some(dtype) if matches!(dtype.num(), TypeNum::DateTime | TypeNum::TimeDelta) => {
            Ok(super::datetime::meta_tuple(slf.py(), dtype.datetime_meta())?.into_any())
        }
        _ => Err(PyTypeError::new_err("cannot get datetime metadata from non-datetime type")),
    }
}

/// `np.result_type(*arrays_and_dtypes)`
pub fn result_type<'py>(slf: &Object<'py>, given: &[Object<'py>]) -> PyResult<Object<'py>> {
    if given.is_empty() {
        return Err(PyValueError::new_err("at least one array or dtype is required"));
    }
    let mut operands = Vec::with_capacity(given.len());
    let mut dtypes: Vec<&Object<'py>> = Vec::new();
    for object in given {
        operands.push(if array::is_array(object) {
            ResultArg::Array(array::this(object).borrow().dtype().clone())
        } else if let Some(number) = weak(object)? {
            ResultArg::Weak(number)
        } else if scalars::is_scalar(object) || is_python_number(object) {
            ResultArg::Array(coerce::to_array(object, None)?.dtype().clone())
        } else {
            dtypes.push(object);
            ResultArg::DType(from_object(object)?)
        });
    }
    let common = core_result(operands).or_raise()?;
    result(slf.py(), &common, &dtypes)
}

/// A Python number that adapts to the other arguments. Instances of `bool` and of classes derived
/// from the three types, such as members of an `IntEnum`, do not
/// (`npy_mark_tmp_array_if_pyscalar`).
fn weak(object: &Object<'_>) -> PyResult<Option<WeakScalar>> {
    use pyo3::types::PyComplexMethods;
    Ok(if let Ok(int) = object.cast_exact::<PyInt>() {
        Some(WeakScalar::Int(crate::runtime::pyint::from_python(int)?))
    } else if let Ok(float) = object.cast_exact::<PyFloat>() {
        Some(WeakScalar::Float(float.value()))
    } else if let Ok(complex) = object.cast_exact::<PyComplex>() {
        let value = rustynumpy_core::element::c128::new(complex.real(), complex.imag());
        Some(WeakScalar::Complex(value))
    } else {
        None
    })
}

/// `_populate_finfo_constants(finfo, dtype)`: set the attributes of a `np.finfo`.
pub fn populate_finfo_constants<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let args = args.cast::<PyTuple>()?;
    if args.len() != 2 {
        return Err(PyTypeError::new_err("Expected 2 arguments"));
    }
    let (target, given) = (args.get_item(0)?, args.get_item(1)?);
    if target.is_none() {
        return Err(PyTypeError::new_err("First argument cannot be None"));
    }
    let Some(dtype) = of(&given) else {
        return Err(PyTypeError::new_err("Second argument must be a dtype"));
    };
    if !dtype.num().is_float() {
        return Err(PyValueError::new_err(format!(
            "data type {} not compatible with finfo",
            text::lossy(&given.repr()?)
        )));
    }
    let limits = info::finfo(dtype).or_raise()?;
    let native = DType::builtin(dtype.num());
    let numbers = [
        ("max", limits.max),
        ("min", limits.min),
        ("_radix", 2.0),
        ("eps", limits.eps),
        ("smallest_normal", limits.smallest_normal),
        ("smallest_subnormal", limits.smallest_subnormal),
    ];
    for (name, value) in numbers {
        let value: NdArray = create::array(value).or_raise()?.astype(&native).or_raise()?;
        target.setattr(name, scalars::from_array0d(&array::new(py, value)?)?)?;
    }
    let counts = [
        ("nmant", limits.nmant),
        ("minexp", limits.minexp),
        ("maxexp", limits.maxexp),
        ("precision", limits.precision),
    ];
    for (name, value) in counts {
        target.setattr(name, value)?;
    }
    Ok(py.None().into_bound(py))
}

/// `_finfo_get_realdtype(dtype)`: the dtype of the parts of complex numbers.
pub fn finfo_get_realdtype<'py>(slf: &Object<'py>, given: &Object<'py>) -> PyResult<Object<'py>> {
    let Some(dtype) = of(given) else {
        return Err(PyTypeError::new_err("Argument must be a dtype"));
    };
    if !dtype.num().is_complex() {
        return Ok(given.clone());
    }
    object(slf.py(), &DType::builtin(dtype.num().real_part()).with_byteorder(dtype.byteorder()))
}

/// `typeinfo`: dtypes by the names of their scalar types, of C types and of C constants.
pub fn typeinfo(py: Python<'_>) -> PyResult<Object<'_>> {
    use TypeNum::*;
    const NAMES: [(TypeNum, &[&str]); 24] = [
        (Bool, &["bool", "NPY_BOOL"]),
        (Half, &["float16", "NPY_HALF"]),
        (Float, &["float32", "NPY_FLOAT"]),
        (Double, &["float64", "NPY_DOUBLE"]),
        (LongDouble, &["longdouble", "NPY_LONGDOUBLE"]),
        (CFloat, &["complex64", "NPY_CFLOAT"]),
        (CDouble, &["complex128", "NPY_CDOUBLE"]),
        (CLongDouble, &["clongdouble", "NPY_CLONGDOUBLE"]),
        (String, &["bytes_", "NPY_STRING"]),
        (Unicode, &["str_", "NPY_UNICODE"]),
        (Void, &["void", "NPY_VOID"]),
        (Object, &["object_", "NPY_OBJECT"]),
        (DateTime, &["datetime64", "NPY_DATETIME"]),
        (TimeDelta, &["timedelta64", "NPY_TIMEDELTA"]),
        (Byte, &["byte", "NPY_BYTE"]),
        (UByte, &["ubyte", "NPY_UBYTE"]),
        (Short, &["short", "NPY_SHORT"]),
        (UShort, &["ushort", "NPY_USHORT"]),
        (Int, &["intc", "NPY_INT"]),
        (UInt, &["uintc", "NPY_UINT"]),
        (Long, &["long", "NPY_LONG"]),
        (ULong, &["ulong", "NPY_ULONG"]),
        (LongLong, &["longlong", "NPY_LONGLONG"]),
        (ULongLong, &["ulonglong", "NPY_ULONGLONG"]),
    ];
    let info = PyDict::new(py);
    let mut sizes = Vec::new();
    for (num, names) in NAMES {
        let dtype = builtin(py, num)?;
        if num.is_integer() {
            // The first type of a size gives it its name, but `long` goes first.
            let name =
                format!("{}{}", if num.kind() == 'u' { "uint" } else { "int" }, 8 * num.itemsize());
            if !sizes.contains(&name) && !(num == Int && Long.itemsize() == num.itemsize()) {
                info.set_item(&name, &dtype)?;
                sizes.push(name);
            }
        }
        for name in names {
            info.set_item(name, &dtype)?;
        }
    }
    info.set_item("intp", builtin(py, DType::INTP.num())?)?;
    info.set_item("uintp", builtin(py, DType::UINTP.num())?)?;
    Ok(info.into_any())
}
