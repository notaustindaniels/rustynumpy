//! What `random/*.pyx` calculates with functions of NumPy: comparisons and sums over the arguments,
//! and shapes made from `size`.

use std::cmp::Ordering;

use pyo3::exceptions::PyMemoryError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyTuple};
use rustynumpy_core::args::Casting;
use rustynumpy_core::array::{NdArray, broadcast_operands};
use rustynumpy_core::dtype::DType;
use rustynumpy_core::errstate;
use rustynumpy_math::fpe::FpFlags;

use super::convert::{self, Walk, elements};
use crate::runtime::{Object, OrRaise};
use crate::ufunc::ops;
use crate::{array, coerce};

/// `numpy.name`
pub fn numpy<'py>(py: Python<'py>, name: &str) -> PyResult<Object<'py>> {
    py.import(intern!(py, "numpy"))?.getattr(name)
}

/// An array of integers or floating point numbers.
struct Numbers {
    array: NdArray,
    read: unsafe fn(*mut u8) -> Number,
}

#[derive(Clone, Copy)]
enum Number {
    Int(i128),
    Float(f64),
}

impl Number {
    fn compare(self, other: Number) -> Option<Ordering> {
        let float = |number| match number {
            Number::Int(value) => value as f64,
            Number::Float(value) => value,
        };
        match (self, other) {
            (Number::Int(a), Number::Int(b)) => Some(a.cmp(&b)),
            (a, b) => float(a).partial_cmp(&float(b)),
        }
    }
}

impl Numbers {
    /// `None` for arrays of anything else.
    fn new(array: &NdArray) -> PyResult<Option<Numbers>> {
        // SAFETY (for all three): `at` is the address of an element, and the arrays are aligned.
        unsafe fn signed(at: *mut u8) -> Number {
            Number::Int(unsafe { at.cast::<i64>().read() }.into())
        }
        unsafe fn unsigned(at: *mut u8) -> Number {
            Number::Int(unsafe { at.cast::<u64>().read() }.into())
        }
        unsafe fn floating(at: *mut u8) -> Number {
            Number::Float(unsafe { at.cast::<f64>().read() })
        }
        let num = array.dtype().num();
        let (dtype, read): (_, unsafe fn(*mut u8) -> Number) = if num.is_signed() {
            (DType::I64, signed)
        } else if num.is_unsigned() || num.is_bool() {
            (DType::U64, unsigned)
        } else if num.is_float() {
            (DType::F64, floating)
        } else {
            return Ok(None);
        };
        Ok(Some(Numbers { array: convert::cast(array, &dtype, Casting::Unsafe)?, read }))
    }
}

/// `np.any(np.name(a, b))` for a comparison.
pub fn any(py: Python<'_>, name: &'static str, a: &NdArray, b: &NdArray) -> PyResult<bool> {
    let (test, ufunc): (fn(Ordering) -> bool, _) = match name {
        "less" => (Ordering::is_lt, &ops::LESS),
        "less_equal" => (Ordering::is_le, &ops::LESS_EQUAL),
        "greater" => (Ordering::is_gt, &ops::GREATER),
        "greater_equal" => (Ordering::is_ge, &ops::GREATER_EQUAL),
        "equal" => (Ordering::is_eq, &ops::EQUAL),
        _ => unreachable!("a comparison"),
    };
    let (Some(x), Some(y)) = (Numbers::new(a)?, Numbers::new(b)?) else {
        let (a, b) = (array::new(py, a.clone())?, array::new(py, b.clone())?);
        let result = ufunc.call(py, &[&a, &b])?;
        return any_true(&coerce::to_array(&result, None)?);
    };
    let shape = broadcast_operands(&[a.shape(), b.shape()]).or_raise()?;
    let mut walk = Walk::new(&shape, [&x.array, &y.array]);
    while let Some([p, q]) = walk.next() {
        // SAFETY: elements of the arrays that the functions belong to.
        let order = unsafe { (x.read)(p).compare((y.read)(q)) };
        if order.is_some_and(test) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// An empty vector with space for `n` elements.
pub fn space<T>(n: usize) -> PyResult<Vec<T>> {
    let mut made = Vec::new();
    match made.try_reserve_exact(n) {
        Ok(()) => Ok(made),
        Err(_) => Err(PyMemoryError::new_err(format!(
            "Unable to allocate memory for {n} elements of {} bytes",
            size_of::<T>()
        ))),
    }
}

/// `np.any(array)`
pub fn any_true(array: &NdArray) -> PyResult<bool> {
    let array = convert::cast(array, &DType::BOOL, Casting::Unsafe)?;
    Ok(elements::<u8>(&array).any(|value| value != 0))
}

/// `np.name(a, b)` for two arrays of `float64`, with the errors that `calculate` reports.
pub fn float_op(
    name: &str,
    a: &NdArray,
    b: &NdArray,
    calculate: impl Fn(f64, f64) -> f64,
) -> PyResult<NdArray> {
    let shape = broadcast_operands(&[a.shape(), b.shape()]).or_raise()?;
    let mut walk = Walk::new(&shape, [a, b]);
    let mut flags = FpFlags::EMPTY;
    let mut made = space(shape.iter().product())?;
    while let Some([p, q]) = walk.next() {
        // SAFETY: elements of aligned arrays of `float64`.
        let (x, y) = unsafe { (p.cast::<f64>().read(), q.cast::<f64>().read()) };
        let value = calculate(x, y);
        if value.is_finite() {
            // The usual case.
        } else if value.is_nan() && !x.is_nan() && !y.is_nan() {
            flags |= FpFlags::INVALID;
        } else if value.is_infinite() && x.is_finite() && y.is_finite() {
            flags |= FpFlags::OVERFLOW;
        }
        made.push(value);
    }
    errstate::report(name, flags).or_raise()?;
    NdArray::from_shape_vec(&shape[..], made).or_raise()
}

/// `np.add(a, b)` for two arrays of `int64`.
pub fn add(a: &NdArray, b: &NdArray) -> PyResult<NdArray> {
    let shape = broadcast_operands(&[a.shape(), b.shape()]).or_raise()?;
    let mut walk = Walk::new(&shape, [a, b]);
    let mut made = space(shape.iter().product())?;
    while let Some([p, q]) = walk.next() {
        // SAFETY: elements of aligned arrays of `int64`.
        made.push(unsafe { p.cast::<i64>().read().wrapping_add(q.cast::<i64>().read()) });
    }
    NdArray::from_shape_vec(&shape[..], made).or_raise()
}

/// `np.prod(size, dtype=np.intp)`
pub fn product(size: &Object<'_>) -> PyResult<i64> {
    if size.is_exact_instance_of::<PyInt>() {
        return convert::int64(size);
    }
    let array = convert::cast(&coerce::to_array(size, None)?, &DType::I64, Casting::Unsafe)?;
    Ok(elements::<i64>(&array).fold(1, i64::wrapping_mul))
}

/// `np.prod(size) == 0`
pub fn product_is_zero(size: &Object<'_>) -> PyResult<bool> {
    if size.is_exact_instance_of::<PyInt>() {
        return size.eq(0);
    }
    let array = coerce::to_array(size, None)?;
    let num = array.dtype().num();
    if num.is_integer() || num.is_bool() {
        let array = convert::cast(&array, &DType::I64, Casting::Unsafe)?;
        return Ok(elements::<i64>(&array).fold(1, i64::wrapping_mul) == 0);
    }
    if num.is_float() {
        let array = convert::cast(&array, &DType::F64, Casting::Unsafe)?;
        return Ok(elements::<f64>(&array).product::<f64>() == 0.0);
    }
    numpy(size.py(), "prod")?.call1((size,))?.eq(0)
}

/// `isinstance(object, (int, np.integer))`
pub fn is_integer(object: &Object<'_>) -> PyResult<bool> {
    if object.is_instance_of::<PyInt>() {
        return Ok(true);
    }
    match object.py().import("numpy")?.getattr_opt("integer")? {
        Some(class) => object.is_instance(&class),
        None => Ok(false),
    }
}

/// `operator.index(object)`
pub fn index<'py>(object: &Object<'py>) -> PyResult<Object<'py>> {
    // SAFETY: a valid object.
    unsafe { Bound::from_owned_ptr_or_err(object.py(), pyo3::ffi::PyNumber_Index(object.as_ptr())) }
}

/// The dimensions of an array with a row of length `d` for each element that `size` asks for:
/// `(operator.index(size), d)`, or else `tuple(size) + (d,)`.
pub fn rows<'py>(
    py: Python<'py>,
    size: Option<&Object<'py>>,
    d: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    let Some(size) = size else { return PyTuple::new(py, [d]) };
    match index(size) {
        Ok(size) => (size, d).into_pyobject(py),
        Err(_) => with_last(size, d),
    }
}

/// `tuple(size) + (d,)`
pub fn with_last<'py>(size: &Object<'py>, d: usize) -> PyResult<Bound<'py, PyTuple>> {
    let mut items = size.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    items.push(d.into_pyobject(size.py())?.into_any());
    PyTuple::new(size.py(), items)
}

/// `np.isscalar(object)` for sizes.
pub fn is_scalar(object: &Object<'_>) -> bool {
    use pyo3::types::{PyBytes, PyComplex, PyString};
    crate::scalars::is_scalar(object)
        || object.is_instance_of::<PyInt>()
        || object.is_instance_of::<PyFloat>()
        || object.is_instance_of::<PyComplex>()
        || object.is_instance_of::<PyString>()
        || object.is_instance_of::<PyBytes>()
}

/// Is the object an array of floating point numbers that are not `float64`, whose conversion can
/// explain why probabilities do not sum to 1?
pub fn is_other_float(object: &Object<'_>) -> bool {
    array::extract(object).is_some_and(|array| {
        array.dtype().num().is_float() && !array.dtype().is_equivalent(&DType::F64)
    })
}
